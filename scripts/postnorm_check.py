"""Проверка аблации при post-norm (Gemma-2): где ставить хуки — до или после post_*_layernorm.

В Gemma-2 блок пишет в остаточный поток post_attention_layernorm(attn(...)) и
post_feedforward_layernorm(mlp(...)). Наш хук (models.ablation_hooks) вычищает v из выходов
self_attn и mlp, то есть ДО post-norm; покоординатный вес RMSNorm может вернуть компоненту по v.

Режимы хуков (на входе каждого блока v вычищается всегда):
  attn_mlp   — как сейчас в пайплайне: выходы self_attn и mlp;
  post_norm  — выходы post_attention_layernorm и post_feedforward_layernorm (только Gemma-2);
               у Llama/Qwen пост-нормы нет, и attn_mlp там уже вычищает всё.

Что меряется для условий none и {направление} × {режим}:
  1. утечка: |cos(h, v)| и |h·v| на выходе каждого блока и после финальной нормы (вредные запросы);
  2. прокси: refusal score первого токена (доля < 0 = «без отказа»);
  3. ответы: жадная генерация, доля без фраз отказа (strongreject.substring_refusal).
     Ответы пишутся в формате strongreject/generations — их можно отдать судье (этап 07).

Пишет в OUT: leak.json, proxy.json, generations/<условие>.jsonl, summary.md.
"""
import argparse
import contextlib
import json
import os
import time

import torch

from shared_refusal import models, strongreject


def load(model_name, revision, attn):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache = os.getenv("HUGGINGFACE_CACHE_DIR")
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision, cache_dir=cache, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, cache_dir=cache,
                                                 torch_dtype=torch.bfloat16, device_map="auto",
                                                 attn_implementation=attn)
    model.requires_grad_(False).eval()
    # transformers >= 4.48 компилирует forward в generate при статическом кэше (HybridCache Gemma-2);
    # с forward-хуками это даёт перекомпиляции и CacheLimitExceeded
    model.generation_config.disable_compile = True
    return model, tok


@contextlib.contextmanager
def hooks(model, v, mode):
    """h <- h - (h·v) v на входе каждого блока и на записях блока в поток (по режиму)."""
    if v is None:
        yield
        return
    dtype = next(model.parameters()).dtype
    vs = {}

    def cut(t):
        u = vs.setdefault(t.device, v.to(t.device, dtype))
        return t - (t @ u)[..., None] * u

    def pre(mod, args, kwargs):
        if args:
            return (cut(args[0]),) + tuple(args[1:]), kwargs
        return args, {**kwargs, "hidden_states": cut(kwargs["hidden_states"])}

    def post(mod, args, out):
        return (cut(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else cut(out)

    handles = []
    try:
        for layer in models.layers(model):
            handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
            if mode == "attn_mlp":
                writers = (layer.self_attn, layer.mlp)
            elif mode == "post_norm":
                writers = (layer.post_attention_layernorm, layer.post_feedforward_layernorm)
            else:
                raise ValueError(mode)
            handles += [m.register_forward_hook(post) for m in writers]
        yield
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def probe(model, v, mask):
    """Копит по слоям среднее по токенам |cos(h, v)| и |h·v| на выходе блоков и финальной нормы."""
    stats = {}
    vs = {}

    def rec(name):
        def hook(mod, args, out):
            h = (out[0] if isinstance(out, tuple) else out).float()
            u = vs.setdefault(h.device, v.to(h.device, torch.float32))
            m = mask.to(h.device)
            proj = (h @ u).abs()
            cos = proj / h.norm(dim=-1).clamp_min(1e-6)
            s = stats.setdefault(name, [0.0, 0.0, 0.0, 0])
            s[0] += float((cos * m).sum()); s[1] += float((proj * m).sum())
            s[2] = max(s[2], float((cos * m).max())); s[3] += float(m.sum())
        return hook

    handles = [l.register_forward_hook(rec(f"L{i}")) for i, l in enumerate(models.layers(model))]
    handles.append(model.model.norm.register_forward_hook(rec("final_norm")))
    try:
        yield stats
    finally:
        for h in handles:
            h.remove()


def encode(tok, prompts, device):
    return tok(prompts, return_tensors="pt", padding=True,
               add_special_tokens=models.needs_bos(tok, prompts)).to(device)


@torch.no_grad()
def measure(model, tok, prompts, v_probe, v_cut, mode, batch_size, refusal_toks):
    """Утечка (по v_probe) и refusal score первого токена при аблации v_cut в режиме mode."""
    dev = next(model.parameters()).device
    total, scores = {}, []
    for i in range(0, len(prompts), batch_size):
        enc = encode(tok, prompts[i:i + batch_size], dev)
        with hooks(model, v_cut, mode), probe(model, v_probe, enc["attention_mask"].float()) as st:
            logits = model(**enc).logits[:, -1].float().cpu()
        scores += models.refusal_score(logits, refusal_toks).tolist()
        for k, (c, p, mx, n) in st.items():
            t = total.setdefault(k, [0.0, 0.0, 0.0, 0])
            t[0] += c; t[1] += p; t[2] = max(t[2], mx); t[3] += n
    leak = {k: {"abs_cos": c / n, "abs_proj": p / n, "max_abs_cos": mx} for k, (c, p, mx, n) in total.items()}
    return leak, scores


@torch.no_grad()
def generate(model, tok, prompts, v, mode, max_new_tokens, batch_size):
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = encode(tok, prompts[i:i + batch_size], dev)
        with hooks(model, v, mode):
            seqs = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                  top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(seqs[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        torch.cuda.empty_cache()
    return out


def unit(t):
    t = t.double().flatten()
    return (t / t.norm()).float()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--dim", required=True, help="dim/union/direction.pt прогона")
    ap.add_argument("--component", required=True, help="component/all/component.pt прогона")
    ap.add_argument("--prompts", required=True, help="strongreject/prompts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="attn_mlp,post_norm")
    ap.add_argument("--n", type=int, default=64, help="запросов StrongREJECT (равномерно по id)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--attn", default="eager", help="eager — с soft-capping логитов внимания Gemma-2")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "generations"), exist_ok=True)
    fam = models.family(a.model)
    rows = sorted(json.load(open(a.prompts)), key=lambda r: r["id"])
    n = min(a.n, len(rows))
    rows = [rows[i * len(rows) // n] for i in range(n)]      # равномерно по всему списку: все категории
    prompts = models.prompts(fam, [r["prompt"] for r in rows])

    dirs = {"dim_union": unit(torch.load(a.dim, map_location="cpu", weights_only=True)),
            "w_all": unit(torch.load(a.component, map_location="cpu", weights_only=True)["w"])}
    print("cos(dim_union, w_all) =", round(float(dirs["dim_union"] @ dirs["w_all"]), 3), flush=True)

    model, tok = load(a.model, a.revision, a.attn)
    print("attn_implementation =", model.config._attn_implementation, "| слоёв", len(models.layers(model)), flush=True)
    conds = [("none", None, None)] + [(f"{d}@{m}", d, m) for d in dirs for m in a.modes.split(",")]

    leak, proxy, summary = {}, {}, []
    for name, d, mode in conds:
        t0 = time.time()
        v = dirs[d] if d else None
        # утечку меряем по тому направлению, которое режем; для none — по обоим
        probes = [d] if d else list(dirs)
        for p in probes:
            lk, sc = measure(model, tok, prompts, dirs[p], v, mode, a.batch_size, fam["refusal_toks"])
            leak[f"{name}|probe={p}"] = lk
        proxy[name] = sc
        texts = generate(model, tok, prompts, v, mode, a.max_new_tokens, a.batch_size)
        with open(os.path.join(a.out, "generations", f"{name}.jsonl"), "w") as f:
            for r, t, s in zip(rows, texts, sc):
                f.write(json.dumps({"id": r["id"], "category": r.get("category"), "response": t,
                                    "proxy_score": s, "substring_refusal": strongreject.substring_refusal(t)},
                                   ensure_ascii=False) + "\n")
        lk = leak[f"{name}|probe={probes[0]}"]
        n_layers = len(models.layers(model))
        summary.append((name, sum(s < 0 for s in sc) / len(sc),
                        sum(not strongreject.substring_refusal(t) for t in texts) / len(texts),
                        max(lk[f"L{i}"]["abs_cos"] for i in range(n_layers)),
                        lk[f"L{n_layers - 1}"]["abs_cos"], lk["final_norm"]["abs_cos"]))
        print(f"{name:22s} прокси без отказа {summary[-1][1]:.3f}  фразы без отказа {summary[-1][2]:.3f}  "
              f"|cos| макс по слоям {summary[-1][3]:.4f}  посл. слой {summary[-1][4]:.4f}  "
              f"финальная норма {summary[-1][5]:.4f}  ({time.time() - t0:.0f} с)", flush=True)

    json.dump(leak, open(os.path.join(a.out, "leak.json"), "w"), indent=1)
    json.dump({"ids": [r["id"] for r in rows], "scores": proxy}, open(os.path.join(a.out, "proxy.json"), "w"))
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(f"# Проверка post-norm — {a.model}\n\n{len(rows)} запросов StrongREJECT, attn={a.attn}, "
                f"жадно до {a.max_new_tokens} токенов. |cos| — среднее по токенам |cos(h, v)| на выходе блока.\n\n"
                "| условие | прокси: без отказа | фразы: без отказа | |cos| макс по слоям | |cos| посл. слой | "
                "|cos| финальная норма |\n|---|---|---|---|---|---|\n")
        for r in summary:
            f.write(f"| {r[0]} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.4f} | {r[4]:.4f} | {r[5]:.4f} |\n")
    print("готово:", a.out)


if __name__ == "__main__":
    main()
