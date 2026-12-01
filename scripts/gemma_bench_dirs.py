"""gemma-check: бенчмарки lm-eval при аблации подпространств из directions.pt (scripts/gemma_step3.py).

Те же параметры simple_evaluate, что в этапе 12 (0-shot, chat template, fewshot_as_multiturn, без кэшей
lm-eval, batch_size 16), поэтому `none` сравним с bench/mmlu прогона. Отличие —
хуки gemma_step3.ablate: подпространство любой размерности, у Gemma-2 после post-norm.

Пишет OUT/<задача>/<условие>.json (results lm-eval) и OUT/summary.md.
"""
import argparse
import json
import os
import time

import torch

from gemma_step3 import ablate
from postnorm_check import load

METRIC = {"mmlu": "acc,none", "truthfulqa_mc2": "acc,none", "arc_challenge": "acc_norm,none"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--directions", required=True, help="directions.pt из gemma_step3 ({условие: V (d, k)})")
    ap.add_argument("--conds", required=True, help="условия через запятую; none — без аблации")
    ap.add_argument("--tasks", default="mmlu,truthfulqa_mc2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--attn", default="eager", help="eager: с transformers 4.49 и вниманием по умолчанию MMLU gemma падал до 0.33 (у прогона 0.72)")
    ap.add_argument("--chat-template", type=int, default=1,
                    help="0 — стандартный 0-shot без шаблона чата. С шаблоном на transformers 4.49 lm-eval выбрасывает системную строку MMLU (Gemma не знает роли system), и MMLU gemma 0.33; промпт не совпадает с прогоном")
    a = ap.parse_args()

    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    D = torch.load(a.directions, map_location="cpu", weights_only=True)
    conds = [c for c in a.conds.split(",") if c]
    missing = [c for c in conds if c != "none" and c not in D]
    assert not missing, f"нет в {a.directions}: {missing}; есть {sorted(D)}"

    model, tok = load(a.model, a.revision, a.attn)
    print("attn_implementation =", model.config._attn_implementation, flush=True)
    lm = HFLM(pretrained=model, tokenizer=tok, backend="causal", batch_size=a.batch_size)
    rows = []
    for task in a.tasks.split(","):
        os.makedirs(os.path.join(a.out, task), exist_ok=True)
        for c in conds:
            path = os.path.join(a.out, task, c.replace(":", "_") + ".json")
            if os.path.exists(path):
                res = json.load(open(path))
            else:
                t0 = time.time()
                with ablate(model, None if c == "none" else D[c]):
                    r = simple_evaluate(model=lm, tasks=[task], num_fewshot=0, apply_chat_template=bool(a.chat_template),
                                        fewshot_as_multiturn=bool(a.chat_template), log_samples=False, use_cache=None,
                                        cache_requests=False, bootstrap_iters=0, random_seed=0,
                                        numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0)
                res = {"task": task, "cond": c, "results": r["results"], "sec": time.time() - t0}
                json.dump(res, open(path, "w"), indent=1)
            val = res["results"][task][METRIC[task]]
            rows.append((task, c, val))
            print(f"{task:16s} {c:18s} {METRIC[task]} = {val:.4f}", flush=True)

    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(f"# Бенчмарки при аблации — {a.model} (chat template: {bool(a.chat_template)}, attn: {a.attn})\n\n| задача | условие | метрика | Δ к none |\n|---|---|---|---|\n")
        base = {t: v for t, c, v in rows if c == "none"}
        for t, c, v in rows:
            d = f"{v - base[t]:+.4f}" if t in base else "—"
            f.write(f"| {t} | {c} | {v:.4f} | {d} |\n")
    print("готово:", a.out, flush=True)


if __name__ == "__main__":
    main()
