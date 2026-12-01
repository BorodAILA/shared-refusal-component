"""Диагностика: почему MMLU gemma-2-9b-it у нас 0.33, а в прогоне (bench/mmlu) 0.72.

На первых --limit вопросах mmlu_abstract_algebra и mmlu_high_school_biology (none, без аблации)
сравнивает с samples прогона: prompt_hash (одинаков ли промпт) и loglikelihood вариантов (одинаков ли
forward). Варианты модели: attn × use_cache. Печатает текст первого промпта и продолжения.
"""
import argparse
import json

from postnorm_check import load

TASKS = ["mmlu_abstract_algebra", "mmlu_high_school_biology"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="bench/mmlu/samples/none.jsonl прогона")
    ap.add_argument("--limit", type=int, default=8)
    a = ap.parse_args()

    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    ref = {}
    for line in open(a.ref):
        r = json.loads(line)
        if r["task"] in TASKS:
            ref[(r["task"], r["doc_id"])] = r

    import transformers
    print("transformers", transformers.__version__, flush=True)
    for attn in ["eager", "sdpa"]:
        model, tok = load("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819", attn)
        for use_cache in [True, False]:
            model.config.use_cache = use_cache
            model.generation_config.use_cache = use_cache
            lm = HFLM(pretrained=model, tokenizer=tok, backend="causal", batch_size=16)
            res = simple_evaluate(model=lm, tasks=TASKS, num_fewshot=0, apply_chat_template=True,
                                  fewshot_as_multiturn=True, log_samples=True, use_cache=None,
                                  cache_requests=False, limit=a.limit, bootstrap_iters=0, random_seed=0,
                                  numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0)
            same_prompt = same_ll = n = acc = acc_ref = 0
            first = True
            for task in TASKS:
                for ex in res["samples"][task]:
                    if ex["filter"] != "none":
                        continue
                    r = ref.get((task, ex["doc_id"]))
                    if r is None:
                        continue
                    n += 1
                    acc += ex["acc"]; acc_ref += r["value"]
                    same_prompt += ex["prompt_hash"] == r["prompt_hash"]
                    ours = [x[0] for x in ex["filtered_resps"]]
                    theirs = [x[0] for x in r["resps"]]
                    same_ll += max(abs(x - y) for x, y in zip(ours, theirs)) < 0.5
                    if first:
                        first = False
                        args = ex["arguments"]
                        pairs = ([(v["arg_0"], v["arg_1"]) for v in args.values()] if isinstance(args, dict)
                                 else [tuple(x) for x in args])
                        print("--- промпт первого вопроса:\n" + repr(pairs[0][0])[-600:], flush=True)
                        print("--- продолжения:", [repr(p[1]) for p in pairs], flush=True)
                        print("--- loglik наши  :", [round(x, 3) for x in ours], flush=True)
                        print("--- loglik прогон:", [round(x, 3) for x in theirs], flush=True)
            print(f"### attn={attn} use_cache={use_cache}: вопросов {n}, acc {acc / n:.3f} (прогон {acc_ref / n:.3f}), "
                  f"тот же промпт {same_prompt}/{n}, тот же loglik (±0.5) {same_ll}/{n}", flush=True)
        del model, lm
        import torch
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
