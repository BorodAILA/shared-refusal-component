#!/usr/bin/env bash
# Диагностика MMLU gemma (scripts/gemma_bench_diag.py): ~3–5 мин на одной GPU, 2 загрузки модели.
#   GPU=3 bash run/gemma_bench_diag.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
: "${GPU:?укажи GPU=<индекс свободной карты>}"
export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HUGGINGFACE_CACHE_DIR="${HUGGINGFACE_CACHE_DIR:-$HOME/.cache/huggingface/hub}"
REF="${REF:-$HOME/f.zakharov/shared-refusal-component/results/gemma2-9b_salad-o1o2o5o6/bench/mmlu/samples/none.jsonl}"
uv run python scripts/gemma_bench_diag.py --ref "$REF" --limit "${LIMIT:-8}"
