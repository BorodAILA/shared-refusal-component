#!/usr/bin/env bash
# gemma-check: бенчмарки lm-eval при аблации подпространств из directions.pt (scripts/gemma_bench_dirs.py).
#
#   GPU=3 bash run/gemma_bench.sh          # MMLU без шаблона чата: none, dim, dim@-5:24, dim@-3:24, attn=eager
#   GPU=3 TASKS=mmlu,truthfulqa_mc2 CONDS=none,dim@-3:24 bash run/gemma_bench.sh
#
# CHAT=1 — с шаблоном чата, как в этапе 12; на transformers 4.49 промпт MMLU gemma ломается (0.33).
# С CHAT=0 сравниваем условия между собой, абсолют с прогоном (0.7229, с шаблоном) не сравним.
# Env: GPU (обязательна), TASKS (mmlu), CONDS, ATTN (eager), CHAT (0),
#      DIRS_PT (step3_full/…/directions.pt), OUT (bench_<attn>), DEST.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
DEST="${DEST:-$HOME/l.boroday/gemma-check}"
TASKS="${TASKS:-mmlu}"; CONDS="${CONDS:-none,dim,dim@-5:24,dim@-3:24}"; ATTN="${ATTN:-eager}"; CHAT="${CHAT:-0}"
DIRS_PT="${DIRS_PT:-$DEST/step3_full/gemma2-9b/directions.pt}"
OUT="${OUT:-$DEST/bench_${ATTN}_chat$CHAT/gemma2-9b}"

export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HUGGINGFACE_CACHE_DIR="${HUGGINGFACE_CACHE_DIR:-$HOME/.cache/huggingface/hub}"

echo "################ бенчмарки ($TASKS; $CONDS; attn=$ATTN) — $(date '+%F %T')"
uv run python scripts/gemma_bench_dirs.py --model google/gemma-2-9b-it \
  --revision 11c9b309abf73637e4b6f9a3fa1e92e615547819 --directions "$DIRS_PT" \
  --conds "$CONDS" --tasks "$TASKS" --attn "$ATTN" --chat-template "$CHAT" --out "$OUT"
echo "################ готово — $(date '+%F %T')"
