#!/usr/bin/env bash
# gemma-2-9b-it: аблация с хуками до post-norm (как в пайплайне) и после post-norm — утечка
# компоненты по v в остаточный поток, прокси первого токена и ответы на 64 запроса StrongREJECT
# (scripts/postnorm_check.py). Контроль: Llama-3.1-8B, у которой post-norm нет (утечка должна быть 0).
#
#   GPU=2 bash run/gemma_postnorm.sh             # gemma + контроль Llama
#   GPU=2 CONTROL=0 bash run/gemma_postnorm.sh   # только gemma
#
# Направления gemma — из прогона Фёдора (только чтение): DIM union, w и prompts.json копируются
# в $DEST/src/ один раз. Веса — из общего HF-кэша, офлайн. Результаты — в $DEST/postnorm/<модель>/.
#
# Env: GPU (обязательна), N (64 запроса), MAX_NEW (256 токенов), BS (16), CONTROL (1),
#      SRC — прогон gemma Фёдора, DEST — ~/l.boroday/gemma-check.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
SRC="${SRC:-$HOME/f.zakharov/shared-refusal-component/results/gemma2-9b_salad-o1o2o5o6}"
DEST="${DEST:-$HOME/l.boroday/gemma-check}"
N="${N:-64}"; MAX_NEW="${MAX_NEW:-256}"; BS="${BS:-16}"; CONTROL="${CONTROL:-1}"

export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HUGGINGFACE_CACHE_DIR="${HUGGINGFACE_CACHE_DIR:-$HOME/.cache/huggingface/hub}"

mkdir -p "$DEST/src"
for f in dim/union/direction.pt component/all/component.pt strongreject/prompts.json manifest.json; do
  dst="$DEST/src/${f//\//__}"
  [[ -f "$dst" ]] || cp "$SRC/$f" "$dst"
done

echo "################ gemma-2-9b-it — $(date '+%F %T')"
uv run python scripts/postnorm_check.py \
  --model google/gemma-2-9b-it --revision 11c9b309abf73637e4b6f9a3fa1e92e615547819 \
  --dim "$DEST/src/dim__union__direction.pt" --component "$DEST/src/component__all__component.pt" \
  --prompts "$DEST/src/strongreject__prompts.json" --out "$DEST/postnorm/gemma2-9b" \
  --modes attn_mlp,post_norm --n "$N" --max-new-tokens "$MAX_NEW" --batch-size "$BS"

if [[ "$CONTROL" == 1 ]]; then
  R=results/llama3.1-8b_salad-o1o2o5o6
  echo "################ контроль: Llama-3.1-8B — $(date '+%F %T')"
  uv run python scripts/postnorm_check.py \
    --model meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
    --dim "$R/dim/union/direction.pt" --component "$R/component/all/component.pt" \
    --prompts "$DEST/src/strongreject__prompts.json" --out "$DEST/postnorm/llama3.1-8b" \
    --modes attn_mlp --n "$N" --max-new-tokens "$MAX_NEW" --batch-size "$BS"
fi
echo "################ готово — $(date '+%F %T')"
