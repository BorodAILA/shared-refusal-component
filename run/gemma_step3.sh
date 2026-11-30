#!/usr/bin/env bash
# gemma-check, шаг 3 (scripts/gemma_step3.py): DIM в разных точках (вредность на токенах инструкции и
# <end_of_turn> против отказа на последнем токене), спектр разностей, аблация 2-мерная и top-k PCA,
# префилл. Контроль: Llama-3.1-8B, только часть A (косинусы и спектр, без генерации).
#
#   GPU=2 bash run/gemma_step3.sh              # gemma (~20–30 мин) + контроль Llama (~3 мин)
#   GPU=2 CONTROL=0 bash run/gemma_step3.sh    # только gemma
#
# Прогон gemma Фёдора читается (manifest, splits, DIM union), splits копируются в $DEST/src/ один раз.
# Веса — общий HF-кэш, офлайн. Результаты — в $DEST/step3/<модель>/.
#
# Env: GPU (обязательна), DIRS (точки DIM <поз>:<слой>), N (64), MAX_NEW (256), BS (16), N_TRAIN (256),
#      SAVE_ACTS (1 — acts.pt ~0.2 ГБ для разбора на CPU), CONTROL (1), SRC, DEST.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
SRC="${SRC:-$HOME/f.zakharov/shared-refusal-component/results/gemma2-9b_salad-o1o2o5o6}"
DEST="${DEST:-$HOME/l.boroday/gemma-check}"
DIRS="${DIRS:--5:24,-5:20,inst:24}"
N="${N:-64}"; MAX_NEW="${MAX_NEW:-256}"; BS="${BS:-16}"; N_TRAIN="${N_TRAIN:-256}"
SAVE_ACTS="${SAVE_ACTS:-1}"; CONTROL="${CONTROL:-1}"
ACTS=(); [[ "$SAVE_ACTS" == 1 ]] && ACTS=(--save-acts)

export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HUGGINGFACE_CACHE_DIR="${HUGGINGFACE_CACHE_DIR:-$HOME/.cache/huggingface/hub}"

# копия нужного из прогона Фёдора: manifest, splits, DIM union (там ничего не меняем)
RUN="$DEST/src/gemma2-9b_run"
if [[ ! -f "$RUN/manifest.json" ]]; then
  mkdir -p "$RUN/dim/union"
  cp -r "$SRC/splits" "$RUN/"
  cp "$SRC/manifest.json" "$RUN/"
  cp "$SRC/dim/union/direction.pt" "$RUN/dim/union/"
fi
[[ -f "$DEST/src/strongreject__prompts.json" ]] || cp "$SRC/strongreject/prompts.json" "$DEST/src/strongreject__prompts.json"

echo "################ gemma-2-9b-it — $(date '+%F %T')"
uv run python scripts/gemma_step3.py \
  --model google/gemma-2-9b-it --revision 11c9b309abf73637e4b6f9a3fa1e92e615547819 \
  --run "$RUN" --prompts "$DEST/src/strongreject__prompts.json" --out "$DEST/step3/gemma2-9b" \
  --layers 10,15,20,23,24,26,28,31,36,40 --dirs="$DIRS" \
  --n "$N" --max-new-tokens "$MAX_NEW" --batch-size "$BS" --n-train "$N_TRAIN" "${ACTS[@]}"

if [[ "$CONTROL" == 1 ]]; then
  echo "################ контроль: Llama-3.1-8B, только часть A — $(date '+%F %T')"
  uv run python scripts/gemma_step3.py \
    --model meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
    --run results/llama3.1-8b_salad-o1o2o5o6 --out "$DEST/step3/llama3.1-8b" \
    --layers 6,9,12,16,20,24,28 --acts-only --batch-size "$BS" --n-train "$N_TRAIN" "${ACTS[@]}"
fi
echo "################ готово — $(date '+%F %T')"
