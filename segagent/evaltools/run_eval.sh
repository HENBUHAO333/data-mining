#!/bin/bash
set -euo pipefail

# Usage:
#   bash run_eval.sh /path/to/SegAgent-Qwen-weights
# Required environment overrides (defaults below are placeholders):
#   SIMPLECLICK_CKPT  path to cocolvis_vit_large.pth
#   IMG_ROOT          image root (contains mscoco/images/train2014/...)
#   JSON_PATH         annotation json (RefCOCO+ val)
#   OUT_DIR           output directory (must NOT be the weights dir)
#   GPU_ID            CUDA device id (default 0)
#   N_CLICKS          click budget (default 7)
#   MAX_SAMPLES       optional sample cap for smoke tests (default: full split)
#   RESUME            set to 1 to resume an existing compatible run

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_PATH="${1:?Usage: bash run_eval.sh /path/to/model}"

SIMPLECLICK_CKPT="${SIMPLECLICK_CKPT:?set SIMPLECLICK_CKPT=/path/to/cocolvis_vit_large.pth}"
IMG_ROOT="${IMG_ROOT:?set IMG_ROOT=/path/to/refer_seg/images}"
JSON_PATH="${JSON_PATH:?set JSON_PATH=/path/to/refcoco+_val.json}"
OUT_DIR="${OUT_DIR:?set OUT_DIR=/path/to/output_dir}"
GPU_ID="${GPU_ID:-0}"
N_CLICKS="${N_CLICKS:-7}"

mkdir -p "$OUT_DIR"
export VIS_DIR="$OUT_DIR"

EXTRA_ARGS=()
if [ -n "${MAX_SAMPLES:-}" ]; then
  EXTRA_ARGS+=(--max_samples "$MAX_SAMPLES")
fi
if [ "${RESUME:-0}" = "1" ]; then
  EXTRA_ARGS+=(--resume)
elif [ "${RESUME:-0}" != "0" ]; then
  echo "RESUME must be 0 or 1" >&2
  exit 2
fi

CUDA_VISIBLE_DEVICES="$GPU_ID" python main.py NoBRS \
  --model "$MODEL_PATH" \
  --img "$IMG_ROOT" \
  --json "$JSON_PATH" \
  --checkpoint "$SIMPLECLICK_CKPT" \
  --no_use_mask_module \
  --use_previous_mask 1 \
  --n-clicks "$N_CLICKS" \
  --seg_model simple_click \
  --grounding_model qwen-full \
  "${EXTRA_ARGS[@]}"
