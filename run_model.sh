#!/usr/bin/env bash
# Run the uploaded 2B 80 ms duplex-only thinker on bundled example windows
# (teacher-forced vs free-running sequential generation).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "run setup_venv.sh first"; exit 1; }
BASE_MODEL=${BASE_MODEL:-"$ROOT/models/qwen3.5-2b"}
THINKER_CKPT=${THINKER_CKPT:-"$ROOT/checkpoints/thinker/s2b_duplex_80ms_duplexonly_v2_step500.pt"}
WINDOWS=${WINDOWS:-"constructed/test/sup-06ac78c0_w0,constructed/test/corr-19cb0f70-at_w0"}
[ -d "$BASE_MODEL" ] || { echo "missing base model: $BASE_MODEL (run download_models.sh)"; exit 1; }
[ -f "$THINKER_CKPT" ] || { echo "missing thinker checkpoint: $THINKER_CKPT"; exit 1; }
CODES="$ROOT/code"
[ -d "$CODES/aiden_2b_training" ] || CODES="$ROOT/codes"     # a git clone has the source here
[ -d "$CODES/aiden_2b_training/benchmark_tools" ] || { echo "run setup_venv.sh first"; exit 1; }
export AIDEN_CACHE_DIR=${AIDEN_CACHE_DIR:-"$ROOT/data"}
export AIDEN_BOOK_C=${AIDEN_BOOK_C:-"$ROOT/data/book_C.npy"}
export PYTHONPATH="$CODES/aiden_2b_training/benchmark_tools:$CODES/aiden_inference/benchmark_tools:${PYTHONPATH:-}"
mkdir -p "$ROOT/outputs"
cd "$CODES/aiden_2b_training/benchmark_tools"
exec "$PY" -B evaluate_sequential_80ms_5090.py \
  --ckpt "$THINKER_CKPT" \
  --model "$BASE_MODEL" \
  --root "$ROOT/examples/windows" \
  --windows "$WINDOWS" \
  --out "$ROOT/outputs/thinker_demo.json" \
  "$@"
