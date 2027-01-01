#!/usr/bin/env bash
# Reproduce the 2B 80 ms duplex-only Nemotron-inspired continuation.
# Usage: bash train_thinker_80ms_duplexonly_v2.sh
set -u
ROOT=${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
CODE=${CODE:-"$ROOT/code/aiden_2b_training/benchmark_tools"}
PY=${PY:-"$ROOT/.venv/bin/python"}
WINDOWS=${WINDOWS:-/workspace/fd_work/duplex_windows_v3_80ms}
MODEL=${MODEL:-"$ROOT/models/qwen3.5-2b"}
INIT_CKPT=${INIT_CKPT:-"$ROOT/checkpoints/thinker/s2b_duplex_80ms_duplexonly_v2_step500.pt"}
OUT=${OUT:-"$ROOT/outputs/s2b_duplex_80ms_duplexonly_v2"}
export AIDEN_CACHE_DIR=${AIDEN_CACHE_DIR:-"$ROOT/data"}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NO_CUDA_GRAPH=1
cd "$CODE" || exit 1
exec "$PY" -B duplex_thinker_s34_5090.py train \
  --windows "$WINDOWS" --model "$MODEL" --init-ckpt "$INIT_CKPT" --out "$OUT" \
  --stream-contract stream_v4 --allow-audio-mismatch \
  --final-delay-ticks 8 --asr-tokens-per-tick 2 --tool-tokens-per-tick 2 \
  --lora-layers 24 --lora-r 64 --lora-alpha 128 \
  --duplex-only \
  --w-respond 4.0 --w-yield 2.5 --w-bc 14.0 --w-echo-cont 8.0 \
  --w-resp 1.0 --w-resp-start 4.0 --w-resp-end 8.0 \
  --w-tok-content 5.0 --w-pad 1.0 --w-sil 0.5 --w-onset-tok 2.5 --w-digit 2.0 --w-cap 1.5 \
  --yield-upweight 5 --bc-upweight 14 --echo-upweight 16 --barge-upweight 4 --corr-upweight 2 \
  --p-own 0.5 --rollout-steps 2 --ss-self-activity --ss-self-feedback \
  --feedback-aug-prob 0.5 --feedback-delay-max 4 --feedback-delay-share 0.35 \
  --feedback-missing-share 0.35 --feedback-drop-prob 0.15 \
  --lr 3e-5 --steps 1500 --batch 1 --accum 4 \
  --no-grad-checkpoint --eval-every 250 --log-every 25
