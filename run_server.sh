#!/usr/bin/env bash
# Launch the native duplex web server using ONLY the uploaded 2B models:
#   - 2B Qwen3.5-2B 80 ms duplex-only thinker (default: current v2 step-250 snapshot)
#   - previous 2B PrimeCV2BridgeV3 talker bridge + 2048-d token table
#   - external Qwen3.5-2B base, CosyVoice2 decoder, Mimi tokenizer, Moonshine ASR
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
PY="$ROOT/.venv/bin/python"
CODE="$ROOT/code/aiden_inference"
[ -x "$PY" ] || { echo "run setup_venv.sh first"; exit 1; }
[ -d "$CODE/duplex/live_5090" ] || { echo "run setup_venv.sh first"; exit 1; }

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8998}
AIDEN_DUPLEX_CKPT=${AIDEN_DUPLEX_CKPT:-"$ROOT/checkpoints/thinker/s2b_duplex_80ms_duplexonly_v2_step500.pt"}
AIDEN_BRIDGE_CKPT=${AIDEN_BRIDGE_CKPT:-"$ROOT/checkpoints/talker/cv2_bridge_2b_v1_bridge_best_pred.pt"}
AIDEN_WORKER_MODEL=${AIDEN_WORKER_MODEL:-"$ROOT/models/qwen3.5-2b"}
AIDEN_WORKER_TOK_TABLE=${AIDEN_WORKER_TOK_TABLE:-"$ROOT/checkpoints/talker/qwen_tok_full_2048.pt"}
AIDEN_PREFIX_NPY=${AIDEN_PREFIX_NPY:-"$ROOT/data/prefix_ids.npy"}
AIDEN_STREAM_WORKER=${AIDEN_STREAM_WORKER:-stream_worker_2b.py}
AIDEN_VOICE_PYTHON=${AIDEN_VOICE_PYTHON:-$PY}
AIDEN_DUPLEX_PYTHON=${AIDEN_DUPLEX_PYTHON:-$PY}
AIDEN_ASR_BACKEND=${AIDEN_ASR_BACKEND:-moonshine}
AIDEN_ROOT=${AIDEN_ROOT:-$ROOT}
AIDEN_CODE_DIR=${AIDEN_CODE_DIR:-$CODE/benchmark_tools}
AIDEN_CACHE_DIR=${AIDEN_CACHE_DIR:-$ROOT/data}
AIDEN_BOOK_C=${AIDEN_BOOK_C:-$ROOT/data/book_C.npy}
AIDEN_COSYVOICE_SRC=${AIDEN_COSYVOICE_SRC:-$CODE/vendor/cosyvoice_src}
AIDEN_COSYVOICE2_DIR=${AIDEN_COSYVOICE2_DIR:-$ROOT/models/cosyvoice2}
AIDEN_MOSHI_SRC=${AIDEN_MOSHI_SRC:-$CODE/vendor/personaplex}
AIDEN_MIMI_CKPT=${AIDEN_MIMI_CKPT:-$ROOT/models/mimi/tokenizer-e351c8d8-checkpoint125.safetensors}
AIDEN_MOONSHINE_MODEL=${AIDEN_MOONSHINE_MODEL:-$ROOT/models/moonshine-streaming-small}
AIDEN_TTS_MODEL=${AIDEN_TTS_MODEL:-$ROOT/models/qwen3-tts}
AIDEN_ASR_MODEL=${AIDEN_ASR_MODEL:-$ROOT/models/whisper}

for f in "$AIDEN_DUPLEX_CKPT" "$AIDEN_BRIDGE_CKPT" "$AIDEN_WORKER_TOK_TABLE" \
         "$AIDEN_PREFIX_NPY" "$AIDEN_BOOK_C" "$AIDEN_MIMI_CKPT" \
         "$AIDEN_COSYVOICE2_DIR/flow.pt" "$AIDEN_COSYVOICE2_DIR/hift.pt" \
         "$AIDEN_COSYVOICE2_DIR/aiden_prompt.pt"; do
  [ -e "$f" ] || { echo "missing required asset: $f (run download_models.sh; see README.md)"; exit 1; }
done
[ -d "$AIDEN_WORKER_MODEL" ] || { echo "missing base model: $AIDEN_WORKER_MODEL (run download_models.sh)"; exit 1; }
if [ "$AIDEN_ASR_BACKEND" = "moonshine" ]; then
  [ -d "$AIDEN_MOONSHINE_MODEL" ] || { echo "missing Moonshine ASR model: $AIDEN_MOONSHINE_MODEL"; exit 1; }
fi

export AIDEN_ROOT AIDEN_CODE_DIR AIDEN_CACHE_DIR AIDEN_BOOK_C AIDEN_COSYVOICE_SRC \
  AIDEN_COSYVOICE2_DIR AIDEN_MOSHI_SRC AIDEN_MIMI_CKPT AIDEN_MOONSHINE_MODEL \
  AIDEN_TTS_MODEL AIDEN_ASR_MODEL
export PYTHONPATH="$CODE/duplex/live_5090:$CODE/benchmark_tools:$AIDEN_COSYVOICE_SRC:$AIDEN_COSYVOICE_SRC/third_party/Matcha-TTS:$AIDEN_MOSHI_SRC:${PYTHONPATH:-}"

exec "$PY" -u "$CODE/duplex/live_5090/server.py" \
  --engine native --host "$HOST" --port "$PORT" \
  --duplex-python "$AIDEN_DUPLEX_PYTHON" --voice-python "$AIDEN_VOICE_PYTHON" \
  --native-asr-python "$AIDEN_VOICE_PYTHON" --native-asr-backend "$AIDEN_ASR_BACKEND" \
  --duplex-ckpt "$AIDEN_DUPLEX_CKPT" --bridge-ckpt "$AIDEN_BRIDGE_CKPT" \
  --worker-model "$AIDEN_WORKER_MODEL" --worker-tok-table "$AIDEN_WORKER_TOK_TABLE" \
  --worker-prefix-npy "$AIDEN_PREFIX_NPY" --stream-worker "$AIDEN_STREAM_WORKER" \
  --stream-tick-s 0.08 --duplex-lora-layers 24 --duplex-lora-r 64 --duplex-lora-alpha 128 \
  "$@"
