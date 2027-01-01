#!/usr/bin/env bash
# Download the public base and external models needed to run the uploaded
# 2B thinker demo and the native duplex server (all public Hugging Face repos).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
HF="$ROOT/.venv/bin/hf"
[ -x "$HF" ] || HF="$ROOT/.venv/bin/huggingface-cli"
[ -x "$HF" ] || { echo "run setup_venv.sh first"; exit 1; }
mkdir -p "$ROOT/models/qwen3.5-2b" "$ROOT/models/moonshine-streaming-small" \
  "$ROOT/models/mimi" "$ROOT/models/cosyvoice2"

echo "[1/4] Qwen/Qwen3.5-2B base model..."
"$HF" download Qwen/Qwen3.5-2B --local-dir "$ROOT/models/qwen3.5-2b"
echo "[2/4] Moonshine Streaming Small ASR..."
"$HF" download UsefulSensors/moonshine-streaming-small --local-dir "$ROOT/models/moonshine-streaming-small"
echo "[3/4] PersonaPlex Mimi tokenizer..."
"$HF" download kyutai/moshiko-pytorch-bf16 \
  --include "tokenizer-e351c8d8-checkpoint125.safetensors" --local-dir "$ROOT/models/mimi"
echo "[4/4] CosyVoice2 acoustic decoder weights..."
"$HF" download FunAudioLLM/CosyVoice2-0.5B \
  --include "cosyvoice2.yaml" "flow.pt" "hift.pt" "campplus.onnx" "speech_tokenizer_v2.onnx" \
  --local-dir "$ROOT/models/cosyvoice2"
[ -f "$ROOT/models/cosyvoice2/aiden_prompt.pt" ] || {
  echo "missing models/cosyvoice2/aiden_prompt.pt (shipped in this repo)"; exit 1;
}
echo "Models ready."
