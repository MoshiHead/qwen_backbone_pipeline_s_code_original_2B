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

# The three trained checkpoints are not in the GitHub repository.
echo "[0/5] Aiden checkpoints..."
"$HF" download sadmN/aiden-duplex-2b --revision 66ecf763b11d5ede559930774e0fc0f1e96043a6 \
  --include "checkpoints/*" --local-dir "$ROOT"
echo "[1/5] Qwen/Qwen3.5-2B base model..."
"$HF" download Qwen/Qwen3.5-2B --local-dir "$ROOT/models/qwen3.5-2b"
echo "[2/5] Moonshine Streaming Small ASR..."
"$HF" download UsefulSensors/moonshine-streaming-small --local-dir "$ROOT/models/moonshine-streaming-small"
echo "[3/5] PersonaPlex Mimi tokenizer..."
"$HF" download kyutai/moshiko-pytorch-bf16 \
  --include "tokenizer-e351c8d8-checkpoint125.safetensors" --local-dir "$ROOT/models/mimi"
echo "[4/5] CosyVoice2 acoustic decoder weights..."
"$HF" download FunAudioLLM/CosyVoice2-0.5B \
  --include "cosyvoice2.yaml" "flow.pt" "hift.pt" "campplus.onnx" "speech_tokenizer_v2.onnx" \
  --local-dir "$ROOT/models/cosyvoice2"
echo "[5/5] Qwen3-TTS voice (0.6B; AIDEN_TTS_FALLBACK=1 also fetches the 1.7B)..."
"$HF" download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --revision 85e237c12c027371202489a0ec509ded67b5e4b5 \
  --local-dir "$ROOT/models/qwen3-tts-0.6b"
if [ "${AIDEN_TTS_FALLBACK:-0}" = 1 ]; then
  "$HF" download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir "$ROOT/models/qwen3-tts"
fi
[ -f "$ROOT/models/cosyvoice2/aiden_prompt.pt" ] || {
  echo "missing models/cosyvoice2/aiden_prompt.pt (shipped in this repo)"; exit 1;
}
echo "Models ready."
