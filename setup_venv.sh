#!/usr/bin/env bash
# Create the Python environments and, if present, unpack the code archives.
#   .venv      thinker, bridge, CosyVoice2, Mimi, Moonshine, server (transformers 5.x)
#   .venv-tts  Qwen3-TTS only (needs transformers 4.57); AIDEN_SKIP_TTS_VENV=1 skips it
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3.12}
command -v "$PY" >/dev/null 2>&1 || PY=python3
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}

"$PY" -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install -q --upgrade pip
"$ROOT/.venv/bin/pip" install -q --index-url "$TORCH_INDEX" torch==2.8.0 torchaudio==2.8.0
"$ROOT/.venv/bin/pip" install -q transformers==5.23.0 peft==0.22.0 accelerate==1.16.0 \
  tokenizers==0.23.3 safetensors==0.8.0 numpy==2.5.2 aiohttp==3.14.5 \
  soundfile==0.14.0 librosa==1.0.1 scipy "huggingface_hub[hf_transfer]" \
  hyperpyyaml==1.2.3 omegaconf==2.3.1 hydra-core==1.3.8 conformer==0.3.2 \
  diffusers==0.43.0 einops==0.8.2 sentencepiece==0.2.3 sphn==0.2.1 \
  pytorch-lightning==2.6.6 inflect onnxruntime==1.32.0 \
  lightning==2.6.6 gdown==7.0.1 wget==3.2 matplotlib==3.11.2 rich
# Speech gate. --no-deps: everything it needs is installed above, and torch must not change.
"$ROOT/.venv/bin/pip" install -q --no-deps silero-vad==6.3

if [ "${AIDEN_SKIP_TTS_VENV:-0}" != 1 ]; then
  "$PY" -m venv "$ROOT/.venv-tts"
  "$ROOT/.venv-tts/bin/pip" install -q --upgrade pip
  "$ROOT/.venv-tts/bin/pip" install -q --index-url "$TORCH_INDEX" torch==2.8.0 torchaudio==2.8.0
  "$ROOT/.venv-tts/bin/pip" install -q qwen-tts==0.1.1 transformers==4.57.3 soundfile==0.14.0 \
    librosa==1.0.1 numpy==2.5.2
  "$ROOT/.venv-tts/bin/python" -c "import qwen_tts, transformers; print('tts venv ok', transformers.__version__)"
fi

mkdir -p "$ROOT/models" "$ROOT/outputs"
# A git clone already has the source in codes/; run_server.sh and run_model.sh find it there.
[ ! -f "$ROOT/codes/inference_server.zip" ] || mkdir -p "$ROOT/code"
if [ -f "$ROOT/codes/training.zip" ]; then
  rm -rf "$ROOT/code/aiden_2b_training"
  "$ROOT/.venv/bin/python" -m zipfile -e "$ROOT/codes/training.zip" "$ROOT/code"
fi
if [ -f "$ROOT/codes/inference_server.zip" ]; then
  rm -rf "$ROOT/code/aiden_inference"
  "$ROOT/.venv/bin/python" -m zipfile -e "$ROOT/codes/inference_server.zip" "$ROOT/code"
fi
"$ROOT/.venv/bin/python" -c "import torch, transformers; print('venv ok', torch.__version__, transformers.__version__)"
echo "Next: bash download_models.sh (base + external speech models), then bash run_model.sh or bash run_server.sh"
