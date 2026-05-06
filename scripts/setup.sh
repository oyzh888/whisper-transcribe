#!/usr/bin/env bash
# whisper-transcribe setup — installs whisperx + verifies GPU
set -euo pipefail

echo "[setup] Checking CUDA…"
if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "[setup] ⚠️  CUDA not detected. Transcription will use CPU (much slower)."
else
  GPU=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))")
  echo "[setup] ✓ GPU: $GPU"
fi

echo "[setup] Installing whisperx…"
pip install --quiet whisperx faster-whisper

echo "[setup] Verifying ffmpeg…"
if [[ -x /opt/ffmpeg/bin/ffmpeg ]]; then
  echo "[setup] ✓ /opt/ffmpeg/bin/ffmpeg"
elif command -v ffmpeg >/dev/null; then
  echo "[setup] ✓ system ffmpeg: $(command -v ffmpeg)"
else
  echo "[setup] ⚠️  No ffmpeg found. Install with: apt install ffmpeg"
  exit 1
fi

echo "[setup] ✓ Setup complete."
echo ""
echo "Next:"
echo "  $(dirname "$0")/transcribe.sh <your-audio.m4a>"
