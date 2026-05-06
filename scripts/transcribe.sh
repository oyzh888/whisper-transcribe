#!/usr/bin/env bash
# whisper-transcribe — GPU meeting transcription wrapper
# Usage: transcribe.sh <audio> [--fast|--quality|--lang zh|--diarize|--srt|--words]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="$SCRIPT_DIR/transcribe.py"

if [[ $# -lt 1 ]]; then
  echo "Usage: $(basename "$0") <audio|video> [options]"
  echo ""
  echo "Options:"
  echo "  --lang CODE      Language (zh, en, etc). Default: auto-detect"
  echo "  --fast           Batch 32 (faster on H100)"
  echo "  --quality        Batch 8 + higher quality"
  echo "  --bs N           Override batch size"
  echo "  --diarize        Speaker diarization"
  echo "  --srt            Also write SRT subtitles"
  echo "  --words          Word-level timestamps"
  echo "  --out-dir DIR    Output directory (default: next to input)"
  exit 1
fi

# Verify deps
if ! python3 -c "import whisperx" 2>/dev/null; then
  echo "[whisper-transcribe] whisperx not installed. Running setup…" >&2
  bash "$SCRIPT_DIR/setup.sh"
fi

exec python3 "$PY_SCRIPT" "$@"
