# whisper-transcribe

GPU-accelerated meeting transcription for Claude Code, tuned for Chinese-English mixed audio.

**~90x realtime on H100** — a 54-minute meeting transcribes in ~36 seconds.

## Quick start

```bash
# From anywhere:
~/.claude/skills/whisper-transcribe/scripts/transcribe.sh meeting.m4a
```

Outputs next to the input:
- `meeting.txt` — plain transcript
- `meeting.segments.txt` — `[12.3s] text` lines
- `meeting.json` — full WhisperX result

## Why this skill

Benchmarked on a 54-min Chinese-English meeting (Adobe H100 80GB):

| Method | Time | Realtime | Quality |
|--------|------|----------|---------|
| openai-whisper (stock) | 18 min | 3x | ❌ Mixes zh/en within segments |
| faster-whisper bs=32 | 28s | 117x | ⚠️ Still mixes zh/en |
| **WhisperX bs=16** ← this skill | **36s** | **90x** | ✅ Correct zh/en splits |

Speed is nearly identical; **quality is dramatically better** — Pyannote VAD correctly segments code-switched speech so Chinese and English don't get smashed into the same line.

## Options

```
transcribe.sh <audio> [options]

  --lang zh|en      Explicit language (faster than auto)
  --fast            bs=32 (marginal speedup, 15 GB VRAM)
  --quality         bs=8 + higher beam (slightly better)
  --diarize         Speaker labels (requires HF token)
  --srt             Also write SRT subtitle file
  --words           Word-level timestamps (forced alignment)
  --out-dir DIR     Output directory
```

## Setup on a fresh machine

```bash
~/.claude/skills/whisper-transcribe/scripts/setup.sh
```

Installs `whisperx` via pip and verifies CUDA + ffmpeg.

## Requirements

- CUDA GPU (H100/H200/A100/etc.)
- Python 3.10+
- `ffmpeg` (uses `/opt/ffmpeg/bin/ffmpeg` if present, else system `ffmpeg`)
- `whisperx` (auto-installed)
- HuggingFace token for `--diarize` only

## File layout

```
~/.claude/skills/whisper-transcribe/
├── SKILL.md                  # Claude Code skill definition
├── README.md                 # This file
└── scripts/
    ├── transcribe.sh         # Shell wrapper
    ├── transcribe.py         # Python implementation
    └── setup.sh              # Install deps
```

## Performance details

On H100 80GB (benchmarked 2026-05-05):
- **GPU util**: ~50% SM activity (memory-bound, normal for whisper)
- **Compute util**: ~26% (power-draw based; whisper is memory-bound, not compute-bound)
- **VRAM**: 9.6 GB at bs=16, 14.5 GB at bs=32
- **Model**: Whisper large-v3 fp16 via CTranslate2

## Credits

- [WhisperX](https://github.com/m-bain/whisperX) — the underlying pipeline (faster-whisper + Pyannote VAD)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — CTranslate2 reimplementation of Whisper
- [Pyannote](https://github.com/pyannote/pyannote-audio) — voice activity detection / diarization

## License

MIT — see LICENSE.
