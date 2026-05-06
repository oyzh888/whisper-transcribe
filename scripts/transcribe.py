#!/usr/bin/env python3
"""
whisper-transcribe — GPU meeting transcription using WhisperX.

Defaults:
  - Model: large-v3 fp16
  - Batch size: 16
  - Language: auto-detect
  - Backend: WhisperX (faster-whisper + Pyannote VAD)

Outputs alongside input file:
  <name>.txt           plain transcript
  <name>.segments.txt  timestamped segments
  <name>.json          full result
  <name>.srt           (if --srt)

Benchmarked on H100 80GB:
  90x realtime → 54 min audio in ~36s
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FFMPEG = os.environ.get('WT_FFMPEG', '/opt/ffmpeg/bin/ffmpeg')
if not Path(FFMPEG).exists():
    # Try system ffmpeg
    import shutil
    FFMPEG = shutil.which('ffmpeg') or FFMPEG


def log(msg: str):
    print(f"[whisper-transcribe] {msg}", file=sys.stderr, flush=True)


def to_wav_16k_mono(src: Path, dst: Path):
    """Convert any audio/video to 16kHz mono WAV using ffmpeg."""
    if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
        log(f"Using cached WAV: {dst}")
        return
    log(f"Converting {src.name} → 16kHz mono WAV…")
    cmd = [FFMPEG, '-y', '-i', str(src), '-ar', '16000', '-ac', '1',
           '-c:a', 'pcm_s16le', str(dst)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log(f"ffmpeg error: {result.stderr[-500:]}")
        sys.exit(2)


def fmt_timestamp_srt(seconds: float) -> str:
    h = int(seconds // 3600); m = int((seconds % 3600) // 60)
    s = int(seconds % 60); ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_outputs(result: dict, out_stem: Path, srt: bool, speakers: bool):
    """Write .txt, .segments.txt, .json (and optionally .srt)."""
    segments = result.get('segments', [])

    # Plain text
    with open(out_stem.with_suffix('.txt'), 'w') as f:
        for seg in segments:
            text = seg.get('text', '').strip()
            if speakers and seg.get('speaker'):
                text = f"[{seg['speaker']}] {text}"
            if text:
                f.write(text + '\n')

    # Segments with timestamps
    with open(out_stem.with_suffix('.segments.txt'), 'w') as f:
        for seg in segments:
            t = seg.get('start', 0)
            text = seg.get('text', '').strip()
            speaker = f"[{seg['speaker']}] " if speakers and seg.get('speaker') else ""
            f.write(f"[{t:7.1f}s] {speaker}{text}\n")

    # Full JSON
    with open(out_stem.with_suffix('.json'), 'w') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    # SRT
    if srt:
        with open(out_stem.with_suffix('.srt'), 'w') as f:
            for i, seg in enumerate(segments, 1):
                start = fmt_timestamp_srt(seg.get('start', 0))
                end = fmt_timestamp_srt(seg.get('end', 0))
                text = seg.get('text', '').strip()
                if speakers and seg.get('speaker'):
                    text = f"[{seg['speaker']}] {text}"
                f.write(f"{i}\n{start} --> {end}\n{text}\n\n")


def main():
    ap = argparse.ArgumentParser(
        description='GPU meeting transcription (WhisperX)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument('audio', help='Audio or video file path')
    ap.add_argument('--lang', default=None,
                    help='Language code (zh, en, etc). Default: auto-detect')
    ap.add_argument('--model', default='large-v3',
                    help='Whisper model (default: large-v3)')
    ap.add_argument('--fast', action='store_true',
                    help='Batch 32 (slightly faster on H100)')
    ap.add_argument('--quality', action='store_true',
                    help='Batch 8 + beam 5 (slightly slower, marginally better)')
    ap.add_argument('--bs', type=int, default=None,
                    help='Override batch size')
    ap.add_argument('--diarize', action='store_true',
                    help='Speaker diarization (Pyannote)')
    ap.add_argument('--srt', action='store_true', help='Also write SRT subtitles')
    ap.add_argument('--words', action='store_true',
                    help='Word-level timestamps (forced alignment)')
    ap.add_argument('--device', default='cuda', help='cuda | cpu')
    ap.add_argument('--out-dir', default=None,
                    help='Output directory (default: next to input)')
    args = ap.parse_args()

    src = Path(args.audio).expanduser().resolve()
    if not src.exists():
        log(f"File not found: {src}")
        sys.exit(1)

    # Output stem
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_stem = out_dir / src.stem

    # Determine batch size
    batch_size = args.bs or (32 if args.fast else (8 if args.quality else 16))

    # Convert to WAV if needed (WhisperX needs proper WAV)
    if src.suffix.lower() == '.wav':
        # Validate — a raw s16le dump won't have a RIFF header
        with open(src, 'rb') as f:
            header = f.read(4)
        if header == b'RIFF':
            wav_path = src
        else:
            log("Input has .wav suffix but no RIFF header; re-encoding…")
            wav_path = out_dir / f"{src.stem}.16k.wav"
            to_wav_16k_mono(src, wav_path)
    else:
        wav_path = out_dir / f"{src.stem}.16k.wav"
        to_wav_16k_mono(src, wav_path)

    # Import WhisperX lazily
    log("Loading WhisperX…")
    t0 = time.time()
    import whisperx
    model = whisperx.load_model(
        args.model,
        device=args.device,
        compute_type='float16' if args.device == 'cuda' else 'int8',
        language=args.lang,
    )
    log(f"Model loaded in {time.time()-t0:.1f}s")

    log(f"Transcribing {wav_path.name} (batch={batch_size}, lang={args.lang or 'auto'})…")
    t0 = time.time()
    audio = whisperx.load_audio(str(wav_path))
    audio_sec = len(audio) / 16000

    kwargs = dict(batch_size=batch_size)
    if args.lang:
        kwargs['language'] = args.lang
    result = model.transcribe(audio, **kwargs)
    transcribe_time = time.time() - t0

    # Detected language
    detected = result.get('language', args.lang or '?')
    log(f"Detected language: {detected}")

    # Optional: word-level forced alignment
    if args.words or args.diarize:
        log("Loading alignment model for precise word timestamps…")
        t0 = time.time()
        try:
            align_model, align_meta = whisperx.load_align_model(
                language_code=detected, device=args.device)
            result = whisperx.align(
                result['segments'], align_model, align_meta, audio,
                args.device, return_char_alignments=False)
            log(f"Aligned in {time.time()-t0:.1f}s")
        except Exception as e:
            log(f"⚠️  Alignment failed ({e}); continuing without word-level timestamps")

    # Optional: speaker diarization
    if args.diarize:
        log("Running speaker diarization (Pyannote)…")
        t0 = time.time()
        try:
            hf_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
            diarize_model = whisperx.diarize.DiarizationPipeline(
                use_auth_token=hf_token, device=args.device)
            diarize_segs = diarize_model(audio)
            result = whisperx.assign_word_speakers(diarize_segs, result)
            log(f"Diarization done in {time.time()-t0:.1f}s")
        except Exception as e:
            log(f"⚠️  Diarization failed ({e}); continuing without speaker labels")

    # Write outputs
    write_outputs(result, out_stem, srt=args.srt, speakers=args.diarize)

    total = time.time() - t0 + transcribe_time
    rt_factor = audio_sec / total if total > 0 else 0
    log(f"✓ Done in {total:.1f}s  ({rt_factor:.0f}x realtime)  ·  {audio_sec/60:.1f} min audio")
    log(f"Outputs:")
    for ext in ['.txt', '.segments.txt', '.json'] + (['.srt'] if args.srt else []):
        p = out_stem.with_suffix(ext)
        if p.exists():
            log(f"  {p}")


if __name__ == '__main__':
    main()
