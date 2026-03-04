#!/usr/bin/env python3
"""Limitless Pendant → OpenAI Diarized Transcription → Markdown

Downloads audio from Limitless API, splits into chunks respecting
25MB / 1400s limits, transcribes with gpt-4o-transcribe-diarize,
and outputs speaker-diarized Markdown.

Usage:
    python transcribe.py --start 2026-03-04T10:00:00 --end 2026-03-04T12:00:00 --output transcript.md

Requirements:
    pip install -r requirements.txt
    ffmpeg must be installed and in PATH
"""

import argparse
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI
from pydub import AudioSegment

load_dotenv()

MAX_CHUNK_BYTES = 25 * 1024 * 1024   # 25 MB
MAX_CHUNK_SEC = 1400                  # ~23 min
MAX_CHUNK_MS = MAX_CHUNK_SEC * 1000


def parse_args():
    p = argparse.ArgumentParser(
        description="Limitless Pendant audio → diarized Markdown transcript"
    )
    p.add_argument("--start", required=True,
                   help="Start datetime (e.g. 2026-03-04T10:00:00)")
    p.add_argument("--end", required=True,
                   help="End datetime (e.g. 2026-03-04T12:00:00)")
    p.add_argument("--output", required=True,
                   help="Output Markdown file path")
    p.add_argument("--debug", action="store_true",
                   help="Dump raw API responses to debug_chunk_*.json")
    return p.parse_args()


def to_unix_ms(dt_str: str) -> int:
    """Convert ISO datetime string to Unix milliseconds."""
    dt = datetime.fromisoformat(dt_str)
    return int(dt.timestamp() * 1000)


# ---------------------------------------------------------------------------
# Limitless API
# ---------------------------------------------------------------------------

def download_audio(start_ms: int, end_ms: int) -> bytes:
    """Download Ogg Opus audio from Limitless API with retry."""
    api_key = os.environ["LIMITLESS_API_KEY"]
    url = "https://api.limitless.ai/v1/download-audio"
    headers = {"X-API-Key": api_key}
    params = {"startMs": start_ms, "endMs": end_ms}

    for attempt in range(5):
        try:
            resp = requests.get(url, headers=headers, params=params,
                                timeout=600, stream=True)
            if resp.status_code == 429:
                wait = min(2 ** attempt * 10, 60)
                print(f"  Limitless rate limit (429), retrying in {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.content
        except requests.exceptions.RequestException as e:
            if attempt < 4:
                wait = 2 ** attempt * 5
                print(f"  Request error: {e}, retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError("Failed to download audio after 5 attempts")


# ---------------------------------------------------------------------------
# Chunk splitting
# ---------------------------------------------------------------------------

def export_ogg(segment: AudioSegment) -> bytes:
    """Export AudioSegment to Ogg Opus bytes."""
    buf = io.BytesIO()
    segment.export(buf, format="ogg", codec="opus")
    return buf.getvalue()


def split_chunks(audio: AudioSegment) -> list[tuple[AudioSegment, int]]:
    """Split audio into chunks respecting both byte-size and duration limits.

    Returns list of (chunk_audio, offset_ms).
    """
    chunks = []
    total_ms = len(audio)
    pos = 0

    while pos < total_ms:
        end = min(pos + MAX_CHUNK_MS, total_ms)
        chunk = audio[pos:end]
        size = len(export_ogg(chunk))

        # If over 25 MB, binary-search for the longest chunk that fits
        if size > MAX_CHUNK_BYTES:
            lo, hi = pos + 1000, end
            while hi - lo > 1000:  # 1-second precision
                mid = (lo + hi) // 2
                test_size = len(export_ogg(audio[pos:mid]))
                if test_size <= MAX_CHUNK_BYTES:
                    lo = mid
                else:
                    hi = mid
            end = lo
            chunk = audio[pos:end]

        ogg = export_ogg(chunk)
        duration_s = len(chunk) / 1000
        print(f"  Chunk {len(chunks) + 1}: {duration_s:.0f}s, "
              f"{len(ogg) / 1024 / 1024:.1f} MB")

        chunks.append((chunk, pos))
        pos = end

    return chunks


# ---------------------------------------------------------------------------
# OpenAI transcription
# ---------------------------------------------------------------------------

def transcribe_chunk(client: OpenAI, chunk: AudioSegment,
                     idx: int, debug: bool = False) -> dict:
    """Transcribe one chunk with gpt-4o-transcribe-diarize."""
    ogg_bytes = export_ogg(chunk)
    buf = io.BytesIO(ogg_bytes)
    buf.name = f"chunk_{idx:03d}.ogg"

    for attempt in range(5):
        try:
            resp = client.audio.transcriptions.create(
                model="gpt-4o-transcribe-diarize",
                file=buf,
                response_format="diarized_json",
                language="ja",
            )

            # Parse response — SDK may return str, Pydantic model, or dict
            if isinstance(resp, str):
                data = json.loads(resp)
            elif hasattr(resp, "model_dump"):
                data = resp.model_dump()
            elif isinstance(resp, dict):
                data = resp
            else:
                data = json.loads(str(resp))

            if debug:
                dbg_path = f"debug_chunk_{idx:03d}.json"
                Path(dbg_path).write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(f"  [DEBUG] Chunk {idx} → {dbg_path}")

            return data

        except Exception as e:
            err = str(e)
            is_rate = ("429" in err or "rate" in err.lower()
                       or "quota" in err.lower())
            if is_rate or attempt < 4:
                wait = min(2 ** attempt * 10, 120)
                label = "rate limit" if is_rate else "error"
                print(f"  OpenAI {label}: {e}, retrying in {wait}s...")
                time.sleep(wait)
                buf.seek(0)
                continue
            raise

    raise RuntimeError(f"Failed to transcribe chunk {idx} after 5 attempts")


# ---------------------------------------------------------------------------
# Merge & format
# ---------------------------------------------------------------------------

def merge_segments(results: list[dict],
                   offsets_ms: list[int]) -> list[dict]:
    """Merge diarized segments from all chunks with offset correction."""
    merged = []
    for data, offset_ms in zip(results, offsets_ms):
        offset_s = offset_ms / 1000.0
        segments = data.get("segments", [])
        for seg in segments:
            merged.append({
                "speaker": seg.get("speaker", "Unknown"),
                "start": seg.get("start", 0) + offset_s,
                "end": seg.get("end", 0) + offset_s,
                "text": seg.get("text", "").strip(),
            })
    merged.sort(key=lambda x: x["start"])
    return merged


def fmt_ts(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def to_markdown(segments: list[dict], start_dt: str, end_dt: str) -> str:
    """Render segments as Markdown."""
    start = datetime.fromisoformat(start_dt)
    end = datetime.fromisoformat(end_dt)
    lines = [
        "# トランスクリプト",
        f"日時：{start.strftime('%Y-%m-%d %H:%M')}〜{end.strftime('%H:%M')}",
        "",
        "---",
        "",
    ]
    for seg in segments:
        if not seg["text"]:
            continue
        lines.append(f"**{seg['speaker']}** `{fmt_ts(seg['start'])}`")
        lines.append(seg["text"])
        lines.append("")
    return "\n".join(lines)


def save_partial(results, offsets_ms, start_dt, end_dt, output_path):
    """Save partial results (called on chunk failure)."""
    if not results:
        return
    segments = merge_segments(results, offsets_ms)
    md = to_markdown(segments, start_dt, end_dt)
    Path(output_path).write_text(md, encoding="utf-8")
    print(f"  Partial result saved → {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    for key in ("LIMITLESS_API_KEY", "OPENAI_API_KEY"):
        if not os.environ.get(key):
            print(f"Error: {key} not set. Copy .env.example to .env and fill in.",
                  file=sys.stderr)
            sys.exit(1)

    start_ms = to_unix_ms(args.start)
    end_ms = to_unix_ms(args.end)

    # Step 1: Download
    print("[1/4] Downloading audio from Limitless...")
    print(f"  Range: {args.start} → {args.end}")
    audio_bytes = download_audio(start_ms, end_ms)
    print(f"  Downloaded {len(audio_bytes) / 1024 / 1024:.1f} MB")

    # Step 2: Split
    print("[2/4] Loading and splitting audio...")
    audio = AudioSegment.from_ogg(io.BytesIO(audio_bytes))
    total_s = len(audio) / 1000
    print(f"  Duration: {total_s:.0f}s ({total_s / 60:.1f} min)")
    chunks = split_chunks(audio)
    print(f"  → {len(chunks)} chunk(s)")

    # Step 3: Transcribe
    print("[3/4] Transcribing with gpt-4o-transcribe-diarize...")
    client = OpenAI()
    results = []
    offsets_ms = []

    for i, (chunk, offset) in enumerate(chunks):
        print(f"  Chunk {i + 1}/{len(chunks)}...")
        try:
            data = transcribe_chunk(client, chunk, i, debug=args.debug)
            results.append(data)
            offsets_ms.append(offset)
        except Exception as e:
            print(f"  ERROR on chunk {i + 1}: {e}", file=sys.stderr)
            save_partial(results, offsets_ms, args.start, args.end, args.output)
            sys.exit(1)

    # Step 4: Output
    print("[4/4] Generating Markdown...")
    segments = merge_segments(results, offsets_ms)
    md = to_markdown(segments, args.start, args.end)
    Path(args.output).write_text(md, encoding="utf-8")
    print(f"  Output: {args.output} ({len(segments)} segments)")
    print("Done!")


if __name__ == "__main__":
    main()
