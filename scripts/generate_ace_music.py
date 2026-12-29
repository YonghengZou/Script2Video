#!/usr/bin/env python3
"""Generate a song or instrumental BGM track using the ACE Music API.

Follows https://acemusic.ai/api-docs/quickstart.md and https://api.acemusic.ai/v1/guide?lang=en.
NOTE: ACE Music API is PAID ($0.12/song for acemusic1.0, $0.15/song for acemusic1.1-preview).

Examples:
    # Song with lyrics:
    python scripts/generate_ace_music.py \
      --caption "Lo-fi hip hop, mellow male vocal, dusty drums, warm Rhodes" \
      --lyrics "[Verse]\nCoffee on the window sill\n[Chorus]\nTake it slow, take it slow" \
      --output song.mp3

    # Instrumental background music (90s):
    python scripts/generate_ace_music.py \
      --caption "Minimalist cinematic tech ambient, subtle warm synth pads, gentle pulse, clean mix" \
      --instrumental --duration 90 --output bgm.mp3

    # Resume a task without resubmitting / double-charging:
    ACE_TASK_ID=<task_id> python scripts/generate_ace_music.py --output song.mp3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "https://api.acemusic.ai"


def _load_api_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    key = os.environ.get("ACE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing ACE_API_KEY environment variable (or add it to .env).")
    return key


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate audio with the ACE Music API")
    parser.add_argument("--caption", help="Style description (English works best, max 2000 chars)")
    parser.add_argument("--lyrics", default="", help="Lyrics with section tags like [Verse] [Chorus]")
    parser.add_argument("--lyrics-file", type=Path, default=None, help="Read lyrics from a UTF-8 file")
    parser.add_argument("--instrumental", action="store_true", help="Generate instrumental BGM (no vocals)")
    parser.add_argument("--duration", type=float, default=None, help="Target duration in seconds (30-360)")
    parser.add_argument(
        "--model",
        default="acemusic1.0",
        choices=("acemusic1.0", "acemusic1.1-preview"),
        help="ACE Music model ($0.12 for 1.0, $0.15 for 1.1-preview)",
    )
    parser.add_argument("--format", default="mp3", choices=("mp3", "wav", "flac"), help="Audio output format")
    parser.add_argument("--output", type=Path, default=Path("song.mp3"), help="Output audio file path")
    parser.add_argument("--timeout", type=int, default=900, help="Max polling wait in seconds")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = _load_api_key()
    base = os.environ.get("ACE_API_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}

    task_id = os.environ.get("ACE_TASK_ID", "").strip()
    resuming = bool(task_id)

    if resuming:
        task = {"task_id": task_id, "status": "queued"}
        print(f"Resuming existing task: {task_id}", flush=True)
    else:
        if not args.caption:
            print("Error: --caption is required unless resuming via ACE_TASK_ID.", file=sys.stderr)
            return 2

        lyrics = args.lyrics.replace("\\n", "\n")
        if args.lyrics_file:
            lyrics = args.lyrics_file.read_text(encoding="utf-8")

        params: dict = {
            "model": args.model,
            "caption": args.caption,
            "formats": [args.format],
        }
        if args.instrumental:
            params["instrumental"] = True
        elif lyrics.strip():
            params["lyrics"] = lyrics
        if args.duration is not None:
            if not (30 <= args.duration <= 360):
                print("Error: --duration must be between 30 and 360 seconds.", file=sys.stderr)
                return 2
            params["duration_sec"] = args.duration

        body = {"capability": "song_generate", "params": params}
        idempotency_key = os.environ.get("ACE_IDEMPOTENCY_KEY", "").strip() or str(uuid.uuid4())
        print(f"Idempotency-Key: {idempotency_key}", flush=True)

        resp = requests.post(
            f"{base}/v1/tasks",
            headers={**headers, "Idempotency-Key": idempotency_key},
            json=body,
            timeout=120,
        )
        resp.raise_for_status()
        task = resp.json()
        task_id = task["task_id"]
        print(f"Submitted task: {task_id} (status={task.get('status')})", flush=True)

    # Poll until succeeded or failed (15-minute default script deadline)
    deadline = time.monotonic() + args.timeout
    wait = 0.0 if resuming else 5.0
    retry_wait = 5.0
    while task.get("status") not in ("succeeded", "failed"):
        remaining = deadline - time.monotonic()
        if remaining <= wait:
            raise TimeoutError(
                f"Wait limit reached; rerun with ACE_TASK_ID={task_id}. Do not resubmit."
            )
        if wait > 0:
            time.sleep(wait)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Wait limit reached; rerun with ACE_TASK_ID={task_id}. Do not resubmit."
            )
        try:
            resp = requests.get(
                f"{base}/v1/tasks/{task_id}",
                headers=headers,
                timeout=min(30.0, remaining),
            )
        except requests.RequestException as exc:
            print(f"Transient poll error ({exc}); retrying in {retry_wait:.0f}s...", flush=True)
            wait = retry_wait
            retry_wait = min(retry_wait * 2, 60.0)
            continue

        if resp.status_code == 429 or resp.status_code >= 500:
            try:
                err = resp.json().get("error", {})
            except ValueError:
                err = {}
            if err.get("retryable") is False:
                resp.raise_for_status()
            after = err.get("retry_after_sec")
            wait = (
                float(after)
                if isinstance(after, (int, float))
                and not isinstance(after, bool)
                and 0 < after < float("inf")
                else retry_wait
            )
            retry_wait = min(retry_wait * 2, 60.0)
            continue

        resp.raise_for_status()
        task = resp.json()
        print(f"  status: {task.get('status')}", flush=True)
        wait = 5.0
        retry_wait = 5.0

    if task.get("status") != "succeeded":
        raise RuntimeError(json.dumps(task.get("error", task), ensure_ascii=False))

    result = task["result"]
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(".result.json")
    meta_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    songs = result.get("songs") or []
    url = songs[0].get("audio_url") if songs else None
    if not url:
        raise RuntimeError(f"Task succeeded but no audio_url found. See {meta_path}")

    # Signed download links require no API key and expire after 7 days.
    audio_resp = requests.get(url, timeout=300)
    audio_resp.raise_for_status()
    out_path.write_bytes(audio_resp.content)
    price = task.get("price_usd")
    print(f"Saved {out_path} ({len(audio_resp.content) // 1024} KB)" + (f" | price_usd={price}" if price is not None else ""))
    print(f"Metadata saved to {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
