#!/usr/bin/env python3
"""Generate instrumental BGM or songs via the api.box Suno API.

Docs: https://docs.api.box/suno-api/generate-music
Base: https://apibox.erweima.ai

Example:
    python scripts/generate_box_music.py \
      --style "Minimalist cinematic tech ambient, warm synth pads, subtle pulse, clean mix" \
      --instrumental --model V6_MINI --output assets/bgm/tech_minimal.mp3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://apibox.erweima.ai"


def _load_api_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    key = os.environ.get("BOX_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing BOX_API_KEY environment variable (or add it to .env).")
    return key


def get_credits(headers: dict) -> float | None:
    try:
        r = requests.get(f"{BASE_URL}/api/v1/generate/credit", headers=headers, timeout=15)
        data = r.json()
        if data.get("code") == 200:
            return float(data["data"])
    except Exception:  # noqa: BLE001
        pass
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate music via api.box Suno API")
    parser.add_argument("--style", default="", help="Music style description (custom mode)")
    parser.add_argument("--prompt", default="", help="Idea description (non-custom) or lyrics (custom)")
    parser.add_argument("--title", default="", help="Optional track title (max 80 chars, custom mode)")
    parser.add_argument("--instrumental", action="store_true", help="Generate instrumental track (no vocals)")
    parser.add_argument(
        "--model",
        default="V6",
        choices=("V6", "V6_MINI", "V6_WILD", "V6_1", "V6_1_WILD"),
        help="Suno V6-series model",
    )
    parser.add_argument("--output", type=Path, default=Path("bgm.mp3"), help="Output MP3 path")
    parser.add_argument("--all-variations", action="store_true", help="Download all generated variations")
    parser.add_argument("--timeout", type=int, default=300, help="Max polling wait in seconds")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = _load_api_key()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    credits_before = get_credits(headers)
    if credits_before is not None:
        print(f"Credits before: {credits_before}", flush=True)

    use_custom = bool(args.style or args.title or args.instrumental)
    payload: dict = {
        "customMode": use_custom,
        "instrumental": bool(args.instrumental),
        "model": args.model,
        "callBackUrl": "https://example.com/callback",
    }
    if use_custom:
        if args.style:
            payload["style"] = args.style
        if args.prompt:
            payload["prompt"] = args.prompt
        if args.title:
            payload["title"] = args.title[:80]
    else:
        if not args.prompt:
            print("Error: provide --style or --prompt.", file=sys.stderr)
            return 2
        payload["prompt"] = args.prompt

    resp = requests.post(f"{BASE_URL}/api/v1/generate", headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 200 or not (data.get("data") or {}).get("taskId"):
        raise RuntimeError(f"api.box submit failed: {json.dumps(data, ensure_ascii=False)}")

    task_id = data["data"]["taskId"]
    print(f"Submitted taskId: {task_id}", flush=True)

    deadline = time.monotonic() + args.timeout
    status = "PENDING"
    detail: dict = {}
    while status not in ("SUCCESS", "CREATE_TASK_FAILED", "GENERATE_AUDIO_FAILED", "SENSITIVE_WORD_ERROR"):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for taskId={task_id}")
        time.sleep(6)
        r = requests.get(
            f"{BASE_URL}/api/v1/generate/record-info",
            headers=headers,
            params={"taskId": task_id},
            timeout=30,
        )
        r.raise_for_status()
        body = r.json()
        if body.get("code") != 200:
            raise RuntimeError(f"api.box poll failed: {json.dumps(body, ensure_ascii=False)}")
        detail = body.get("data") or {}
        status = str(detail.get("status", "PENDING"))
        print(f"  status: {status}", flush=True)

    if status != "SUCCESS":
        raise RuntimeError(f"Generation failed ({status}): {json.dumps(detail, ensure_ascii=False)[:600]}")

    suno_data = ((detail.get("response") or {}).get("sunoData")) or []
    if not suno_data:
        raise RuntimeError(f"SUCCESS returned no sunoData: {json.dumps(detail, ensure_ascii=False)[:600]}")

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(".result.json")
    meta_path.write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")

    tracks = suno_data if args.all_variations else suno_data[:1]
    for i, item in enumerate(tracks, start=1):
        url = item.get("audio_url") or item.get("source_audio_url")
        if not url:
            continue
        target = out_path if len(tracks) == 1 else out_path.with_name(f"{out_path.stem}_{i}{out_path.suffix}")
        audio = requests.get(url, timeout=180)
        audio.raise_for_status()
        target.write_bytes(audio.content)
        dur = item.get("duration")
        print(f"Saved {target} ({len(audio.content) // 1024} KB" + (f", {dur:.1f}s" if isinstance(dur, (int, float)) else "") + ")")

    credits_after = get_credits(headers)
    if credits_after is not None:
        used = (credits_before - credits_after) if credits_before is not None else None
        extra = f" (used {used:g})" if used is not None else ""
        print(f"Credits after: {credits_after}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
