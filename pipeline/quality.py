"""Post-render checks for deliverable media."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict


def validate_render(video_path: Path, cover_path: Path, expected_duration: float, cfg: Dict[str, Any]) -> None:
    """Raise a useful error when a rendered episode is incomplete or unusable."""
    if not video_path.is_file() or video_path.stat().st_size < 10_000:
        raise RuntimeError(f"Rendered video is missing or unexpectedly small: {video_path}")
    if not cover_path.is_file() or cover_path.stat().st_size < 1_000:
        raise RuntimeError(f"Rendered cover is missing or unexpectedly small: {cover_path}")

    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration:stream=codec_type,width,height,duration",
            "-of", "json", str(video_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Rendered video could not be probed: {proc.stderr.strip()}")
    try:
        info = json.loads(proc.stdout)
        duration = float(info["format"]["duration"])
        streams = info.get("streams", [])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Rendered video has invalid media metadata: {exc}") from exc

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not video_streams:
        raise RuntimeError("Rendered video contains no video stream.")
    if not audio_streams:
        raise RuntimeError("Rendered video contains no audio stream.")

    audio_check = subprocess.run(
        [
            "ffmpeg", "-v", "info", "-i", str(video_path), "-map", "0:a:0",
            "-af", "volumedetect", "-f", "null", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if audio_check.returncode != 0:
        raise RuntimeError(f"Rendered audio could not be decoded: {audio_check.stderr.strip()[-600:]}")
    mean_match = re.search(r"mean_volume:\s*(-inf|[-+]?\d+(?:\.\d+)?)\s*dB", audio_check.stderr)
    if mean_match is None or mean_match.group(1) == "-inf":
        raise RuntimeError("Rendered video audio is silent or could not be measured.")

    vcfg = cfg.get("video", {})
    width = int(vcfg.get("width", 1080))
    height = int(vcfg.get("height", 1920))
    actual_width = int(video_streams[0].get("width", 0))
    actual_height = int(video_streams[0].get("height", 0))
    if (actual_width, actual_height) != (width, height):
        raise RuntimeError(
            f"Rendered video is {actual_width}x{actual_height}; expected {width}x{height}."
        )

    # FFmpeg's muxed duration can vary slightly due to frame and audio packet rounding.
    tolerance = max(2.0, expected_duration * 0.02)
    if duration < expected_duration - tolerance:
        raise RuntimeError(
            f"Rendered video is too short ({duration:.1f}s; expected about {expected_duration:.1f}s)."
        )
    if duration > expected_duration + tolerance:
        raise RuntimeError(
            f"Rendered video is unexpectedly long ({duration:.1f}s; expected about {expected_duration:.1f}s)."
        )

    print(
        f"  [quality] passed: {actual_width}x{actual_height}, {duration:.1f}s, "
        f"video + audio streams, cover present"
    )
