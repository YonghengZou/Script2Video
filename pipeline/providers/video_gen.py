"""Pluggable image-to-video (I2V) provider interface (Zhipu BigModel cogvideox-flash)."""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any, Dict

import requests

from pipeline.config import require_env

ZHIPU_SUBMIT_URL = "https://open.bigmodel.cn/api/paas/v4/videos/generations"
ZHIPU_RESULT_URL = "https://open.bigmodel.cn/api/paas/v4/async-result/{task_id}"


def generate_video_clip(
    image_path: Path,
    prompt: str,
    out_path: Path,
    vgen_cfg: Dict[str, Any],
) -> Path:
    """Animate a static image into an MP4 clip saved at out_path."""
    provider = str(vgen_cfg.get("provider", "zhipu")).lower()
    if provider == "zhipu":
        video_url = _zhipu_generate(image_path, prompt, vgen_cfg)
    else:
        raise ValueError(f"Unsupported video_gen provider: {provider}")

    timeout_sec = int(vgen_cfg.get("download_timeout_sec", 90))
    resp = requests.get(video_url, timeout=timeout_sec, stream=True)
    if resp.status_code >= 400:
        raise RuntimeError(f"Video download HTTP {resp.status_code}: {video_url[:120]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    try:
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 128):
                if chunk:
                    fh.write(chunk)
        if tmp_path.stat().st_size < 10_000:
            raise RuntimeError(f"Downloaded video file is suspiciously small ({tmp_path.stat().st_size} bytes)")
        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return out_path


def _image_to_data_uri(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _zhipu_generate(
    image_path: Path,
    prompt: str,
    vgen_cfg: Dict[str, Any],
) -> str:
    api_key = require_env(
        "ZHIPU_API_KEY",
        "Create an API key on Zhipu BigModel (https://open.bigmodel.cn/) and add ZHIPU_API_KEY to .env.",
    )
    model = str(vgen_cfg.get("model", "cogvideox-flash"))
    poll_interval = max(2.0, float(vgen_cfg.get("poll_interval_sec", 5.0)))
    timeout_sec = max(30.0, float(vgen_cfg.get("timeout_sec", 180.0)))
    submit_timeout = max(15.0, float(vgen_cfg.get("submit_timeout_sec", 60.0)))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "image_url": _image_to_data_uri(image_path),
    }

    resp = requests.post(ZHIPU_SUBMIT_URL, headers=headers, json=payload, timeout=submit_timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"Zhipu submit HTTP {resp.status_code}: {resp.text[:350]}")
    data = resp.json()
    task_id = data.get("id")
    if not task_id:
        raise RuntimeError(f"Missing task id in Zhipu response: {str(data)[:300]}")

    result_url = ZHIPU_RESULT_URL.format(task_id=task_id)
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        time.sleep(poll_interval)
        poll = requests.get(result_url, headers=headers, timeout=30)
        if poll.status_code >= 400:
            raise RuntimeError(f"Zhipu poll HTTP {poll.status_code}: {poll.text[:300]}")
        res = poll.json()
        status = str(res.get("task_status", "")).upper()
        if status == "SUCCESS":
            items = res.get("video_result") or []
            if items and items[0].get("url"):
                return str(items[0]["url"])
            raise RuntimeError(f"Zhipu task {task_id} succeeded without video_result url: {str(res)[:300]}")
        if status in ("FAIL", "FAILED", "ERROR", "CANCELLED"):
            raise RuntimeError(f"Zhipu task {task_id} failed ({status}): {str(res)[:300]}")

    raise TimeoutError(f"Zhipu task {task_id} timed out after {timeout_sec:.0f}s")
