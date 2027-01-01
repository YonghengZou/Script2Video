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

# Transient HTTP statuses worth retrying; anything else in 4xx fails fast.
_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_RETRY_BASE_DELAY_SEC = 2.0
_DOWNLOAD_ERRORS = (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)


def _retry_delay(retry_number: int, base: float = _RETRY_BASE_DELAY_SEC) -> float:
    """Exponential backoff for the 1-based retry number: base, 2*base, 4*base, ..."""
    return base * (2 ** (retry_number - 1))


def _request_with_retries(
    method: str,
    url: str,
    *,
    headers: Dict[str, str],
    timeout: float,
    max_retries: int,
    label: str,
    retry_timeout: bool = True,
    base_delay: float = _RETRY_BASE_DELAY_SEC,
    **kwargs: Any,
) -> requests.Response:
    """Send a request, retrying transient failures with exponential backoff.

    Retries up to ``max_retries`` times (total attempts = 1 + max_retries) on
    connection errors and HTTP 408/429/5xx. Timeouts are only retried when
    ``retry_timeout`` is true. A final non-retryable/retry-exhausted response is
    returned as-is; callers turn its status into a provider-specific error.
    """
    retry_number = 0
    while True:
        try:
            resp = requests.request(method, url, headers=headers, timeout=timeout, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if isinstance(exc, requests.Timeout) and not retry_timeout:
                raise
            retry_number += 1
            if retry_number > max_retries:
                raise
            delay = _retry_delay(retry_number, base_delay)
            print(
                f"  [video_gen] {label} request error ({exc}); retrying in {delay:.0f}s "
                f"({retry_number}/{max_retries})..."
            )
            time.sleep(delay)
            continue
        if resp.status_code in _RETRYABLE_STATUS and retry_number < max_retries:
            retry_number += 1
            delay = _retry_delay(retry_number, base_delay)
            print(
                f"  [video_gen] {label} HTTP {resp.status_code}; retrying in {delay:.0f}s "
                f"({retry_number}/{max_retries})..."
            )
            resp.close()
            time.sleep(delay)
            continue
        return resp


def _download_video(video_url: str, out_path: Path, timeout_sec: int, max_retries: int) -> Path:
    """Download the generated clip, retrying transient network/HTTP failures."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    for attempt in range(1, max_retries + 2):
        retryable = False
        try:
            with requests.get(video_url, timeout=timeout_sec, stream=True) as resp:
                if resp.status_code >= 400:
                    retryable = resp.status_code in _RETRYABLE_STATUS
                    raise RuntimeError(f"Video download HTTP {resp.status_code}: {video_url[:120]}")
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            fh.write(chunk)
            if tmp_path.stat().st_size < 10_000:
                retryable = True
                raise RuntimeError(
                    f"Downloaded video file is suspiciously small ({tmp_path.stat().st_size} bytes)"
                )
            tmp_path.replace(out_path)
            return out_path
        except Exception as exc:  # noqa: BLE001
            tmp_path.unlink(missing_ok=True)
            retryable = retryable or isinstance(exc, _DOWNLOAD_ERRORS)
            if retryable and attempt <= max_retries:
                delay = _retry_delay(attempt)
                print(
                    f"  [video_gen] download attempt {attempt} failed ({exc}); "
                    f"retrying in {delay:.0f}s ({attempt}/{max_retries})..."
                )
                time.sleep(delay)
                continue
            raise
    raise RuntimeError(f"Video download failed after {max_retries + 1} attempts: {video_url[:120]}")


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
    max_retries = max(0, int(vgen_cfg.get("max_retries", 3)))
    return _download_video(video_url, out_path, timeout_sec, max_retries)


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
    max_retries = max(0, int(vgen_cfg.get("max_retries", 3)))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "image_url": _image_to_data_uri(image_path),
    }

    try:
        resp = _request_with_retries(
            "POST",
            ZHIPU_SUBMIT_URL,
            headers=headers,
            json=payload,
            timeout=submit_timeout,
            max_retries=max_retries,
            label="submit",
            # A timed-out submit may already have created a (billable) task, so
            # only retry it on an explicit transient HTTP response or connection
            # error; plain timeouts fail fast instead of risking a duplicate.
            retry_timeout=False,
        )
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Zhipu submit timed out after {submit_timeout:.0f}s; not retrying to avoid "
            f"creating a duplicate task: {exc}"
        ) from exc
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
        poll = _request_with_retries(
            "GET",
            result_url,
            headers=headers,
            timeout=30,
            max_retries=max_retries,
            label="poll",
            base_delay=poll_interval,
        )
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
