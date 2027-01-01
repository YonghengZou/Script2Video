"""Pluggable image generation provider interface (Cloudflare Workers AI / SiliconFlow)."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any, Dict

import requests
from PIL import Image

from pipeline.config import require_env

SILICONFLOW_URL = "https://api.siliconflow.cn/v1/images/generations"
# Transient SiliconFlow statuses worth retrying; auth/model errors fail fast.
_SILICONFLOW_RETRYABLE = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def generate_image(
    prompt: str,
    out_path: Path,
    img_cfg: Dict[str, Any],
    negative_prompt: str | None = None,
) -> Path:
    """Generate a single image and save it as RGB PNG at out_path."""
    provider = str(img_cfg.get("provider", "cloudflare")).lower()
    if provider == "cloudflare":
        # Cloudflare FLUX models have no native negative prompt; skipping it
        # also avoids their tendency to draw explicitly banned objects.
        raw_bytes = _cloudflare_generate(prompt, img_cfg)
    elif provider == "siliconflow":
        raw_bytes = _siliconflow_generate(prompt, img_cfg, negative_prompt)
    else:
        raise ValueError(f"Unsupported image_gen provider: {provider}")

    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    img.save(tmp_path, format="PNG")
    tmp_path.replace(out_path)
    return out_path


def _cloudflare_generate(prompt: str, img_cfg: Dict[str, Any]) -> bytes:
    account_id = require_env(
        "CLOUDFLARE_ACCOUNT_ID",
        "Find it in Cloudflare Dashboard → Workers & Pages / AI → Workers AI (right sidebar) and add it to .env.",
    )
    api_token = require_env(
        "CLOUDFLARE_API_TOKEN",
        "Create a Workers AI API token in Cloudflare Dashboard and add it to .env.",
    )
    model = img_cfg.get("model", "@cf/black-forest-labs/flux-1-schnell")
    steps = int(img_cfg.get("steps", img_cfg.get("num_steps", 4)))
    timeout_sec = int(img_cfg.get("timeout_sec", 90))
    max_retries = int(img_cfg.get("max_retries", 3))

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {
        "Authorization": f"Bearer {api_token}",
    }
    if model.startswith("@cf/black-forest-labs/flux-2-"):
        # FLUX.2 models take multipart/form-data (even for prompt-only calls)
        # and default to 768px height, so always send explicit dimensions to
        # keep the square magazine artwork. Klein fixes steps at 4 and rejects
        # the parameter; FLUX.2 dev accepts it.
        width = int(img_cfg.get("width", 1024))
        height = int(img_cfg.get("height", 1024))
        form = {
            "prompt": (None, prompt),
            "width": (None, str(width)),
            "height": (None, str(height)),
        }
        if "klein" not in model:
            form["steps"] = (None, str(steps))
        request_kwargs: Dict[str, Any] = {"files": form}
    else:
        headers["Content-Type"] = "application/json"
        request_kwargs = {"json": {"prompt": prompt, "steps": steps}}

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, timeout=timeout_sec, **request_kwargs)
            if resp.status_code >= 400:
                raise RuntimeError(f"Cloudflare HTTP {resp.status_code}: {resp.text[:350]}")

            ctype = resp.headers.get("Content-Type", "").lower()
            if "application/json" in ctype:
                data = resp.json()
                if not data.get("success", True):
                    raise RuntimeError(f"Cloudflare API error: {data.get('errors')}")
                b64_img = (data.get("result") or {}).get("image")
                if not b64_img:
                    raise RuntimeError(f"Missing result.image in Cloudflare response: {str(data)[:300]}")
                return base64.b64decode(b64_img)
            return resp.content
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries:
                sleep_s = 2 ** attempt
                print(f"  [image_gen] attempt {attempt} failed ({exc}); retrying in {sleep_s}s...")
                time.sleep(sleep_s)

    raise RuntimeError(f"Cloudflare image generation failed after {max_retries} attempts: {last_err}")


def _siliconflow_generate(
    prompt: str, img_cfg: Dict[str, Any], negative_prompt: str | None = None
) -> bytes:
    api_key = require_env(
        "SILICONFLOW_API_KEY",
        "Create an API key in the SiliconFlow console and add SILICONFLOW_API_KEY to .env.",
    )
    model = str(img_cfg.get("model", "Tongyi-MAI/Z-Image-Turbo"))
    url = str(img_cfg.get("endpoint", SILICONFLOW_URL))
    width = int(img_cfg.get("width", 1024))
    height = int(img_cfg.get("height", 1024))
    timeout_sec = int(img_cfg.get("timeout_sec", 180))
    max_retries = max(1, int(img_cfg.get("max_retries", 3)))

    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "image_size": f"{width}x{height}",
    }
    # Optional model-dependent parameters; only send the ones configured.
    for key in ("batch_size", "seed", "num_inference_steps", "guidance_scale"):
        if img_cfg.get(key) is not None:
            payload[key] = img_cfg[key]
    negative = str(img_cfg.get("negative_prompt") or negative_prompt or "").strip()
    if negative:
        payload["negative_prompt"] = negative
    if img_cfg.get("prompt_enhancement") is not None:
        payload["prompt_enhancement"] = bool(img_cfg["prompt_enhancement"])

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if not bool(img_cfg.get("watermark", True)):
        # The platform's implicit watermark always applies. Disabling the
        # explicit label makes the caller responsible for labeling the final
        # output as AI-generated.
        headers["X-Enable-Watermark"] = "0"

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        retryable = True
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
            if resp.status_code >= 400:
                retryable = resp.status_code in _SILICONFLOW_RETRYABLE
                raise RuntimeError(f"SiliconFlow HTTP {resp.status_code}: {resp.text[:350]}")
            data = resp.json()
            images = data.get("images") or []
            if not images or not images[0].get("url"):
                raise RuntimeError(f"Missing images[0].url in SiliconFlow response: {str(data)[:300]}")

            # Generated URLs expire after one hour; download the bytes now.
            image_resp = requests.get(images[0]["url"], timeout=timeout_sec)
            if image_resp.status_code >= 400:
                retryable = image_resp.status_code in _SILICONFLOW_RETRYABLE
                raise RuntimeError(f"SiliconFlow image download HTTP {image_resp.status_code}")
            if len(image_resp.content) < 1000:
                raise RuntimeError(
                    f"SiliconFlow image download too small ({len(image_resp.content)} bytes)"
                )
            return image_resp.content
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if not retryable:
                raise
            if attempt < max_retries:
                sleep_s = 2 ** attempt
                print(f"  [image_gen] attempt {attempt} failed ({exc}); retrying in {sleep_s}s...")
                time.sleep(sleep_s)

    raise RuntimeError(f"SiliconFlow image generation failed after {max_retries} attempts: {last_err}")
