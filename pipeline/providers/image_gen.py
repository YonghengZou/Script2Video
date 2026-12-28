"""Pluggable image generation provider interface (Cloudflare Workers AI free tier)."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any, Dict

import requests
from PIL import Image

from pipeline.config import require_env


def generate_image(prompt: str, out_path: Path, img_cfg: Dict[str, Any]) -> Path:
    """Generate a single image and save it as RGB PNG at out_path."""
    provider = str(img_cfg.get("provider", "cloudflare")).lower()
    if provider == "cloudflare":
        raw_bytes = _cloudflare_generate(prompt, img_cfg)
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
        "Content-Type": "application/json",
    }
    payload = {
        "prompt": prompt,
        "steps": steps,
    }

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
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
