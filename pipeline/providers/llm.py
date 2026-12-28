"""Pluggable LLM provider interface (Gemini AI Studio free tier implemented)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict

import requests

from pipeline.config import require_env


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def generate_json(prompt: str, llm_cfg: Dict[str, Any], system_instruction: str = "") -> Dict[str, Any]:
    """Generate a structured JSON object using the configured LLM provider."""
    provider = str(llm_cfg.get("provider", "gemini")).lower()
    if provider == "gemini":
        return _gemini_generate_json(prompt, llm_cfg, system_instruction)
    raise ValueError(f"Unsupported LLM provider: {provider}")


def _gemini_generate_json(
    prompt: str, llm_cfg: Dict[str, Any], system_instruction: str = ""
) -> Dict[str, Any]:
    api_key = require_env(
        "GEMINI_API_KEY",
        "Create a free key in Google AI Studio and add it to .env.",
    )
    primary_model = llm_cfg.get("model", "gemini-3-flash-preview")
    fallback_models = [str(m) for m in (llm_cfg.get("fallback_models") or [])]
    models_to_try = [primary_model] + [m for m in fallback_models if m != primary_model]
    temperature = float(llm_cfg.get("temperature", 0.5))
    timeout_sec = int(llm_cfg.get("timeout_sec", 120))

    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    last_err: Exception | None = None
    for model in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(1, 3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
                if resp.status_code in (404, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"{model} HTTP {resp.status_code}: {resp.text[:240]}")
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise RuntimeError(f"{model} returned no candidates: {json.dumps(data)[:400]}")
                parts = candidates[0].get("content", {}).get("parts") or []
                raw_text = "".join(p.get("text", "") for p in parts)
                return json.loads(_strip_json_fences(raw_text))
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"  [llm] {model} attempt {attempt} failed ({exc})")
                if attempt < 2 and "HTTP 404" not in str(exc):
                    time.sleep(2 ** attempt)
                else:
                    break

    raise RuntimeError(f"Gemini JSON generation failed across {models_to_try}: {last_err}")
