"""Configuration and environment loading helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load config.yaml and populate environment variables from .env."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    path = config_path or (PROJECT_ROOT / "config.yaml")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def require_env(name: str, hint: str = "") -> str:
    """Return a non-empty environment variable or raise a clear RuntimeError."""
    value = os.environ.get(name, "").strip()
    if not value:
        extra = f" {hint}" if hint else ""
        raise RuntimeError(f"Missing required environment variable: {name}.{extra}")
    return value


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
