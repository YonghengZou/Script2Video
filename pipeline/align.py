"""Stage 1: Local forced alignment using stable-ts (audio + script -> cues JSON)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List


def probe_duration(audio_path: Path) -> float:
    """Return audio duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def _normalize_script(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def _group_words_into_cues(
    words: List[Dict[str, Any]],
    max_words: int = 12,
    max_seconds: float = 4.6,
) -> List[Dict[str, Any]]:
    """Split aligned words into readable mobile-friendly subtitle cues without mid-phrase cuts."""
    cues: List[Dict[str, Any]] = []
    buf: List[Dict[str, Any]] = []

    sentence_end = (".", "?", "!", "…", '."', '?"', '!"')
    clause_end = (",", ";", ":", "—", "--", ',"')
    # Avoid ending a cue on dangling function words that naturally introduce the next phrase
    no_end_words = {
        "a", "an", "the", "in", "on", "at", "to", "for", "of", "from", "with", "by", "into",
        "and", "or", "but", "so", "that", "which", "who", "as", "is", "are", "was", "were",
        "be", "been", "being", "will", "would", "can", "could", "should", "has", "have", "had",
        "it", "its", "this", "these", "those", "their", "our", "your", "my", "more", "than",
    }

    def _clean_token(tok: str) -> str:
        return re.sub(r"^[\"'(\[]+|[\"'),.!?;:\]]+$", "", tok.lower())

    def flush(count: int | None = None) -> None:
        nonlocal buf
        chunk = buf if count is None else buf[:count]
        if not chunk:
            return
        buf = [] if count is None else buf[count:]
        start = round(float(chunk[0]["start"]), 3)
        end = round(float(chunk[-1]["end"]), 3)
        if end <= start:
            end = round(start + 0.4, 3)
        text = " ".join(w["word"].strip() for w in chunk if w["word"].strip())
        text = re.sub(r"\s+([,.!?;:])", r"\1", text).strip()
        if text:
            cues.append(
                {
                    "id": len(cues) + 1,
                    "start": start,
                    "end": end,
                    "text": text,
                    "words": chunk.copy(),
                }
            )

    def pick_smart_split() -> int:
        """Choose the most natural split index inside buf when hitting soft length/duration limit."""
        n = len(buf)
        # 1. Prefer the last clause boundary at index >= 4
        for idx in range(n - 1, 3, -1):
            if buf[idx - 1]["word"].endswith(clause_end):
                return idx
        # 2. Avoid ending on a dangling preposition/determiner/conjunction
        for idx in range(n, max(3, n - 4), -1):
            last_w = _clean_token(buf[idx - 1]["word"])
            if last_w not in no_end_words:
                return idx
        return n

    for w in words:
        token = str(w.get("word", "")).strip()
        if not token:
            continue
        item = {
            "word": token,
            "start": round(float(w.get("start", 0.0)), 3),
            "end": round(float(w.get("end", 0.0)), 3),
        }
        buf.append(item)

        duration = item["end"] - buf[0]["start"]
        ends_sentence = token.endswith(sentence_end)
        ends_clause = token.endswith(clause_end)

        if ends_sentence and len(buf) >= 2:
            flush()
        elif ends_clause and (len(buf) >= 6 or duration >= 2.6):
            flush()
        elif len(buf) >= max_words or duration >= max_seconds:
            split_at = pick_smart_split()
            flush(split_at)

    flush()

    # Merge any tiny 1-word leftover cue (e.g. trailing "creates.") into the previous cue
    merged: List[Dict[str, Any]] = []
    for cue in cues:
        if (
            merged
            and len(cue["words"]) <= 2
            and not merged[-1]["text"].endswith(sentence_end)
            and (cue["end"] - merged[-1]["start"]) <= max_seconds + 1.1
        ):
            prev = merged[-1]
            prev["words"].extend(cue["words"])
            prev["end"] = cue["end"]
            text = " ".join(w["word"].strip() for w in prev["words"] if w["word"].strip())
            prev["text"] = re.sub(r"\s+([,.!?;:])", r"\1", text).strip()
        else:
            merged.append(cue)

    cues = merged
    for idx, cue in enumerate(cues, start=1):
        cue["id"] = idx

    # Ensure strictly monotonic non-overlapping cues
    for i in range(1, len(cues)):
        if cues[i]["start"] < cues[i - 1]["end"]:
            mid = round((cues[i]["start"] + cues[i - 1]["end"]) / 2.0, 3)
            cues[i - 1]["end"] = max(cues[i - 1]["start"] + 0.15, mid)
            cues[i]["start"] = cues[i - 1]["end"]
        if cues[i]["end"] <= cues[i]["start"]:
            cues[i]["end"] = round(cues[i]["start"] + 0.3, 3)

    return cues


def _resolve_device(requested: str, torch_mod: Any) -> str:
    req = str(requested or "auto").strip().lower()
    if req != "auto":
        return req
    if getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
        return "cuda"
    return "cpu"


def run_alignment(
    audio_path: Path,
    script_path: Path,
    out_path: Path,
    cfg: Dict[str, Any],
    force: bool = False,
) -> Dict[str, Any]:
    """Align script_path to audio_path and cache result to out_path."""
    if out_path.exists() and not force:
        print(f"  [align] using cached {out_path.name}")
        return json.loads(out_path.read_text(encoding="utf-8"))

    align_cfg = cfg.get("alignment", {})
    sub_cfg = cfg.get("subtitles", {})
    model_name = align_cfg.get("model", "small.en")
    requested_device = align_cfg.get("device", "auto")
    max_words = int(sub_cfg.get("max_en_words", 11))
    max_seconds = float(sub_cfg.get("max_cue_seconds", 4.2))

    script_text = _normalize_script(script_path.read_text(encoding="utf-8"))
    duration = probe_duration(audio_path)

    import stable_whisper  # lazy import so dry-run/render works without loading torch
    import torch

    device = _resolve_device(requested_device, torch)
    print(f"  [align] loading stable-ts model '{model_name}' on {device} (audio {duration:.1f}s)...")

    model = stable_whisper.load_model(model_name, device=device)
    result = model.align(str(audio_path), script_text, language="en")

    words: List[Dict[str, Any]] = []
    for seg in result.segments:
        for w in getattr(seg, "words", []) or []:
            words.append({"word": w.word, "start": w.start, "end": w.end})

    if not words:
        raise RuntimeError("Forced alignment produced no word timestamps.")

    cues = _group_words_into_cues(words, max_words=max_words, max_seconds=max_seconds)
    payload: Dict[str, Any] = {
        "audio_path": str(audio_path),
        "audio_duration_sec": round(duration, 3),
        "script": script_text,
        "cue_count": len(cues),
        "cues": cues,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [align] saved {len(cues)} cues to {out_path.name}")
    return payload
