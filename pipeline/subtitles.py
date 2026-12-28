"""Stage 4: Douyin 9:16 bilingual ASS subtitle generator."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, Tuple


def _default_fonts() -> Tuple[str, str]:
    if sys.platform == "darwin":
        return "Hiragino Sans GB", "Helvetica Neue"
    if sys.platform == "win32":
        return "Microsoft YaHei", "Segoe UI"
    return "Noto Sans CJK SC", "DejaVu Sans"


def _fmt_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", "｛")
        .replace("}", "｝")
        .replace("\n", " ")
        .strip()
    )


def _visual_width_cn(text: str) -> float:
    """Estimate line width in CJK-character units (ASCII/Latin counts narrower)."""
    width = 0.0
    for ch in text:
        width += 0.56 if ord(ch) < 128 else 1.0
    return width


def _is_latin_token_boundary(text: str, pos: int) -> bool:
    """Return False if splitting at pos would break inside an ASCII word/number or short product name."""
    if pos <= 0 or pos >= len(text):
        return True
    left, right = text[pos - 1], text[pos]
    # Never split between two ASCII alphanumerics/dots/hyphens
    if left.isascii() and right.isascii() and (left.isalnum() or left in ".-") and (right.isalnum() or right in ".-"):
        return False
    # Never split across a single space joining a Latin/number token (e.g. "Gemini 4 Argon")
    if left == " " and pos >= 2 and text[pos - 2].isascii() and right.isascii() and right.isalnum():
        return False
    if right == " " and pos + 1 < len(text) and left.isascii() and left.isalnum() and text[pos + 1].isascii():
        return False
    return True


def _wrap_cn(text: str, max_visual_chars: float = 15.0) -> str:
    text = text.strip()
    if _visual_width_cn(text) <= max_visual_chars:
        return text

    total_w = _visual_width_cn(text)
    target_w = total_w / 2.0

    # 1. Prefer splitting at Chinese punctuation closest to visual midpoint
    best_pos = None
    best_score = float("inf")
    cur_w = 0.0
    for i, ch in enumerate(text):
        cur_w += 0.56 if ord(ch) < 128 else 1.0
        pos = i + 1
        if 2 < pos < len(text) - 2 and ch in "，。！？；：、":
            diff = abs(cur_w - target_w)
            if diff < best_score:
                best_score = diff
                best_pos = pos

    if best_pos is not None:
        return text[:best_pos].strip() + r"\N" + text[best_pos:].strip()

    # 2. Otherwise pick the safe boundary closest to visual midpoint without breaking Latin/numbers
    cur_w = 0.0
    for i, ch in enumerate(text):
        cur_w += 0.56 if ord(ch) < 128 else 1.0
        pos = i + 1
        if 2 < pos < len(text) - 2 and _is_latin_token_boundary(text, pos):
            diff = abs(cur_w - target_w)
            if diff < best_score:
                best_score = diff
                best_pos = pos

    if best_pos is not None:
        return text[:best_pos].strip() + r"\N" + text[best_pos:].strip()
    return text


def _wrap_en(text: str, max_chars: int = 42) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    # Balanced 2-line split so we don't leave a lone orphan word on line 2
    words = text.split()
    if len(words) < 3:
        return text
    best_split = None
    best_diff = float("inf")
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        if len(l1) <= max_chars + 4 and len(l2) <= max_chars + 4:
            diff = abs(len(l1) - len(l2))
            if diff < best_diff:
                best_diff = diff
                best_split = (l1, l2)
    if best_split is not None:
        return best_split[0] + r"\N" + best_split[1]
    lines = textwrap.wrap(text, width=max_chars, break_long_words=False)
    if len(lines) <= 2:
        return r"\N".join(lines)
    return lines[0] + r"\N" + " ".join(lines[1:])


def build_ass_subtitles(plan: Dict[str, Any], out_path: Path, cfg: Dict[str, Any]) -> Path:
    """Write a Douyin-safe bilingual ASS subtitle file."""
    v = cfg.get("video", {})
    s = cfg.get("subtitles", {})
    w = int(v.get("width", 1080))
    h = int(v.get("height", 1920))

    default_cn, default_en = _default_fonts()
    raw_cn = str(s.get("font_cn", "auto") or "auto").strip()
    raw_en = str(s.get("font_en", "auto") or "auto").strip()
    font_cn = default_cn if raw_cn.lower() == "auto" else raw_cn
    font_en = default_en if raw_en.lower() == "auto" else raw_en
    cn_size = int(s.get("cn_size", 54))
    en_size = int(s.get("en_size", 32))
    cn_color = s.get("cn_color", "&H00FFFFFF")
    en_color = s.get("en_color", "&H00E8DCCB")
    outline_color = s.get("outline_color", "&H000B0E14")
    back_color = s.get("back_color", "&H78000000")
    ml = int(s.get("margin_left", 68))
    mr = int(s.get("margin_right", 138))
    mb_cn = int(s.get("margin_bottom_cn", 535))
    mb_en = int(s.get("margin_bottom_en", 425))
    show_hook = bool(s.get("show_hook_title", True))
    hook_sec = float(s.get("hook_title_seconds", 3.5))
    hook_title = str(plan.get("hook_title_cn", "")).strip()

    header = f"""[Script Info]
Title: Script2Video Bilingual Douyin Subtitles
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CN,{font_cn},{cn_size},{cn_color},&H000000FF,{outline_color},{back_color},1,0,0,0,100,100,1,0,1,3.2,1.6,2,{ml},{mr},{mb_cn},1
Style: EN,{font_en},{en_size},{en_color},&H000000FF,{outline_color},{back_color},0,0,0,0,100,100,0.4,0,1,2.2,1.2,2,{ml},{mr},{mb_en},1
Style: Hook,{font_cn},46,&H00FFFFFF,&H000000FF,{back_color},{back_color},1,0,0,0,100,100,1.5,0,3,14,0,8,60,60,122,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []
    if show_hook and hook_title:
        t0 = _fmt_ass_time(0.15)
        t1 = _fmt_ass_time(min(hook_sec, float(plan.get("audio_duration_sec", hook_sec))))
        events.append(
            f"Dialogue: 2,{t0},{t1},Hook,,0,0,0,,{{\\fad(250,450)}}{_escape_ass(hook_title)}"
        )

    for cue in plan.get("cues", []):
        start = _fmt_ass_time(float(cue["start"]))
        end = _fmt_ass_time(float(cue["end"]))
        cn_text = _wrap_cn(_escape_ass(str(cue.get("cn", ""))))
        en_text = _wrap_en(_escape_ass(str(cue.get("en", ""))))
        if cn_text:
            events.append(f"Dialogue: 1,{start},{end},CN,,0,0,0,,{cn_text}")
        if en_text:
            events.append(f"Dialogue: 0,{start},{end},EN,,0,0,0,,{en_text}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    print(f"  [subtitles] wrote {len(plan.get('cues', []))} bilingual cues to {out_path.name}")
    return out_path
