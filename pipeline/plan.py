"""Stage 2: LLM translation, storyboard scene planning, and Douyin publish kit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pipeline.providers.llm import generate_json

SYSTEM_PROMPT = """You are a senior bilingual video editor and visual art director producing 9:16 vertical tech/insight videos for Douyin (Chinese audience).
Return ONLY valid JSON matching the requested schema. No extra commentary."""


DEFAULT_BGM_MOODS = ("tech_minimal", "cinematic_tension", "optimistic_pulse", "calm_analytical")


def _build_prompt(aligned: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    sb = cfg.get("storyboard", {})
    min_s = float(sb.get("scene_min_sec", 6.5))
    max_s = float(sb.get("scene_max_sec", 10.5))
    style = sb.get("style_preset", "").strip()
    mood = sb.get("mood_preset", "").strip()
    negative = sb.get("negative_guidance", "").strip()
    total_dur = float(aligned["audio_duration_sec"])
    cues_compact = [
        {"id": c["id"], "start": c["start"], "end": c["end"], "en": c["text"]}
        for c in aligned["cues"]
    ]

    return f"""Given the English voiceover script and its timestamped subtitle cues (total duration: {total_dur:.1f}s), produce:
1. A cohesive, lively visual color palette accent matching the topic — favor bright/light neutrals and at least one warm accent; do NOT make black/obsidian or another dark color the dominant tone. Plus one `bgm_mood` chosen from: {", ".join(DEFAULT_BGM_MOODS)}.
2. A punchy Chinese cover headline (4-10 Chinese characters) and a short Chinese top-hook title (6-14 Chinese characters) for Douyin.
3. A Douyin publishing kit:
   - 3 punchy hook title options
   - 1 concise caption (plain text, NO hashtags inside the caption)
   - 6 hashtags that are strictly grounded in the script's actual topic (do NOT invent unrelated tags)
4. Natural, concise Simplified Chinese translations for EVERY subtitle cue ID (1..{len(cues_compact)}), aiming for <=15 visual characters per line (Latin/numbers count half-width) where possible so mobile captions stay punchy and readable. Keep technical terminology and proper names consistent across the entire script.
5. A sequential storyboard of scenes covering ALL cues from 1 to {len(cues_compact)} continuously with NO gaps or overlaps:
   - Each scene should span roughly {min_s:.1f}–{max_s:.1f} seconds.
   - Alternate motion among: "zoom_in", "zoom_out", "pan_left", "pan_right".
   - Each visual_prompt describes a concrete, memorable, magazine-cover-worthy visual metaphor in English for the scene (subject, framing, lighting, mood, depth). Favor ONE crisp focal subject over crowded multi-figure scenes so generated anatomy and geometry stay sharp. The global style below will be prepended automatically, so focus on the unique subject and composition of THAT scene.
   - Keep every scene aligned with the Global mood preset: uplifting, hopeful and human-friendly. Prefer bright even lighting with warm key light; show people, nature, everyday life or collaborative engineering whenever it fits the story. Do NOT use ominous or dystopian metaphors (dark voids, storms, harsh spotlights, sinister machines, threatening robots, disaster or horror imagery) unless the script explicitly calls for them.
   - STRICT RULE: never include text, letters, numbers, words, UI screenshots, charts with labels, logos, or watermarks in visual_prompt.

Global style preset: {style}

Global mood preset: {mood}

Negative guidance (never depict any of these): {negative}

Full script context:
\"\"\"{aligned['script']}\"\"\"

Subtitle cues:
{json.dumps(cues_compact, ensure_ascii=False)}

Return EXACTLY this JSON schema:
{{
  "topic_palette": "short palette accent description, e.g. sunlit cerulean blue, warm golden highlights, soft daylight white",
  "bgm_mood": "tech_minimal",
  "cover_headline_cn": "string",
  "hook_title_cn": "string",
  "publish": {{
    "titles": ["title 1", "title 2", "title 3"],
    "caption": "string",
    "hashtags": ["#tag1", "#tag2"]
  }},
  "translations": [
    {{"id": 1, "cn": "中文翻译"}}
  ],
  "scenes": [
    {{
      "scene_id": 1,
      "start_cue_id": 1,
      "end_cue_id": 3,
      "motion": "zoom_in",
      "visual_prompt": "concrete English visual description, no text or logos"
    }}
  ]
}}"""


def _normalize_plan(raw: Dict[str, Any], aligned: Dict[str, Any]) -> Dict[str, Any]:
    cues = aligned["cues"]
    total_dur = float(aligned["audio_duration_sec"])
    cue_by_id = {c["id"]: c for c in cues}

    # Merge CN translations cleanly onto cues
    trans_map: Dict[int, str] = {}
    for item in raw.get("translations", []):
        try:
            trans_map[int(item["id"])] = str(item["cn"]).strip()
        except Exception:  # noqa: BLE001
            continue

    missing = [c["id"] for c in cues if not trans_map.get(c["id"])]
    if missing:
        raise RuntimeError(f"LLM plan is missing CN translations for cue IDs: {missing[:10]}")

    merged_cues = [
        {
            "id": c["id"],
            "start": c["start"],
            "end": c["end"],
            "en": c["text"],
            "cn": trans_map[c["id"]],
        }
        for c in cues
    ]

    # Build contiguous scenes covering [0, total_dur]
    raw_scenes = raw.get("scenes") or []
    if not raw_scenes:
        raise RuntimeError("LLM plan returned no scenes.")

    valid_motions = ["zoom_in", "zoom_out", "pan_left", "pan_right"]
    scenes: List[Dict[str, Any]] = []
    for idx, sc in enumerate(raw_scenes, start=1):
        s_cid = max(1, min(len(cues), int(sc.get("start_cue_id", 1))))
        e_cid = max(s_cid, min(len(cues), int(sc.get("end_cue_id", s_cid))))
        motion = str(sc.get("motion", "")).strip()
        if motion not in valid_motions:
            motion = valid_motions[(idx - 1) % len(valid_motions)]
        prompt = str(sc.get("visual_prompt", "")).strip()
        if not prompt:
            raise RuntimeError(f"Scene {idx} has an empty visual_prompt.")
        scenes.append(
            {
                "scene_id": idx,
                "start_cue_id": s_cid,
                "end_cue_id": e_cid,
                "start": float(cue_by_id[s_cid]["start"]),
                "end": float(cue_by_id[e_cid]["end"]),
                "motion": motion,
                "visual_prompt": prompt,
            }
        )

    # Stitch scene boundaries smoothly with zero gaps/overlaps
    scenes[0]["start"] = 0.0
    for i in range(1, len(scenes)):
        boundary = round((scenes[i - 1]["end"] + scenes[i]["start"]) / 2.0, 3)
        boundary = max(scenes[i - 1]["start"] + 1.5, min(total_dur - 1.0, boundary))
        scenes[i - 1]["end"] = boundary
        scenes[i]["start"] = boundary
    scenes[-1]["end"] = round(total_dur, 3)

    for sc in scenes:
        sc["start"] = round(sc["start"], 3)
        sc["end"] = round(sc["end"], 3)
        sc["duration"] = round(max(1.0, sc["end"] - sc["start"]), 3)

    raw_mood = str(raw.get("bgm_mood", "tech_minimal")).strip()
    bgm_mood = raw_mood if raw_mood in DEFAULT_BGM_MOODS else "tech_minimal"

    return {
        "audio_duration_sec": round(total_dur, 3),
        "topic_palette": str(raw.get("topic_palette", "sunlit cerulean blue, warm golden highlights, soft daylight white")).strip(),
        "bgm_mood": bgm_mood,
        "cover_headline_cn": str(raw.get("cover_headline_cn", "")).strip(),
        "hook_title_cn": str(raw.get("hook_title_cn", "")).strip(),
        "publish": raw.get("publish", {}),
        "cues": merged_cues,
        "scenes": scenes,
    }


def _write_publish_md(plan: Dict[str, Any], out_path: Path) -> None:
    pub = plan.get("publish") or {}
    titles = pub.get("titles") or []
    caption = pub.get("caption") or ""
    hashtags = pub.get("hashtags") or []

    lines = [
        "# Douyin Publishing Kit",
        "",
        f"**Cover headline:** {plan.get('cover_headline_cn', '')}",
        f"**Top hook:** {plan.get('hook_title_cn', '')}",
        "",
        "## Title Options",
    ]
    for i, t in enumerate(titles, start=1):
        lines.append(f"{i}. {t}")
    lines.extend(
        [
            "",
            "## Caption",
            caption,
            "",
            "## Hashtags",
            " ".join(hashtags),
            "",
            "## Scene Breakdown",
            f"- Total duration: {plan['audio_duration_sec']:.1f}s",
            f"- Total scenes: {len(plan['scenes'])}",
            f"- Palette: {plan['topic_palette']}",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_planning(
    aligned: Dict[str, Any],
    plan_path: Path,
    publish_md_path: Path,
    cfg: Dict[str, Any],
    force: bool = False,
) -> Dict[str, Any]:
    """Generate and cache bilingual translation + storyboard plan."""
    if plan_path.exists() and not force:
        print(f"  [plan] using cached {plan_path.name}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if not publish_md_path.exists():
            _write_publish_md(plan, publish_md_path)
        return plan

    prompt = _build_prompt(aligned, cfg)
    print(
        f"  [plan] calling {cfg['llm']['provider']}/{cfg['llm']['model']} "
        f"for {len(aligned['cues'])} cues..."
    )
    raw = generate_json(prompt, cfg["llm"], system_instruction=SYSTEM_PROMPT)
    plan = _normalize_plan(raw, aligned)

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_publish_md(plan, publish_md_path)
    print(f"  [plan] saved {len(plan['scenes'])} scenes and {len(plan['cues'])} bilingual cues to {plan_path.name}")
    return plan
