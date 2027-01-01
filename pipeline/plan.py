"""Stage 2: LLM translation, storyboard scene planning, and Douyin publish kit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from pipeline.providers.llm import generate_json

SYSTEM_PROMPT = """You are a senior bilingual video editor and visual art director producing 9:16 vertical tech/insight videos for Douyin (Chinese audience).
Return ONLY valid JSON matching the requested schema. No extra commentary."""


DEFAULT_BGM_MOODS = ("tech_minimal", "cinematic_tension", "optimistic_pulse", "calm_analytical")

_VISUAL_TEXT_RE = re.compile(
    r"\b(?:text|letters?|words?|numbers?|logos?|watermarks?|labels?|signage|billboards?|captions?|UI|writing)\b",
    re.IGNORECASE,
)
_BRAND_STYLE_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,})\b"
)
_COMMON_TECH_ACRONYMS = {"AI", "API", "AR", "CPU", "GPU", "LED", "LLM", "RGB", "VR"}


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
   - Audience: general Chinese Douyin viewers with no specialist background. Use only claims supported by the script.
   - Open on the most surprising existing claim, question, or real-world consequence. Make the first visual immediately understandable; avoid a generic laboratory establishing shot.
   - Shape the sequence as hook → why it matters → concrete example or evidence → clear takeaway. Choose the strongest opening and payoff already present in the narration; do not invent facts, outcomes, or spoken lines.
   - Prefer specific actions and recognizable situations over decorative technology metaphors. Keep the recurring visual anchor present as a supporting motif, varying its prominence so each scene's subject stays clear.
   - Keep each scene focused on one idea. When the narration changes idea, change the visual action or composition too.
   - Plan the scenes as one visual story with a clear opening, development and payoff, not as standalone illustrations.
   - First define one simple recurring visual anchor as a concise, concrete description. Prefer a distinctive object with stable traits (shape, material, and color); use a recurring person only when that person is central to the story.
   - Carry the same anchor through every scene. Repeat its defining traits in each `visual_prompt`, while changing what it is doing or what it means as the narration progresses. Do not replace it with a new symbol halfway through.
   - Make each scene feel like it follows from the previous one: carry forward a location, object, action, or composition where it fits, and describe a visible change or next beat instead of restarting from an unrelated image.
   - Alternate motion among: "zoom_in", "zoom_out", "pan_left", "pan_right".
   - Each visual_prompt describes a concrete, memorable, magazine-cover-worthy visual metaphor in English for the scene (subject, framing, lighting, mood, depth). Favor ONE crisp focal subject over crowded multi-figure scenes so generated anatomy and geometry stay sharp. The global style below will be prepended automatically, so focus on the unique subject and composition of THAT scene.
   - Keep every scene aligned with the Global mood preset: uplifting, hopeful and human-friendly. Prefer bright even lighting with warm key light; show people, nature, everyday life or collaborative engineering whenever it fits the story. Do NOT use ominous or dystopian metaphors (dark voids, storms, harsh spotlights, sinister machines, threatening robots, disaster or horror imagery) unless the script explicitly calls for them.
   - STRICT RULE: use generic, unbranded environments and objects. Never name or depict a company, product, organization, logo, or trademark; translate script references into generic visual descriptions (for example, "a modern electric car" or "a reusable rocket").
   - STRICT RULE: never depict or request text, letters, numbers, words, UI screenshots, labeled charts, signs, logos, or watermarks. If a map or diagram appears, it must use abstract, unlabeled geometry with no place names, pins, legends, or numbers. Represent information with light and simple shapes instead.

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
  "visual_anchor": "one concise, concrete description of the recurring object or motif, including stable shape, material and color traits",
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

    visual_anchor = str(raw.get("visual_anchor", "")).strip()
    if not visual_anchor:
        raise RuntimeError("LLM plan is missing the recurring visual_anchor.")

    visual_issues: List[str] = []
    prompts_to_check = [(f"scene {scene['scene_id']}", scene["visual_prompt"]) for scene in scenes]
    prompts_to_check.append(("visual_anchor", visual_anchor))
    for label, prompt_text in prompts_to_check:
        text_match = _VISUAL_TEXT_RE.search(prompt_text)
        brand_matches = [
            term
            for term in _BRAND_STYLE_RE.findall(prompt_text)
            if term not in _COMMON_TECH_ACRONYMS
        ]
        if text_match or brand_matches:
            reasons = []
            if text_match:
                reasons.append(f"text/logo cue '{text_match.group(0)}'")
            if brand_matches:
                reasons.append(f"brand-like name(s) {', '.join(sorted(set(brand_matches)))}")
            visual_issues.append(f"{label}: " + "; ".join(reasons))
    if visual_issues:
        raise RuntimeError(
            "Storyboard contains visual text or brand references; no images were generated. "
            "Re-run planning so these prompts use generic unbranded, unlabeled visuals:\n  - "
            + "\n  - ".join(visual_issues)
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
        "visual_anchor": visual_anchor,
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
