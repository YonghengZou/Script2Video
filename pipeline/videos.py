"""Stage 3.5: Optional idempotent AI image-to-video (I2V) clip generation."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pipeline.providers.video_gen import generate_video_clip

_MOTION_HINTS = {
    "zoom_in": "Slow cinematic camera push forward",
    "zoom_out": "Slow cinematic camera pull back",
    "pan_left": "Slow smooth camera pan to the left",
    "pan_right": "Slow smooth camera pan to the right",
}


def _compose_motion_prompt(scene: Dict[str, Any], visual_anchor: str = "") -> str:
    explicit = str(scene.get("motion_prompt", "") or "").strip()
    if explicit:
        suffix = " Keep all objects unbranded and add no writing, logos, or map labels."
        return f"{explicit} Preserve the recurring visual anchor: {visual_anchor}.{suffix}" if visual_anchor else f"{explicit}{suffix}"
    cam = _MOTION_HINTS.get(str(scene.get("motion", "zoom_in")), "Slow cinematic camera movement")
    visual = str(scene.get("visual_prompt", "") or "").strip().rstrip(".")
    anchor_note = f" Keep the recurring visual anchor visually unchanged: {visual_anchor}." if visual_anchor else ""
    return (
        f"{cam}, subtle atmospheric motion and natural lighting dynamics. {visual}.{anchor_note} "
        "Keep all objects unbranded and add no writing, logos, or map labels."
    )


def _is_enabled(vgen_cfg: Dict[str, Any]) -> bool:
    raw = vgen_cfg.get("enabled", "auto")
    if isinstance(raw, bool):
        return raw
    val = str(raw).strip().lower()
    if val in ("false", "0", "no", "off"):
        return False
    if val in ("true", "1", "yes", "on"):
        return True
    # "auto": enable only when the provider's API key is configured
    provider = str(vgen_cfg.get("provider", "zhipu")).lower()
    if provider == "zhipu":
        return bool(os.getenv("ZHIPU_API_KEY", "").strip())
    return False


def _select_scene_ids(scenes: List[Dict[str, Any]], vgen_cfg: Dict[str, Any]) -> set[int]:
    mode = str(vgen_cfg.get("mode", "all")).strip().lower()
    all_ids = [int(sc["scene_id"]) for sc in scenes]
    if mode != "hero":
        return set(all_ids)
    max_clips = max(1, int(vgen_cfg.get("max_clips", 3)))
    if len(all_ids) <= max_clips:
        return set(all_ids)
    # Always include the opening hook (first scene), then spread the rest evenly
    selected = {all_ids[0]}
    step = (len(all_ids) - 1) / float(max_clips)
    for k in range(1, max_clips):
        pos = min(len(all_ids) - 1, int(round(k * step)))
        selected.add(all_ids[pos])
    return selected


def run_video_generation(
    plan: Dict[str, Any],
    scene_paths: List[Path],
    clips_dir: Path,
    cfg: Dict[str, Any],
    force: bool = False,
) -> Dict[int, Path]:
    """Generate optional I2V MP4 clips for scenes, keyed by scene_id.

    Falls back gracefully (omits failed scene IDs) when fallback_to_ken_burns is true.
    """
    vgen_cfg = cfg.get("video_gen", {})
    if not _is_enabled(vgen_cfg):
        return {}

    scenes = plan["scenes"]
    visual_anchor = str(plan.get("visual_anchor", "")).strip()
    if len(scenes) != len(scene_paths):
        raise RuntimeError(f"Mismatch: {len(scenes)} scenes vs {len(scene_paths)} image files")

    target_ids = _select_scene_ids(scenes, vgen_cfg)
    clips_dir.mkdir(parents=True, exist_ok=True)
    concurrency = max(1, int(vgen_cfg.get("concurrency", 2)))
    fallback = bool(vgen_cfg.get("fallback_to_ken_burns", True))

    clips: Dict[int, Path] = {}
    tasks: List[Tuple[int, Path, str, Path]] = []

    for sc, img_path in zip(scenes, scene_paths):
        idx = int(sc["scene_id"])
        if idx not in target_ids:
            continue
        out_path = clips_dir / f"scene_{idx:03d}.mp4"
        if out_path.exists() and out_path.stat().st_size > 10_000 and not force:
            clips[idx] = out_path
            continue
        tasks.append((idx, img_path, _compose_motion_prompt(sc, visual_anchor), out_path))

    if not tasks:
        print(f"  [video_gen] all {len(clips)} target clip(s) already cached")
        return clips

    print(
        f"  [video_gen] animating {len(tasks)}/{len(target_ids)} scene(s) via "
        f"{vgen_cfg.get('provider')}/{vgen_cfg.get('model')} (concurrency={concurrency})..."
    )

    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {
            pool.submit(generate_video_clip, img_path, prompt, out_path, vgen_cfg): (idx, out_path)
            for idx, img_path, prompt, out_path in tasks
        }
        for fut in as_completed(future_map):
            idx, out_path = future_map[fut]
            try:
                fut.result()
                clips[idx] = out_path
                print(f"  [video_gen] scene {idx:03d} -> {out_path.name}")
            except Exception as exc:  # noqa: BLE001
                msg = f"scene {idx:03d}: {exc}"
                if fallback:
                    print(f"  [video_gen] WARNING {msg} (falling back to Ken Burns)")
                else:
                    errors.append(msg)

    if errors:
        raise RuntimeError(
            "One or more video clips failed to generate:\n  - " + "\n  - ".join(errors)
        )
    return clips
