"""Stage 3.5: Optional idempotent AI image-to-video (I2V) clip generation."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pipeline.fingerprint import load_manifest, save_manifest, sha256_file, sha256_json
from pipeline.images import scene_image_path
from pipeline.providers.video_gen import generate_video_clip

MIN_CLIP_BYTES = 10_000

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


def clip_path_for(clips_dir: Path, scene_id: int) -> Path:
    return clips_dir / f"scene_{int(scene_id):03d}.mp4"


def _usable_clip(path: Path) -> bool:
    return path.exists() and path.stat().st_size > MIN_CLIP_BYTES


def clip_fingerprint(
    scene: Dict[str, Any],
    image_path: Path,
    visual_anchor: str,
    vgen_cfg: Dict[str, Any],
) -> str:
    """Hash the motion prompt, the provider settings, and the source image bytes."""
    payload = {
        "prompt": _compose_motion_prompt(scene, visual_anchor),
        "provider": str(vgen_cfg.get("provider", "zhipu")),
        "model": str(vgen_cfg.get("model", "")),
        "image_sha256": sha256_file(image_path),
    }
    return sha256_json(payload)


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


def load_cached_clips(
    plan: Dict[str, Any],
    clips_dir: Path,
    cfg: Dict[str, Any],
) -> Dict[int, Path]:
    """Return clip files already on disk for the scenes this config would animate."""
    vgen_cfg = cfg.get("video_gen", {})
    if not _is_enabled(vgen_cfg):
        return {}
    target_ids = _select_scene_ids(plan["scenes"], vgen_cfg)
    clips: Dict[int, Path] = {}
    for scene_id in target_ids:
        path = clip_path_for(clips_dir, scene_id)
        if _usable_clip(path):
            clips[scene_id] = path
    return clips


def clips_are_fresh(
    plan: Dict[str, Any],
    scenes_dir: Path,
    clips_dir: Path,
    cfg: Dict[str, Any],
) -> bool:
    """True when animated clips are disabled, legacy, or match the current image and prompt.

    Missing clips with no manifest stay fresh so turning on video generation does
    not spend API calls across an already finished backlog. Pass --from clips to opt in.
    """
    vgen_cfg = cfg.get("video_gen", {})
    if not _is_enabled(vgen_cfg):
        return True
    scenes = plan["scenes"]
    target_ids = _select_scene_ids(scenes, vgen_cfg)
    manifest = load_manifest(clips_dir)
    if not manifest:
        return True
    visual_anchor = str(plan.get("visual_anchor", "")).strip()
    by_id = {int(sc["scene_id"]): sc for sc in scenes}
    for scene_id in target_ids:
        path = clip_path_for(clips_dir, scene_id)
        image_path = scene_image_path(scenes_dir, scene_id)
        entry = manifest.get(str(scene_id)) or {}
        if not _usable_clip(path) or not image_path.exists():
            return False
        expected = clip_fingerprint(by_id[scene_id], image_path, visual_anchor, vgen_cfg)
        if entry.get("fingerprint") != expected:
            return False
    return True


def seed_legacy_clip_manifest(
    plan_path: Path,
    scenes_dir: Path,
    clips_dir: Path,
    cfg: Dict[str, Any],
) -> bool:
    """Record fingerprints for clips already rendered from the current scene images."""
    vgen_cfg = cfg.get("video_gen", {})
    if not _is_enabled(vgen_cfg) or load_manifest(clips_dir) or not plan_path.exists():
        return False
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    scenes = plan.get("scenes") or []
    target_ids = _select_scene_ids(scenes, vgen_cfg)
    if not target_ids:
        return False
    visual_anchor = str(plan.get("visual_anchor", "")).strip()
    by_id = {int(sc["scene_id"]): sc for sc in scenes}
    manifest: Dict[str, Any] = {}
    for scene_id in sorted(target_ids):
        path = clip_path_for(clips_dir, scene_id)
        image_path = scene_image_path(scenes_dir, scene_id)
        if not _usable_clip(path) or not image_path.exists():
            return False
        if path.stat().st_mtime < image_path.stat().st_mtime:
            return False
        manifest[str(scene_id)] = {
            "fingerprint": clip_fingerprint(by_id[scene_id], image_path, visual_anchor, vgen_cfg),
            "file": path.name,
        }
    save_manifest(clips_dir, manifest)
    print(f"  [video_gen] recorded motion fingerprints for {len(manifest)} existing clip(s)")
    return True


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
    manifest_existed = bool(load_manifest(clips_dir))
    manifest = load_manifest(clips_dir)

    clips: Dict[int, Path] = {}
    tasks: List[Tuple[int, Path, str, Path, str]] = []

    for sc, img_path in zip(scenes, scene_paths):
        idx = int(sc["scene_id"])
        if idx not in target_ids:
            continue
        out_path = clip_path_for(clips_dir, idx)
        fingerprint = clip_fingerprint(sc, img_path, visual_anchor, vgen_cfg)
        entry = manifest.get(str(idx)) or {}
        hash_hit = entry.get("fingerprint") == fingerprint and _usable_clip(out_path)
        legacy_hit = (
            not manifest_existed
            and _usable_clip(out_path)
            and out_path.stat().st_mtime >= img_path.stat().st_mtime
        )
        if not force and (hash_hit or legacy_hit):
            manifest[str(idx)] = {"fingerprint": fingerprint, "file": out_path.name}
            clips[idx] = out_path
            continue
        tasks.append((idx, img_path, _compose_motion_prompt(sc, visual_anchor), out_path, fingerprint))

    def _store_manifest() -> None:
        current = {str(scene_id) for scene_id in target_ids}
        save_manifest(clips_dir, {key: manifest[key] for key in manifest if key in current})

    if not tasks:
        _store_manifest()
        print(f"  [video_gen] all {len(clips)} target clip(s) already match their prompts")
        return clips

    print(
        f"  [video_gen] animating {len(tasks)}/{len(target_ids)} scene(s) via "
        f"{vgen_cfg.get('provider')}/{vgen_cfg.get('model')} (concurrency={concurrency})..."
    )

    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {
            pool.submit(generate_video_clip, img_path, prompt, out_path, vgen_cfg): (idx, out_path, fingerprint)
            for idx, img_path, prompt, out_path, fingerprint in tasks
        }
        for fut in as_completed(future_map):
            idx, out_path, fingerprint = future_map[fut]
            try:
                fut.result()
                manifest[str(idx)] = {"fingerprint": fingerprint, "file": out_path.name}
                clips[idx] = out_path
                print(f"  [video_gen] scene {idx:03d} -> {out_path.name}")
            except Exception as exc:  # noqa: BLE001
                msg = f"scene {idx:03d}: {exc}"
                if fallback:
                    print(f"  [video_gen] WARNING {msg} (falling back to Ken Burns)")
                else:
                    errors.append(msg)

    _store_manifest()
    if errors:
        raise RuntimeError(
            "One or more video clips failed to generate:\n  - " + "\n  - ".join(errors)
        )
    return clips
