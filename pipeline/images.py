"""Stage 3: Idempotent AI scene image generation."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pipeline.fingerprint import load_manifest, save_manifest, sha256_json
from pipeline.providers.image_gen import generate_image

MIN_IMAGE_BYTES = 1000


def _compose_prompt(scene: Dict[str, Any], plan: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    sb = cfg.get("storyboard", {})
    style_preset = sb.get("style_preset", "").strip()
    mood_preset = sb.get("mood_preset", "").strip()
    palette = plan.get("topic_palette", "").strip()
    visual_anchor = str(plan.get("visual_anchor", "")).strip()
    subject = scene["visual_prompt"].strip()
    parts = [style_preset]
    if visual_anchor:
        parts.append(
            "Recurring visual anchor; preserve these exact identifying traits in this scene: "
            f"{visual_anchor}"
        )
    parts.append(f"Scene subject and composition: {subject}")
    if mood_preset:
        parts.append(f"Overall mood: {mood_preset}")
    if palette:
        parts.append(f"Cohesive color palette: {palette}")
    parts.append(
        "Final visual constraint: use generic unbranded objects and settings only. Show no writing, "
        "logos, signs, or map labels; represent maps and diagrams with abstract unlabeled shapes."
    )
    return ". ".join(p.rstrip(".") for p in parts if p) + "."


def scene_image_path(scenes_dir: Path, scene_id: int) -> Path:
    return scenes_dir / f"scene_{int(scene_id):03d}.png"


def image_fingerprint(scene: Dict[str, Any], plan: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    """Hash the composed prompt and the image settings that change pixels."""
    img_cfg = cfg.get("image_gen", {})
    negative = str(cfg.get("storyboard", {}).get("negative_guidance", "")).strip()
    payload = {
        "prompt": _compose_prompt(scene, plan, cfg),
        "negative_prompt": negative,
        "provider": str(img_cfg.get("provider", "cloudflare")),
        "model": str(img_cfg.get("model", "")),
        "width": int(img_cfg.get("width", 1024)),
        "height": int(img_cfg.get("height", 1024)),
        "steps": int(img_cfg.get("steps", img_cfg.get("num_steps", 4))),
    }
    return sha256_json(payload)


def _usable_image(path: Path) -> bool:
    return path.exists() and path.stat().st_size > MIN_IMAGE_BYTES


def expected_scene_paths(plan: Dict[str, Any], scenes_dir: Path) -> List[Path]:
    return [scene_image_path(scenes_dir, int(sc["scene_id"])) for sc in plan["scenes"]]


def require_scene_images(plan: Dict[str, Any], scenes_dir: Path) -> List[Path]:
    """Return scene PNGs, raising if a later stage was started without them."""
    paths = expected_scene_paths(plan, scenes_dir)
    missing = [path.name for path in paths if not _usable_image(path)]
    if missing:
        raise FileNotFoundError(
            "Missing scene images: "
            + ", ".join(missing)
            + ". Run --from images before this stage."
        )
    return paths


def images_are_fresh(
    plan: Dict[str, Any],
    scenes_dir: Path,
    cfg: Dict[str, Any],
    plan_path: Path | None = None,
) -> bool:
    """True when every scene PNG exists and matches the current prompt fingerprint.

    A folder created before fingerprints existed is treated as fresh when the
    files are present, so finished episodes are not regenerated on upgrade.
    """
    paths = expected_scene_paths(plan, scenes_dir)
    if not paths or any(not _usable_image(path) for path in paths):
        return False
    manifest = load_manifest(scenes_dir)
    if not manifest:
        # Legacy folders have no prompt hashes. Their images can only be
        # considered current when they were produced after the current plan.
        if plan_path is not None and plan_path.exists():
            plan_mtime = plan_path.stat().st_mtime
            if any(path.stat().st_mtime < plan_mtime for path in paths):
                return False
        return True
    for scene, path in zip(plan["scenes"], paths):
        entry = manifest.get(str(int(scene["scene_id"]))) or {}
        if entry.get("fingerprint") != image_fingerprint(scene, plan, cfg):
            return False
        if entry.get("file") != path.name:
            return False
    return True


def seed_legacy_image_manifest(plan_path: Path, scenes_dir: Path, cfg: Dict[str, Any]) -> bool:
    """Record fingerprints for images already produced from the current plan.

    Seeding only happens when a manifest is absent and every PNG is at least as
    new as plan.json. A plan edited after the pictures were made is left alone
    so the next run regenerates the scenes whose prompts changed.
    """
    if load_manifest(scenes_dir) or not plan_path.exists():
        return False
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    scenes = plan.get("scenes") or []
    if not scenes:
        return False
    plan_mtime = plan_path.stat().st_mtime
    manifest: Dict[str, Any] = {}
    for scene in scenes:
        path = scene_image_path(scenes_dir, int(scene["scene_id"]))
        if not _usable_image(path) or path.stat().st_mtime < plan_mtime:
            return False
        manifest[str(int(scene["scene_id"]))] = {
            "fingerprint": image_fingerprint(scene, plan, cfg),
            "file": path.name,
        }
    save_manifest(scenes_dir, manifest)
    print(f"  [images] recorded prompt fingerprints for {len(manifest)} existing scene(s)")
    return True


def run_image_generation(
    plan: Dict[str, Any],
    scenes_dir: Path,
    cfg: Dict[str, Any],
    force: bool = False,
    plan_path: Path | None = None,
) -> List[Path]:
    """Generate one PNG per scene, regenerating a scene when its prompt fingerprint changes."""
    scenes_dir.mkdir(parents=True, exist_ok=True)
    img_cfg = cfg.get("image_gen", {})
    concurrency = max(1, int(img_cfg.get("concurrency", 2)))
    negative_prompt = str(cfg.get("storyboard", {}).get("negative_guidance", "")).strip() or None
    plan_mtime = plan_path.stat().st_mtime if plan_path is not None and plan_path.exists() else None
    manifest_existed = bool(load_manifest(scenes_dir))
    manifest = load_manifest(scenes_dir)
    current_ids = {str(int(sc["scene_id"])) for sc in plan["scenes"]}

    tasks: List[Tuple[int, str, Path, str]] = []
    paths: List[Path] = []
    for sc in plan["scenes"]:
        idx = int(sc["scene_id"])
        out_path = scene_image_path(scenes_dir, idx)
        paths.append(out_path)
        fingerprint = image_fingerprint(sc, plan, cfg)
        entry = manifest.get(str(idx)) or {}
        hash_hit = entry.get("fingerprint") == fingerprint and _usable_image(out_path)
        legacy_hit = (
            not manifest_existed
            and _usable_image(out_path)
            and (plan_mtime is None or out_path.stat().st_mtime >= plan_mtime)
        )
        if not force and (hash_hit or legacy_hit):
            manifest[str(idx)] = {"fingerprint": fingerprint, "file": out_path.name}
            continue
        tasks.append((idx, _compose_prompt(sc, plan, cfg), out_path, fingerprint))

    def _store_manifest() -> None:
        save_manifest(scenes_dir, {key: manifest[key] for key in manifest if key in current_ids})

    if not tasks:
        _store_manifest()
        print(f"  [images] all {len(paths)} scene images already match their prompts")
        return paths

    print(
        f"  [images] generating {len(tasks)}/{len(paths)} images via "
        f"{img_cfg.get('provider')}/{img_cfg.get('model')} (concurrency={concurrency})..."
    )

    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {
            pool.submit(generate_image, prompt, out_path, img_cfg, negative_prompt): (idx, out_path, fingerprint)
            for idx, prompt, out_path, fingerprint in tasks
        }
        for fut in as_completed(future_map):
            idx, out_path, fingerprint = future_map[fut]
            try:
                fut.result()
                manifest[str(idx)] = {"fingerprint": fingerprint, "file": out_path.name}
                print(f"  [images] scene {idx:03d} -> {out_path.name}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"scene {idx:03d}: {exc}")

    _store_manifest()
    if errors:
        raise RuntimeError(
            "One or more scene images failed to generate:\n  - " + "\n  - ".join(errors)
        )
    return paths
