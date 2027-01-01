"""Stage 3: Idempotent AI scene image generation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pipeline.providers.image_gen import generate_image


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


def run_image_generation(
    plan: Dict[str, Any],
    scenes_dir: Path,
    cfg: Dict[str, Any],
    force: bool = False,
) -> List[Path]:
    """Generate one PNG per scene in plan, skipping cached images unless force=True."""
    scenes_dir.mkdir(parents=True, exist_ok=True)
    img_cfg = cfg.get("image_gen", {})
    concurrency = max(1, int(img_cfg.get("concurrency", 2)))
    negative_prompt = str(cfg.get("storyboard", {}).get("negative_guidance", "")).strip() or None

    tasks: List[Tuple[int, str, Path]] = []
    paths: List[Path] = []
    for sc in plan["scenes"]:
        idx = int(sc["scene_id"])
        out_path = scenes_dir / f"scene_{idx:03d}.png"
        paths.append(out_path)
        if out_path.exists() and out_path.stat().st_size > 1000 and not force:
            continue
        tasks.append((idx, _compose_prompt(sc, plan, cfg), out_path))

    if not tasks:
        print(f"  [images] all {len(paths)} scene images already cached")
        return paths

    print(
        f"  [images] generating {len(tasks)}/{len(paths)} images via "
        f"{img_cfg.get('provider')}/{img_cfg.get('model')} (concurrency={concurrency})..."
    )

    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {
            pool.submit(generate_image, prompt, out_path, img_cfg, negative_prompt): (idx, out_path)
            for idx, prompt, out_path in tasks
        }
        for fut in as_completed(future_map):
            idx, out_path = future_map[fut]
            try:
                fut.result()
                print(f"  [images] scene {idx:03d} -> {out_path.name}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"scene {idx:03d}: {exc}")

    if errors:
        raise RuntimeError(
            "One or more scene images failed to generate:\n  - " + "\n  - ".join(errors)
        )
    return paths
