#!/usr/bin/env python3
"""Daily idempotent runner for the Script2Video Douyin pipeline.

Usage:
    python run_daily.py                     # process all pending folders in input/
    python run_daily.py --date 2026-12-27   # process a single date folder
    python run_daily.py --date 2026-12-27 --dry-run  # 0 API calls, fast ~12s preview
    python run_daily.py --force             # re-run cached stages even if .done exists
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw

from pipeline.align import run_alignment
from pipeline.config import load_config, resolve_project_path
from pipeline.images import run_image_generation
from pipeline.plan import run_planning
from pipeline.render import render_video
from pipeline.subtitles import build_ass_subtitles
from pipeline.videos import run_video_generation

AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg")
DRY_RUN_SECONDS = 12.0


def _notify(title: str, message: str) -> None:
    """Best-effort desktop notification across macOS and Linux (no-op elsewhere)."""
    try:
        if sys.platform == "darwin" and shutil.which("osascript"):
            safe_t = title.replace('"', "'")
            safe_m = message.replace('"', "'")
            subprocess.run(
                ["osascript", "-e", f'display notification "{safe_m}" with title "{safe_t}"'],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif sys.platform.startswith("linux") and shutil.which("notify-send"):
            subprocess.run(
                ["notify-send", title, message],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception:  # noqa: BLE001
        pass


def _find_inputs(folder: Path) -> Tuple[Optional[Path], Optional[Path]]:
    audio_path: Optional[Path] = None
    for ext in AUDIO_EXTS:
        matches = sorted(folder.glob(f"*{ext}"))
        if matches:
            audio_path = matches[0]
            break

    script_path: Optional[Path] = None
    for name in ("script.txt", "script.md"):
        candidate = folder / name
        if candidate.exists():
            script_path = candidate
            break
    if script_path is None:
        txts = sorted(folder.glob("*.txt"))
        if txts:
            script_path = txts[0]

    return audio_path, script_path


def _make_placeholder_image(out_path: Path, index: int) -> Path:
    size = 1024
    palettes = [
        ((18, 30, 48), (42, 74, 102), (242, 166, 90)),
        ((34, 24, 48), (88, 52, 84), (112, 212, 232)),
    ]
    c1, c2, accent = palettes[(index - 1) % len(palettes)]
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        t = y / (size - 1)
        color = tuple(int(c1[i] * (1 - t) + c2[i] * t) for i in range(3))
        for x in range(size):
            px[x, y] = color
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse([190, 190, 834, 834], fill=(*accent, 95))
    draw.ellipse([300, 300, 724, 724], outline=(255, 255, 255, 185), width=4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def _build_dry_run_plan(
    aligned: dict,
    cached_plan_path: Path,
    preview_scenes_dir: Path,
    cached_scenes_dir: Path,
    max_sec: float = DRY_RUN_SECONDS,
) -> Tuple[dict, List[Path]]:
    """Build a short local preview plan and scene list using ZERO API calls."""
    if cached_plan_path.exists():
        full_plan = json.loads(cached_plan_path.read_text(encoding="utf-8"))
        source_label = "cached plan.json"
    else:
        cues = [
            {
                "id": c["id"],
                "start": c["start"],
                "end": c["end"],
                "en": c["text"],
                "cn": "（干跑预览字幕）",
            }
            for c in aligned["cues"]
        ]
        full_plan = {
            "audio_duration_sec": aligned["audio_duration_sec"],
            "topic_palette": "deep slate blue, warm amber highlights",
            "cover_headline_cn": "干跑预览",
            "hook_title_cn": "预览模式 · 零 API 消耗",
            "cues": cues,
            "scenes": [
                {
                    "scene_id": 1,
                    "start": 0.0,
                    "end": round(max_sec / 2.0, 3),
                    "duration": round(max_sec / 2.0, 3),
                    "motion": "zoom_in",
                    "visual_prompt": "placeholder",
                },
                {
                    "scene_id": 2,
                    "start": round(max_sec / 2.0, 3),
                    "end": max_sec,
                    "duration": round(max_sec / 2.0, 3),
                    "motion": "pan_right",
                    "visual_prompt": "placeholder",
                },
            ],
        }
        source_label = "local stub plan"

    preview_dur = min(max_sec, float(full_plan["audio_duration_sec"]))
    print(f"  [dry-run] 0 API calls — using {source_label} (first {preview_dur:.1f}s)")

    preview_cues = [
        {**c, "end": min(float(c["end"]), preview_dur)}
        for c in full_plan["cues"]
        if float(c["start"]) < preview_dur
    ]

    preview_scenes = []
    scene_paths: List[Path] = []
    for sc in full_plan["scenes"]:
        s_start = float(sc["start"])
        if s_start >= preview_dur:
            break
        s_end = min(float(sc["end"]), preview_dur)
        if s_end - s_start < 0.8:
            break
        idx = int(sc["scene_id"])
        preview_scenes.append({**sc, "start": round(s_start, 3), "end": round(s_end, 3), "duration": round(s_end - s_start, 3)})
        cached_img = cached_scenes_dir / f"scene_{idx:03d}.png"
        if cached_img.exists() and cached_img.stat().st_size > 1000:
            scene_paths.append(cached_img)
        else:
            scene_paths.append(_make_placeholder_image(preview_scenes_dir / f"scene_{idx:03d}.png", idx))

    if not preview_scenes:
        preview_scenes = [
            {
                "scene_id": 1,
                "start": 0.0,
                "end": preview_dur,
                "duration": preview_dur,
                "motion": "zoom_in",
                "visual_prompt": "placeholder",
            }
        ]
        scene_paths = [_make_placeholder_image(preview_scenes_dir / "scene_001.png", 1)]
    else:
        preview_scenes[-1]["end"] = round(preview_dur, 3)
        preview_scenes[-1]["duration"] = round(preview_dur - float(preview_scenes[-1]["start"]), 3)

    preview_plan = {
        **full_plan,
        "audio_duration_sec": round(preview_dur, 3),
        "cues": preview_cues,
        "scenes": preview_scenes,
    }
    return preview_plan, scene_paths


def process_folder(
    job_dir: Path,
    out_dir: Path,
    cfg: dict,
    force: bool = False,
    dry_run: bool = False,
) -> None:
    done_marker = out_dir / ".done"
    if done_marker.exists() and not force and not dry_run:
        print(f"[skip] {job_dir.name} already finished ({done_marker})")
        return

    audio_path, script_path = _find_inputs(job_dir)
    if not audio_path or not script_path:
        raise FileNotFoundError(
            f"Folder {job_dir} must contain an audio file {AUDIO_EXTS} and script.txt"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = " [DRY RUN]" if dry_run else ""
    print(f"\n=== Processing {job_dir.name}{mode_tag} ===")
    print(f"  audio : {audio_path.name}")
    print(f"  script: {script_path.name}")

    aligned = run_alignment(audio_path, script_path, out_dir / "aligned.json", cfg, force=force)

    if dry_run:
        preview_dir = out_dir / "preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview_plan, scene_paths = _build_dry_run_plan(
            aligned,
            out_dir / "plan.json",
            preview_dir / "scenes",
            out_dir / "scenes",
        )
        ass_path = build_ass_subtitles(preview_plan, preview_dir / "bilingual.ass", cfg)
        video_path, cover_path = render_video(
            preview_plan, scene_paths, ass_path, audio_path, preview_dir, cfg
        )
        print(f"=== Dry-run preview ready: {video_path} | {cover_path} ===\n")
        return

    plan = run_planning(
        aligned,
        out_dir / "plan.json",
        out_dir / "publish.md",
        cfg,
        force=force,
    )
    scene_paths = run_image_generation(plan, out_dir / "scenes", cfg, force=force)
    scene_clips = run_video_generation(plan, scene_paths, out_dir / "clips", cfg, force=force)
    ass_path = build_ass_subtitles(plan, out_dir / "bilingual.ass", cfg)
    video_path, cover_path = render_video(
        plan, scene_paths, ass_path, audio_path, out_dir, cfg, scene_clips=scene_clips
    )

    done_marker.write_text(datetime.now().isoformat(), encoding="utf-8")
    print(f"=== Done: {video_path} | {cover_path} ===\n")
    _notify("Script2Video Complete", f"Ready for Douyin: {job_dir.name}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily Script2Video Douyin pipeline")
    parser.add_argument("--date", help="Process only input/<date>", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Zero API calls; render short ~12s preview to output/<date>/preview/")
    parser.add_argument("--force", action="store_true", help="Ignore caches and .done marker")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    input_root = resolve_project_path(cfg["paths"]["input_dir"])
    output_root = resolve_project_path(cfg["paths"]["output_dir"])
    logs_root = resolve_project_path(cfg["paths"]["logs_dir"])
    logs_root.mkdir(parents=True, exist_ok=True)

    if args.date:
        targets = [input_root / args.date]
        if not targets[0].is_dir():
            print(f"Error: input folder not found: {targets[0]}", file=sys.stderr)
            return 1
    else:
        targets = sorted(p for p in input_root.iterdir() if p.is_dir() and not p.name.startswith("."))

    if not targets:
        print(f"No job folders found under {input_root}")
        return 0

    failures = 0
    for job_dir in targets:
        out_dir = output_root / job_dir.name
        try:
            process_folder(job_dir, out_dir, cfg, force=args.force, dry_run=args.dry_run)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            err_msg = f"Failed {job_dir.name}: {exc}"
            print(err_msg, file=sys.stderr)
            log_file = logs_root / f"{job_dir.name}.error.log"
            log_file.write_text(traceback.format_exc(), encoding="utf-8")
            _notify("Script2Video Failed", f"{job_dir.name}: {str(exc)[:80]}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
