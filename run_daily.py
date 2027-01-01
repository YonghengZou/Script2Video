#!/usr/bin/env python3
"""Daily idempotent runner for the Script2Video Douyin pipeline.

Usage:
    python run_daily.py                     # process all pending folders in input/
    python run_daily.py --date 2026-12-27   # process a single date folder
    python run_daily.py --date 2026-12-27 --dry-run  # 0 API calls, fast ~12s preview
    python run_daily.py --date 2026-12-27 --from subtitles  # captions + video only
    python run_daily.py --date 2026-12-27 --only render     # re-encode existing assets
    python run_daily.py --force             # ignore caches for the stages that run
"""

from __future__ import annotations

import argparse
import json
import os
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
from pipeline.fingerprint import sha256_file, sha256_json
from pipeline.images import (
    images_are_fresh,
    require_scene_images,
    run_image_generation,
    seed_legacy_image_manifest,
)
from pipeline.plan import run_planning
from pipeline.quality import validate_render
from pipeline.render import render_video
from pipeline.subtitles import build_ass_subtitles
from pipeline.videos import (
    clips_are_fresh,
    load_cached_clips,
    run_video_generation,
    seed_legacy_clip_manifest,
)

STAGES = ("align", "plan", "images", "clips", "subtitles", "render")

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


def stages_to_run(
    from_stage: str | None = None,
    only_stage: str | None = None,
) -> Tuple[str, ...]:
    """Stages to execute, from an optional start stage or a single stage."""
    if from_stage and only_stage:
        raise ValueError("Pass only one of --from and --only.")
    if only_stage:
        if only_stage not in STAGES:
            raise ValueError(f"Unknown stage: {only_stage}. Choose from {', '.join(STAGES)}.")
        return (only_stage,)
    if from_stage:
        if from_stage not in STAGES:
            raise ValueError(f"Unknown stage: {from_stage}. Choose from {', '.join(STAGES)}.")
        return STAGES[STAGES.index(from_stage) :]
    return STAGES


def _load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}. Run the earlier stage first.")
    return json.loads(path.read_text(encoding="utf-8"))


def preflight(targets: List[Path], cfg: dict, args: argparse.Namespace) -> List[str]:
    """Collect setup and input problems before any episode starts processing."""
    problems: List[str] = []
    for section in ("paths", "alignment", "llm", "image_gen", "video", "subtitles"):
        if not isinstance(cfg.get(section), dict):
            problems.append(f"config.yaml: missing or invalid '{section}' section")
    if problems:
        return problems
    for key in ("input_dir", "output_dir", "logs_dir"):
        if not isinstance(cfg["paths"].get(key), str) or not cfg["paths"][key].strip():
            problems.append(f"config.yaml: paths.{key} must be a non-empty path")
    if str(cfg["llm"].get("provider", "gemini")).lower() != "gemini":
        problems.append(f"config.yaml: unsupported llm.provider '{cfg['llm'].get('provider')}'")
    if str(cfg["image_gen"].get("provider", "cloudflare")).lower() not in {"cloudflare", "siliconflow"}:
        problems.append(f"config.yaml: unsupported image_gen.provider '{cfg['image_gen'].get('provider')}'")
    if problems:
        return problems

    stages = stages_to_run(args.from_stage, args.only_stage)
    if "align" in stages:
        for tool in ("ffprobe",):
            if shutil.which(tool) is None:
                problems.append(f"Required executable '{tool}' was not found on PATH (install FFmpeg).")
    if "render" in stages and shutil.which("ffmpeg") is None:
        problems.append("Required executable 'ffmpeg' was not found on PATH (install FFmpeg).")

    for job_dir in targets:
        audio_path, script_path = _find_inputs(job_dir)
        if audio_path is None:
            problems.append(f"{job_dir}: no audio file found (expected one of {', '.join(AUDIO_EXTS)}).")
        if script_path is None:
            problems.append(f"{job_dir}: no script file found (expected script.txt or script.md).")
        elif not script_path.read_text(encoding="utf-8", errors="replace").strip():
            problems.append(f"{script_path}: script is empty.")
        if args.dry_run or args.only_stage == "render":
            continue

        out_dir = resolve_project_path(cfg["paths"]["output_dir"]) / job_dir.name
        state = _read_stage_state(out_dir)
        plan_path = out_dir / "plan.json"
        if args.only_stage in {"images", "clips", "subtitles"} and not plan_path.exists():
            problems.append(f"{job_dir}: missing {plan_path}; run the plan stage first.")
        if args.only_stage == "clips" and not (out_dir / "scenes").is_dir():
            problems.append(f"{job_dir}: missing scene images; run the images stage first.")
        plan = None
        if plan_path.exists():
            try:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                problems.append(f"{plan_path}: invalid cached plan JSON ({exc}).")

        planning_needed = "plan" in stages
        if planning_needed and audio_path and script_path:
            aligned_path = out_dir / "aligned.json"
            aligned = None
            if aligned_path.exists():
                try:
                    aligned = json.loads(aligned_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    problems.append(f"{aligned_path}: invalid cached alignment JSON ({exc}).")
            align_fp = _align_fingerprint(audio_path, script_path, cfg)
            alignment_current = aligned is not None and not args.force and state.get("align") == align_fp
            plan_current = False
            if alignment_current and plan is not None:
                plan_current = state.get("plan") == _plan_fingerprint(aligned, cfg)
            if args.force or not plan_current:
                provider = str(cfg["llm"].get("provider", "gemini")).lower()
                if provider == "gemini" and not os.environ.get("GEMINI_API_KEY", "").strip():
                    problems.append(f"{job_dir}: GEMINI_API_KEY is required to create/update the plan (set it in .env).")

        image_needed = "images" in stages
        if image_needed and plan is not None and (args.force or not images_are_fresh(plan, out_dir / "scenes", cfg, plan_path=plan_path)):
            provider = str(cfg["image_gen"].get("provider", "cloudflare")).lower()
            required = {"cloudflare": ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"), "siliconflow": ("SILICONFLOW_API_KEY",)}.get(provider)
            if required is None:
                problems.append(f"{job_dir}: unsupported image_gen.provider '{provider}'.")
            else:
                for name in required:
                    if not os.environ.get(name, "").strip():
                        problems.append(f"{job_dir}: {name} is required for image generation (set it in .env).")

        if "clips" in stages and not args.force and plan is not None:
            clips_dir = out_dir / "clips"
            if not clips_are_fresh(plan, out_dir / "scenes", clips_dir, cfg):
                vcfg = cfg.get("video_gen", {})
                enabled = vcfg.get("enabled", "auto")
                if enabled is True or (str(enabled).lower() == "auto" and os.environ.get("ZHIPU_API_KEY", "").strip()):
                    if str(vcfg.get("provider", "zhipu")).lower() == "zhipu" and not os.environ.get("ZHIPU_API_KEY", "").strip():
                        problems.append(f"{job_dir}: ZHIPU_API_KEY is required for video generation (set it in .env).")

    return problems


def _align_fingerprint(audio_path: Path, script_path: Path, cfg: dict) -> str:
    return sha256_json({
        "audio": sha256_file(audio_path),
        "script": sha256_file(script_path),
        "alignment": cfg.get("alignment", {}),
        "cue_settings": {
            key: cfg.get("subtitles", {}).get(key)
            for key in ("max_en_words", "max_cue_seconds")
        },
    })


def _plan_fingerprint(aligned: dict, cfg: dict) -> str:
    return sha256_json({"aligned": aligned, "llm": cfg.get("llm", {}), "storyboard": cfg.get("storyboard", {})})


def _subtitle_fingerprint(plan: dict, cfg: dict) -> str:
    return sha256_json({
        "cues": plan.get("cues", []),
        "duration": plan.get("audio_duration_sec"),
        "hook": plan.get("hook_title_cn", ""),
        "dimensions": {key: cfg.get("video", {}).get(key) for key in ("width", "height")},
        "subtitles": cfg.get("subtitles", {}),
    })


def _render_fingerprint(plan: dict, scene_paths: List[Path], ass_path: Path,
                        audio_path: Path, scene_clips: dict[int, Path],
                        out_dir: Path, cfg: dict) -> str:
    bgm_cfg = cfg.get("bgm", {})
    bgm_dir = resolve_project_path(bgm_cfg.get("dir", "assets/bgm"))
    bgm_files = []
    if bgm_dir.is_dir():
        bgm_files = [
            (str(path.relative_to(bgm_dir)), sha256_file(path))
            for path in sorted(bgm_dir.rglob("*")) if path.is_file()
        ]
    return sha256_json({
        "plan": plan,
        "images": [(path.name, sha256_file(path)) for path in scene_paths],
        "clips": sorted((scene_id, sha256_file(path)) for scene_id, path in scene_clips.items()),
        "subtitles": sha256_file(ass_path),
        "audio": sha256_file(audio_path),
        "video": cfg.get("video", {}),
        "bgm": bgm_cfg,
        "bgm_files": bgm_files,
        "output_name": out_dir.name,
    })


def _read_stage_state(out_dir: Path) -> dict:
    path = out_dir / "stage_fingerprints.json"
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_stage_state(out_dir: Path, **values: str) -> None:
    state = _read_stage_state(out_dir)
    state.update(values)
    (out_dir / "stage_fingerprints.json").write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def episode_is_finished(out_dir: Path, cfg: dict, audio_path: Path, script_path: Path) -> bool:
    """True when a full render is still current with its source and stage inputs."""
    done_marker = out_dir / ".done"
    plan_path = out_dir / "plan.json"
    aligned_path = out_dir / "aligned.json"
    ass_path = out_dir / "bilingual.ass"
    video_path = out_dir / "video.mp4"
    if (
        not done_marker.exists()
        or not plan_path.exists()
        or not aligned_path.exists()
        or not ass_path.exists()
        or not video_path.exists()
    ):
        return False
    if max(
        plan_path.stat().st_mtime,
        audio_path.stat().st_mtime,
        script_path.stat().st_mtime,
    ) > done_marker.stat().st_mtime:
        return False
    aligned = json.loads(aligned_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    state = _read_stage_state(out_dir)
    expected_align = _align_fingerprint(audio_path, script_path, cfg)
    expected_plan = _plan_fingerprint(aligned, cfg)
    expected_subtitles = _subtitle_fingerprint(plan, cfg)
    if state and (
        state.get("align") != expected_align
        or state.get("plan") != expected_plan
        or state.get("subtitles") != expected_subtitles
    ):
        return False
    scenes_dir = out_dir / "scenes"
    if not images_are_fresh(plan, scenes_dir, cfg, plan_path=plan_path):
        return False
    if not clips_are_fresh(plan, scenes_dir, out_dir / "clips", cfg):
        return False
    scene_paths = require_scene_images(plan, scenes_dir)
    scene_clips = load_cached_clips(plan, out_dir / "clips", cfg)
    expected_render = _render_fingerprint(plan, scene_paths, ass_path, audio_path, scene_clips, out_dir, cfg)
    if state and state.get("render") != expected_render:
        return False
    if not state:
        # Seed a baseline for completed folders from before stage fingerprints.
        _write_stage_state(
            out_dir, align=expected_align, plan=expected_plan,
            subtitles=expected_subtitles, render=expected_render,
        )
    return True


def process_folder(
    job_dir: Path,
    out_dir: Path,
    cfg: dict,
    force: bool = False,
    dry_run: bool = False,
    from_stage: str | None = None,
    only_stage: str | None = None,
) -> None:
    stages = stages_to_run(from_stage, only_stage)
    explicit = from_stage is not None or only_stage is not None
    done_marker = out_dir / ".done"
    plan_path = out_dir / "plan.json"

    if dry_run and explicit:
        raise ValueError("--dry-run cannot be combined with --from or --only.")

    audio_path, script_path = _find_inputs(job_dir)
    if not audio_path or not script_path:
        raise FileNotFoundError(
            f"Folder {job_dir} must contain an audio file {AUDIO_EXTS} and script.txt"
        )

    if not force and not dry_run and not explicit:
        if plan_path.exists():
            seed_legacy_image_manifest(plan_path, out_dir / "scenes", cfg)
            seed_legacy_clip_manifest(plan_path, out_dir / "scenes", out_dir / "clips", cfg)
        if episode_is_finished(out_dir, cfg, audio_path, script_path):
            print(f"[skip] {job_dir.name} already finished ({done_marker})")
            return

    out_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        print(f"\n=== Processing {job_dir.name} [DRY RUN] ===")
        print(f"  audio : {audio_path.name}")
        print(f"  script: {script_path.name}")
        aligned = run_alignment(audio_path, script_path, out_dir / "aligned.json", cfg, force=force)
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

    if done_marker.exists():
        done_marker.unlink()

    stage_label = f" [{', '.join(stages)}]" if explicit else ""
    print(f"\n=== Processing {job_dir.name}{stage_label} ===")
    print(f"  audio : {audio_path.name}")
    print(f"  script: {script_path.name}")

    aligned_path = out_dir / "aligned.json"
    stage_state = _read_stage_state(out_dir)
    scenes_dir = out_dir / "scenes"
    clips_dir = out_dir / "clips"
    ass_path = out_dir / "bilingual.ass"
    needs_plan = any(stage in stages for stage in ("images", "clips", "subtitles", "render"))
    needs_images = any(stage in stages for stage in ("clips", "render"))

    if "align" in stages:
        align_fp = _align_fingerprint(audio_path, script_path, cfg)
        aligned = run_alignment(
            audio_path, script_path, aligned_path, cfg,
            force=force or stage_state.get("align") != align_fp,
        )
        _write_stage_state(out_dir, align=align_fp)
    elif "plan" in stages:
        aligned = _load_json(aligned_path, "alignment")
    else:
        aligned = None

    if "plan" in stages:
        plan_fp = _plan_fingerprint(aligned, cfg)
        plan = run_planning(
            aligned, plan_path, out_dir / "publish.md", cfg,
            force=force or stage_state.get("plan") != plan_fp,
        )
        _write_stage_state(out_dir, plan=plan_fp)
    elif needs_plan:
        plan = _load_json(plan_path, "plan")
    else:
        plan = None

    if "images" in stages:
        scene_paths = run_image_generation(plan, scenes_dir, cfg, force=force, plan_path=plan_path)
    elif needs_images:
        scene_paths = require_scene_images(plan, scenes_dir)
    else:
        scene_paths = None

    if "clips" in stages:
        scene_clips = run_video_generation(plan, scene_paths, clips_dir, cfg, force=force)
    elif "render" in stages:
        scene_clips = load_cached_clips(plan, clips_dir, cfg)
    else:
        scene_clips = None

    if "subtitles" in stages:
        ass_path = build_ass_subtitles(plan, ass_path, cfg)
        _write_stage_state(out_dir, subtitles=_subtitle_fingerprint(plan, cfg))
    elif "render" in stages and not ass_path.exists():
        raise FileNotFoundError(f"Missing subtitles: {ass_path}. Run --from subtitles first.")

    if "render" in stages:
        video_path, cover_path = render_video(
            plan, scene_paths, ass_path, audio_path, out_dir, cfg, scene_clips=scene_clips
        )
        validate_render(video_path, cover_path, float(plan["audio_duration_sec"]), cfg)
        _write_stage_state(
            out_dir,
            render=_render_fingerprint(
                plan, scene_paths, ass_path, audio_path, scene_clips, out_dir, cfg
            ),
        )
        done_marker.write_text(datetime.now().isoformat(), encoding="utf-8")
        print(f"=== Done: {video_path} | {cover_path} ===\n")
        _notify("Script2Video Complete", f"Ready for Douyin: {job_dir.name}")
        return

    print(f"=== Finished stage(s): {', '.join(stages)} ===\n")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily Script2Video Douyin pipeline")
    parser.add_argument("--date", help="Process only input/<date>", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Zero API calls; render short ~12s preview to output/<date>/preview/")
    parser.add_argument(
        "--from",
        dest="from_stage",
        choices=STAGES,
        default=None,
        help="Run this stage and everything after it. Earlier artifacts are loaded from disk.",
    )
    parser.add_argument(
        "--only",
        dest="only_stage",
        choices=STAGES,
        default=None,
        help="Run a single stage and leave the others on disk.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore caches for the stages that run. Scene images and clips still refresh from a changed prompt without this flag.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.yaml")
    args = parser.parse_args(argv)
    if args.from_stage and args.only_stage:
        parser.error("pass only one of --from and --only")
    if args.dry_run and (args.from_stage or args.only_stage):
        parser.error("--dry-run cannot be combined with --from or --only")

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

    problems = preflight(targets, cfg, args)
    if problems:
        print("Preflight found problems; no episodes were started:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    failures = 0
    for job_dir in targets:
        out_dir = output_root / job_dir.name
        try:
            process_folder(
                job_dir,
                out_dir,
                cfg,
                force=args.force,
                dry_run=args.dry_run,
                from_stage=args.from_stage,
                only_stage=args.only_stage,
            )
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
