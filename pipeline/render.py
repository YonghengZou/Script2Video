"""Stage 5: Fast ffmpeg video renderer (Option B magazine card + hardware encoding + O(n) xfade + ASS + loudnorm)."""

from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from pipeline.config import PROJECT_ROOT, resolve_project_path

VIDEO_TIMESCALE = "15360"
BGM_EXTS = (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac")


def _run_ffmpeg(cmd: List[str], cwd: Path | None = None) -> None:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.splitlines()[-25:])
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}):\n{tail}")


@lru_cache(maxsize=8)
def _probe_encoder(encoder: str) -> bool:
    """Return True only if the given FFmpeg H.264 encoder can open a real session."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:r=30:d=0.1",
                "-frames:v",
                "1",
                "-c:v",
                encoder,
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _encoder_candidates() -> List[str]:
    if sys.platform == "darwin":
        return ["h264_videotoolbox", "libx264"]
    if sys.platform == "win32":
        return ["h264_nvenc", "h264_qsv", "h264_amf", "libx264"]
    return ["h264_nvenc", "h264_qsv", "libx264"]


def _resolve_encoder(vcfg: Dict[str, Any]) -> str:
    req = str(vcfg.get("encoder", "auto")).lower()
    if req != "auto":
        return req
    for candidate in _encoder_candidates():
        if candidate == "libx264" or _probe_encoder(candidate):
            return candidate
    return "libx264"


def _video_codec_args(encoder: str, vcfg: Dict[str, Any], intermediate: bool = False) -> List[str]:
    br = str(
        vcfg.get("hw_intermediate_bitrate", "10M")
        if intermediate
        else vcfg.get("hw_bitrate", "4500k")
    )
    common = ["-pix_fmt", "yuv420p", "-video_track_timescale", VIDEO_TIMESCALE]
    if encoder == "h264_videotoolbox":
        return ["-c:v", encoder, "-b:v", br, "-allow_sw", "1", *common]
    if encoder == "h264_nvenc":
        preset = "p2" if intermediate else "p4"
        return ["-c:v", encoder, "-preset", preset, "-b:v", br, *common]
    if encoder == "h264_qsv":
        return ["-c:v", encoder, "-b:v", br, *common]
    if encoder == "h264_amf":
        return ["-c:v", encoder, "-quality", "speed" if intermediate else "balanced", "-b:v", br, *common]
    if intermediate:
        return ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast", *common]
    return [
        "-c:v",
        "libx264",
        "-crf",
        str(int(vcfg.get("crf", 20))),
        "-preset",
        str(vcfg.get("preset", "medium")),
        *common,
    ]


def _select_bgm_track(
    bgm_cfg: Dict[str, Any],
    seed_key: str,
    mood: str = "",
) -> Optional[Path]:
    enabled = bgm_cfg.get("enabled", "auto")
    if enabled is False or str(enabled).strip().lower() in ("false", "0", "no", "off"):
        return None

    bgm_dir = resolve_project_path(bgm_cfg.get("dir", "assets/bgm"))
    track_spec = str(bgm_cfg.get("track", "auto") or "auto").strip()
    if track_spec.lower() != "auto":
        candidate = Path(track_spec)
        if not candidate.is_absolute():
            candidate = bgm_dir / candidate
        if candidate.exists():
            return candidate
        if enabled is True:
            raise FileNotFoundError(f"Configured BGM track not found: {candidate}")
        return None

    if not bgm_dir.is_dir():
        return None

    # Prefer tracks inside the episode's planned mood subfolder when available
    tracks: List[Path] = []
    if mood:
        mood_dir = bgm_dir / mood
        if mood_dir.is_dir():
            tracks = sorted(
                p for p in mood_dir.rglob("*") if p.is_file() and p.suffix.lower() in BGM_EXTS
            )
    if not tracks:
        tracks = sorted(
            p for p in bgm_dir.rglob("*") if p.is_file() and p.suffix.lower() in BGM_EXTS
        )
    if not tracks:
        return None
    digest = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    return tracks[digest % len(tracks)]


def _build_audio_filter(
    audio_dur: float,
    lufs: float,
    bgm_cfg: Dict[str, Any],
) -> Tuple[str, str]:
    """Return (filter_complex_fragment, output_audio_label) for voice + auto-ducked BGM."""
    volume_db = float(bgm_cfg.get("volume_db", -22.0))
    fade_in = max(0.0, float(bgm_cfg.get("fade_in_sec", 1.5)))
    fade_out = max(0.0, float(bgm_cfg.get("fade_out_sec", 2.5)))
    fade_out_start = max(0.0, audio_dur - fade_out)
    ducking = bool(bgm_cfg.get("ducking", True))

    bgm_chain = (
        f"[2:a]aresample=48000,aformat=channel_layouts=stereo,"
        f"atrim=0:{audio_dur:.3f},asetpts=PTS-STARTPTS,"
        f"volume={volume_db:.1f}dB"
    )
    if fade_in > 0:
        bgm_chain += f",afade=t=in:st=0:d={fade_in:.2f}"
    if fade_out > 0 and fade_out_start > 0:
        bgm_chain += f",afade=t=out:st={fade_out_start:.2f}:d={fade_out:.2f}"

    if ducking:
        fc = (
            f"[1:a]aresample=48000,aformat=channel_layouts=stereo,asplit=2[voice_sc][voice_mix];"
            f"{bgm_chain}[bgm_raw];"
            f"[bgm_raw][voice_sc]sidechaincompress=threshold=0.04:ratio=2.5:attack=20:release=350:makeup=1[bgm_duck];"
            f"[voice_mix][bgm_duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"loudnorm=I={lufs}:TP=-1.5:LRA=11[aout]"
        )
    else:
        fc = (
            f"[1:a]aresample=48000,aformat=channel_layouts=stereo[voice_mix];"
            f"{bgm_chain}[bgm_raw];"
            f"[voice_mix][bgm_raw]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"loudnorm=I={lufs}:TP=-1.5:LRA=11[aout]"
        )
    return fc, "[aout]"


def _escape_ass_filter_path(path: Path) -> str:
    """Escape path separators and colons for FFmpeg's libass filter (Windows/POSIX safe)."""
    s = str(path).replace("\\", "/")
    s = s.replace(":", r"\:")
    s = s.replace("'", r"\'")
    return s


def _hex_rgba(hex_color: str) -> Tuple[int, int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) == 6:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255
    if len(h) == 8:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16)
    return 255, 255, 255, 70


def _make_backdrop(scene_img_path: Path, out_path: Path, vcfg: Dict[str, Any]) -> Path:
    """Build Option B blurred, darkened vertical backdrop with subtle card shadow & border."""
    width = int(vcfg.get("width", 1080))
    height = int(vcfg.get("height", 1920))
    card_size = int(vcfg.get("card_size", 960))
    card_x = int(vcfg.get("card_x", (width - card_size) // 2))
    card_y = int(vcfg.get("card_y", 230))
    blur_r = float(vcfg.get("bg_blur", 42))
    brightness = float(vcfg.get("bg_brightness", 0.42))
    saturation = float(vcfg.get("bg_saturation", 0.78))
    border_px = int(vcfg.get("card_border_px", 2))
    border_rgba = _hex_rgba(str(vcfg.get("card_border_color", "#ffffff44")))

    src = Image.open(scene_img_path).convert("RGB")
    bg = ImageOps.fit(src, (width, height), method=Image.Resampling.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=blur_r))
    bg = ImageEnhance.Color(bg).enhance(saturation)
    bg = ImageEnhance.Brightness(bg).enhance(brightness)

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    grad_start = int(height * 0.56)
    for y in range(grad_start, height):
        t = (y - grad_start) / max(1, height - grad_start)
        alpha = int(145 * (t ** 1.35))
        draw.line([(0, y), (width, y)], fill=(7, 10, 16, alpha))

    for y in range(0, 220):
        t = 1.0 - (y / 220.0)
        alpha = int(95 * (t ** 1.4))
        draw.line([(0, y), (width, y)], fill=(7, 10, 16, alpha))

    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rectangle(
        [card_x - 6, card_y + 16, card_x + card_size + 6, card_y + card_size + 28],
        fill=(0, 0, 0, 155),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=28))

    composed = Image.alpha_composite(bg.convert("RGBA"), overlay)
    composed = Image.alpha_composite(composed, shadow)

    if border_px > 0:
        bdraw = ImageDraw.Draw(composed)
        bdraw.rectangle(
            [
                card_x - border_px,
                card_y - border_px,
                card_x + card_size + border_px - 1,
                card_y + card_size + border_px - 1,
            ],
            outline=border_rgba,
            width=border_px,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out_path, format="PNG")
    return out_path


def _zoompan_expr(motion: str, frames: int, zoom_amt: float, pan_amt: float) -> Tuple[str, str, str]:
    denom = max(1, frames - 1)
    if motion == "zoom_out":
        z = f"{1.0 + zoom_amt:.4f}-{zoom_amt:.4f}*on/{denom}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif motion == "pan_left":
        z = f"{1.0 + zoom_amt:.4f}"
        x = f"(iw-iw/zoom)*({0.5 + pan_amt * 4:.4f}-{pan_amt * 8:.4f}*on/{denom})"
        y = "ih/2-(ih/zoom/2)"
    elif motion == "pan_right":
        z = f"{1.0 + zoom_amt:.4f}"
        x = f"(iw-iw/zoom)*({0.5 - pan_amt * 4:.4f}+{pan_amt * 8:.4f}*on/{denom})"
        y = "ih/2-(ih/zoom/2)"
    else:  # zoom_in
        z = f"1.0+{zoom_amt:.4f}*on/{denom}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    return z, x, y


def _probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {proc.stderr.strip()}")
    return max(0.1, float(proc.stdout.strip()))


def _render_scene_segments(
    backdrop_path: Path,
    scene_img_path: Path,
    idx: int,
    work_dir: Path,
    body_frames: int,
    head_xf_frames: int,
    tail_xf_frames: int,
    motion: str,
    vcfg: Dict[str, Any],
    encoder: str,
    scene_video_path: Optional[Path] = None,
) -> Tuple[Optional[Path], Path, Optional[Path]]:
    """Render one scene once and split out exact head/body/tail MP4 segments (no GOP drift)."""
    fps = int(vcfg.get("fps", 30))
    card_size = int(vcfg.get("card_size", 960))
    card_x = int(vcfg.get("card_x", 60))
    card_y = int(vcfg.get("card_y", 230))
    zoom_amt = float(vcfg.get("zoom_amount", 0.07))
    pan_amt = float(vcfg.get("pan_amount", 0.03))

    total_frames = head_xf_frames + body_frames + tail_xf_frames
    exact_dur = total_frames / float(fps)

    loop_clip = False
    if scene_video_path is not None:
        clip_dur = _probe_video_duration(scene_video_path)
        if exact_dur <= clip_dur:
            pts_factor = 1.0
        elif exact_dur <= clip_dur * 2.0:
            pts_factor = exact_dur / clip_dur
        else:
            pts_factor = 1.6
            loop_clip = True
        base_graph = (
            f"[1:v]setpts={pts_factor:.4f}*PTS,"
            f"fps={fps},"
            f"scale={card_size}:{card_size}:force_original_aspect_ratio=increase,"
            f"crop={card_size}:{card_size},"
            f"setsar=1[card];"
            f"[0:v][card]overlay={card_x}:{card_y}:shortest=1,format=yuv420p"
        )
    else:
        z_expr, x_expr, y_expr = _zoompan_expr(motion, total_frames, zoom_amt, pan_amt)
        base_graph = (
            f"[1:v]scale=1920:1920:force_original_aspect_ratio=increase,"
            f"crop=1920:1920,"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={card_size}x{card_size}:fps={fps},"
            f"setsar=1[card];"
            f"[0:v][card]overlay={card_x}:{card_y}:shortest=1,format=yuv420p"
        )

    outputs: List[Tuple[str, Path, int]] = []
    head_path: Optional[Path] = None
    body_path = work_dir / f"body_{idx:03d}.mp4"
    tail_path: Optional[Path] = None

    split_parts: List[str] = []
    trim_parts: List[str] = []
    if head_xf_frames > 0:
        head_path = work_dir / f"head_{idx:03d}.mp4"
        split_parts.append("[s_h]")
        trim_parts.append(f"[s_h]trim=start_frame=0:end_frame={head_xf_frames},setpts=PTS-STARTPTS[v_h]")
        outputs.append(("[v_h]", head_path, head_xf_frames))

    split_parts.append("[s_b]")
    trim_parts.append(
        f"[s_b]trim=start_frame={head_xf_frames}:end_frame={head_xf_frames + body_frames},setpts=PTS-STARTPTS[v_b]"
    )
    outputs.append(("[v_b]", body_path, body_frames))

    if tail_xf_frames > 0:
        tail_path = work_dir / f"tail_{idx:03d}.mp4"
        split_parts.append("[s_t]")
        trim_parts.append(
            f"[s_t]trim=start_frame={head_xf_frames + body_frames}:end_frame={total_frames},setpts=PTS-STARTPTS[v_t]"
        )
        outputs.append(("[v_t]", tail_path, tail_xf_frames))

    if len(split_parts) == 1:
        filter_complex = f"{base_graph}[v_b]"
    else:
        filter_complex = (
            f"{base_graph},split={len(split_parts)}{''.join(split_parts)};"
            + ";".join(trim_parts)
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-t",
        f"{exact_dur:.4f}",
        "-i",
        str(backdrop_path),
    ]
    if scene_video_path is not None:
        if loop_clip:
            cmd.extend(["-stream_loop", "-1"])
        cmd.extend(["-i", str(scene_video_path)])
    else:
        cmd.extend(["-i", str(scene_img_path)])
    cmd.extend(["-filter_complex", filter_complex])
    enc_args = _video_codec_args(encoder, vcfg, intermediate=True)
    for label, out_path, nframes in outputs:
        cmd.extend(
            [
                "-map",
                label,
                "-frames:v",
                str(nframes),
                "-r",
                str(fps),
                *enc_args,
                "-an",
                str(out_path),
            ]
        )

    _run_ffmpeg(cmd)
    return head_path, body_path, tail_path


def _render_transition_bridge(
    tail_path: Path,
    head_path: Path,
    out_path: Path,
    xf_frames: int,
    vcfg: Dict[str, Any],
    encoder: str,
) -> Path:
    """Crossfade only the short transition overlap (~14 frames) between two scenes."""
    fps = int(vcfg.get("fps", 30))
    xf_dur = xf_frames / float(fps)
    enc_args = _video_codec_args(encoder, vcfg, intermediate=True)
    # Offset 0 blends tail_path (frames 0..xf-1) directly into head_path (frames 0..xf-1)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(tail_path),
        "-i",
        str(head_path),
        "-filter_complex",
        f"[0:v][1:v]xfade=transition=fade:duration={xf_dur:.4f}:offset=0,format=yuv420p[v]",
        "-map",
        "[v]",
        "-frames:v",
        str(xf_frames),
        "-r",
        str(fps),
        *enc_args,
        "-an",
        str(out_path),
    ]
    _run_ffmpeg(cmd)
    return out_path


def _find_cn_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: List[Tuple[str, int]] = []
    # 1. Optional user-supplied font inside assets/fonts/
    custom_dir = PROJECT_ROOT / "assets" / "fonts"
    if custom_dir.is_dir():
        for ext in ("*.ttc", "*.ttf", "*.otf"):
            for fp in sorted(custom_dir.glob(ext)):
                candidates.append((str(fp), 0))

    # 2. OS-native bold/regular CJK font fallbacks
    if sys.platform == "darwin":
        candidates.extend(
            [
                ("/System/Library/Fonts/Hiragino Sans GB.ttc", 2),  # W6 bold
                ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
                ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
                ("/System/Library/Fonts/Supplemental/Songti.ttc", 0),
            ]
        )
    elif sys.platform == "win32":
        candidates.extend(
            [
                (r"C:\Windows\Fonts\msyhbd.ttc", 0),  # Microsoft YaHei Bold
                (r"C:\Windows\Fonts\msyh.ttc", 0),
                (r"C:\Windows\Fonts\simhei.ttf", 0),
                (r"C:\Windows\Fonts\simsun.ttc", 0),
            ]
        )
    else:
        candidates.extend(
            [
                ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
                ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
                ("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc", 0),
                ("/usr/share/fonts/truetype/noto/NotoSansSC-Bold.otf", 0),
                ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
                ("/usr/share/fonts/truetype/arphic/uming.ttc", 0),
            ]
        )

    for p, idx in candidates:
        fp = Path(p)
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size=size, index=idx)
            except Exception:  # noqa: BLE001
                try:
                    return ImageFont.truetype(str(fp), size=size)
                except Exception:  # noqa: BLE001
                    continue
    return ImageFont.load_default()


def _generate_cover(
    backdrop_path: Path,
    scene_img_path: Path,
    headline_cn: str,
    out_path: Path,
    vcfg: Dict[str, Any],
) -> Path:
    """Create a crisp 1080x1920 Douyin cover thumbnail from scene 1 + headline."""
    card_size = int(vcfg.get("card_size", 960))
    card_x = int(vcfg.get("card_x", 60))
    card_y = int(vcfg.get("card_y", 230))
    width = int(vcfg.get("width", 1080))

    canvas = Image.open(backdrop_path).convert("RGB")
    art = ImageOps.fit(
        Image.open(scene_img_path).convert("RGB"),
        (card_size, card_size),
        method=Image.Resampling.LANCZOS,
    )
    canvas.paste(art, (card_x, card_y))

    if headline_cn:
        draw = ImageDraw.Draw(canvas)
        text = headline_cn.strip()
        font_size = 86
        font = _find_cn_font(font_size)
        max_width = width - 120
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) > max_width and len(text) <= 11:
            font_size = int(font_size * max_width / max(1, bbox[2] - bbox[0]))
            font = _find_cn_font(max(60, font_size))
        elif (bbox[2] - bbox[0]) > max_width:
            mid = len(text) // 2
            split_pos = mid
            for offset in range(0, max(1, mid - 2)):
                for pos in (mid + offset, mid - offset):
                    if 2 < pos < len(text) - 2 and text[pos - 1] in "，。！？：、 ":
                        split_pos = pos
                        break
                else:
                    continue
                break
            text = text[:split_pos].strip() + "\n" + text[split_pos:].strip()

        bbox = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=18)
        tw = bbox[2] - bbox[0]
        tx = (width - tw) // 2
        ty = card_y + card_size + 88
        draw.multiline_text(
            (tx, ty),
            text,
            font=font,
            fill=(255, 255, 255),
            align="center",
            spacing=18,
            stroke_width=5,
            stroke_fill=(8, 11, 18),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    print(f"  [render] saved cover thumbnail to {out_path.name}")
    return out_path


def render_video(
    plan: Dict[str, Any],
    scene_paths: List[Path],
    ass_path: Path,
    audio_path: Path,
    output_dir: Path,
    cfg: Dict[str, Any],
    scene_clips: Optional[Dict[int, Path]] = None,
) -> Tuple[Path, Path]:
    """Render final Douyin 9:16 MP4 and cover.jpg using hardware encode + O(n) crossfade concat."""
    vcfg = cfg.get("video", {})
    fps = int(vcfg.get("fps", 30))
    lufs = float(vcfg.get("audio_lufs", -14.0))
    xfade_sec = float(vcfg.get("crossfade_sec", 0.45))
    keep_build = bool(vcfg.get("keep_build_files", False))
    encoder = _resolve_encoder(vcfg)

    work_dir = output_dir / "_build"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    scenes = plan["scenes"]
    if len(scenes) != len(scene_paths):
        raise RuntimeError(f"Mismatch: {len(scenes)} scenes vs {len(scene_paths)} image files")

    n = len(scenes)
    clip_map = scene_clips or {}
    xf_frames = max(2, int(round(xfade_sec * fps))) if n > 1 else 0
    clip_note = f", {len(clip_map)} I2V clip(s)" if clip_map else ""
    print(f"  [render] building {n} magazine-card scenes (Option B, {fps} fps, encoder={encoder}{clip_note})...")

    heads: List[Optional[Path]] = []
    bodies: List[Path] = []
    tails: List[Optional[Path]] = []
    first_backdrop: Optional[Path] = None

    for i, (sc, img_path) in enumerate(zip(scenes, scene_paths)):
        idx = int(sc["scene_id"])
        backdrop_path = work_dir / f"backdrop_{idx:03d}.png"
        _make_backdrop(img_path, backdrop_path, vcfg)
        if i == 0:
            first_backdrop = backdrop_path

        scene_frames = max(xf_frames + 2, int(round(float(sc["duration"]) * fps)))
        head_xf = xf_frames if i > 0 else 0
        tail_xf = xf_frames if i < n - 1 else 0
        # Centered transition window keeps total duration = sum(scene_frames) exactly
        half_left = head_xf // 2
        half_right = tail_xf - (tail_xf // 2)
        body_frames = max(2, scene_frames - half_left - half_right)

        head_p, body_p, tail_p = _render_scene_segments(
            backdrop_path=backdrop_path,
            scene_img_path=img_path,
            idx=idx,
            work_dir=work_dir,
            body_frames=body_frames,
            head_xf_frames=head_xf,
            tail_xf_frames=tail_xf,
            motion=sc["motion"],
            vcfg=vcfg,
            encoder=encoder,
            scene_video_path=clip_map.get(idx),
        )
        heads.append(head_p)
        bodies.append(body_p)
        tails.append(tail_p)

    # Render only the short 0.45s transition bridges, then stream-copy concat everything in <1s
    concat_entries: List[Path] = []
    if n > 1:
        print(f"  [render] blending {n - 1} short crossfade bridges + stream-copy concat...")
    for i in range(n):
        concat_entries.append(bodies[i])
        if i < n - 1:
            assert tails[i] is not None and heads[i + 1] is not None
            bridge_path = work_dir / f"trans_{i + 1:03d}.mp4"
            _render_transition_bridge(tails[i], heads[i + 1], bridge_path, xf_frames, vcfg, encoder)
            concat_entries.append(bridge_path)

    concat_list = work_dir / "concat.txt"
    concat_list.write_text(
        "".join(f"file '{p.name}'\n" for p in concat_entries),
        encoding="utf-8",
    )
    visual_track = work_dir / "visual_full.mp4"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(visual_track),
        ],
        cwd=work_dir,
    )

    # Final pass: burn bilingual ASS subtitles + optional auto-ducked BGM + normalize to -14 LUFS
    video_path = output_dir / "video.mp4"
    bgm_cfg = cfg.get("bgm", {})
    seed_key = audio_path.parent.name or output_dir.name
    bgm_mood = str(plan.get("bgm_mood", "") or "").strip()
    bgm_path = _select_bgm_track(bgm_cfg, seed_key, mood=bgm_mood)
    ass_arg = ass_path.name if ass_path.parent == output_dir else _escape_ass_filter_path(ass_path)
    final_enc = _video_codec_args(encoder, vcfg, intermediate=False)

    if bgm_path is not None:
        duck_label = "auto-ducked" if bgm_cfg.get("ducking", True) else "flat"
        print(
            f"  [render] burning bilingual subtitles + mixing BGM '{bgm_path.name}' "
            f"({duck_label}, {bgm_cfg.get('volume_db', -22.0)} dB, {encoder})..."
        )
        audio_fc, audio_out_label = _build_audio_filter(
            float(plan.get("audio_duration_sec", 0.0)),
            lufs,
            bgm_cfg,
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(visual_track),
            "-i",
            str(audio_path),
            "-stream_loop",
            "-1",
            "-i",
            str(bgm_path),
            "-filter_complex",
            f"[0:v]ass={ass_arg}[vout];{audio_fc}",
            "-map",
            "[vout]",
            "-map",
            audio_out_label,
            *final_enc,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
    else:
        print(f"  [render] burning bilingual subtitles + normalizing audio ({encoder})...")
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(visual_track),
            "-i",
            str(audio_path),
            "-vf",
            f"ass={ass_arg}",
            "-af",
            f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *final_enc,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
    _run_ffmpeg(cmd, cwd=output_dir)
    print(f"  [render] saved final video to {video_path.name}")

    cover_path = output_dir / "cover.jpg"
    assert first_backdrop is not None
    _generate_cover(
        first_backdrop,
        scene_paths[0],
        str(plan.get("cover_headline_cn", "")),
        cover_path,
        vcfg,
    )

    if not keep_build:
        shutil.rmtree(work_dir, ignore_errors=True)
        print("  [render] cleaned up temporary _build/ files")

    return video_path, cover_path
