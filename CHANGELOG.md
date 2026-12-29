# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Planned: replace Ken Burns animation over still illustrations with AI-generated motion footage per scene (real running video).

## [0.1.0] - 2026-12-28

First public release. This release establishes the **scene-illustration pipeline**: each video is built from AI-generated still illustrations animated with Ken Burns motion and crossfades. Full generated motion footage (real running video per scene) is planned for a future release.

### Added

- Daily pipeline (`run_daily.py`) converting English audio + voice script into a 9:16 Douyin video (`1080×1920`) with `video.mp4`, `cover.jpg`, and `publish.md` outputs.
- AI **scene illustrations** via Cloudflare Workers AI (`flux-1-schnell` free tier) with editorial tech-magazine styling — the visual backbone of this release (still images, not generated video).
- "Option B" framing: blurred darkened vertical backdrop, sharp square artwork above center, Ken Burns motion and crossfades over the still illustrations.
- Bilingual EN/CN `.ass` subtitles positioned inside Douyin UI safe zones, with forced-alignment timestamps cached in `aligned.json`.
- Editable scene storyboard and CN translations via `plan.json`.
- Auto-ducked background music mixing (drop tracks into `assets/bgm/`; voice-only when empty), normalized to -14 LUFS, plus music generation helper scripts.
- Automatic BGM mood selection during planning.
- Cross-platform support (macOS / Windows / Linux) with automatic hardware detection: video encoder auto-selection (`h264_videotoolbox` → `h264_nvenc` → `h264_qsv` → `h264_amf` → `libx264`), CUDA/CPU alignment device, and per-OS font defaults.
- CLI flags: `--date`, `--dry-run` (zero-API ~12s preview), `--force` (ignore cache/`.done`).
- MIT license.

[Unreleased]: https://github.com/YonghengZou/Script2Video/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/YonghengZou/Script2Video/releases/tag/v0.1.0
