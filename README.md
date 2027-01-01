# Script2Video (Douyin Daily Pipeline)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Zero-cost daily pipeline converting **English audio + English voice script** into a **9:16 Douyin video** (`1080×1920`) with:
- Editorial tech-magazine AI scene illustrations (**Cloudflare Workers AI `flux-1-schnell`** free tier; optional **SiliconFlow** provider for stronger paid models)
- **Option B framing:** blurred darkened vertical backdrop + sharp square artwork above center + subtle Ken Burns motion & crossfades
- **Bilingual EN/CN `.ass` subtitles** positioned inside Douyin UI safe zones
- Optional **auto-ducked background music** (drop tracks into `assets/bgm/`; stays voice-only when empty), normalized to **-14 LUFS**
- Ready-to-post **`video.mp4` + `cover.jpg` + `publish.md`**

## Preview

| Generated Cover (`cover.jpg`) | Rendered Frame (`video.mp4`) |
| :---: | :---: |
| ![Sample cover](docs/sample-cover.jpg) | ![Sample frame](docs/sample-frame.jpg) |

## Setup

Works on **macOS, Windows, and Linux** with automatic hardware detection:
- **Video encoder (`video.encoder: auto`):** `h264_videotoolbox` (macOS) → `h264_nvenc` (NVIDIA) → `h264_qsv` (Intel) → `h264_amf` (AMD) → `libx264` fallback.
- **Alignment device (`alignment.device: auto`):** `cuda` when an NVIDIA GPU is available, else `cpu` (`mps` is opt-in).
- **Fonts (`font_cn`/`font_en: auto`):** `Hiragino Sans GB`/`Helvetica Neue` (macOS), `Microsoft YaHei`/`Segoe UI` (Windows), `Noto Sans CJK SC`/`DejaVu Sans` (Linux). You can also drop a custom CJK font into `assets/fonts/` for `cover.jpg`.

1. **System prerequisites:**
   - **macOS:** `brew install ffmpeg python@3.12`
   - **Ubuntu/Debian:** `sudo apt install ffmpeg fonts-noto-cjk`
   - **Windows:** install FFmpeg (`winget install Gyan.FFmpeg`) and Python 3.11/3.12
2. **Install Python dependencies:**
   ```bash
   # macOS / Linux (with uv)
   uv venv --python 3.12 .venv
   uv pip install -r requirements.txt

   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```
   *(NVIDIA GPU users on Windows/Linux: install CUDA-enabled `torch` from https://pytorch.org/get-started/locally/ before running `alignment` on GPU.)*
3. **Fill in `.env` (copy from `.env.example`):**
   - `GEMINI_API_KEY` — Google AI Studio free key
   - `CLOUDFLARE_API_TOKEN` — token with **Workers AI** permission
   - `CLOUDFLARE_ACCOUNT_ID` — Cloudflare Dashboard → Workers & Pages / AI → Workers AI (right sidebar)
   - `SILICONFLOW_API_KEY` — optional SiliconFlow image API key (paid per image)

## Daily Usage

Drop each episode into `input/YYYY-MM-DD/`:
```text
input/2026-12-27/
├── audio.mp3      # .mp3 / .m4a / .wav / .aac / .flac / .ogg
└── script.txt     # exact English voiceover script
```

Run manually:
```bash
.venv/bin/python run_daily.py
# Or a single folder:
.venv/bin/python run_daily.py --date 2026-12-27
# Fast zero-API-call ~12s preview (saved under output/<date>/preview/):
.venv/bin/python run_daily.py --date 2026-12-27 --dry-run
# After editing plan.json, run again. A changed visual_prompt regenerates that
# scene (and its clip); unchanged scenes stay cached.
.venv/bin/python run_daily.py --date 2026-12-27
# Rebuild captions and the video from the current plan:
.venv/bin/python run_daily.py --date 2026-12-27 --from subtitles
# Re-encode video.mp4 from the scenes, clips, and bilingual.ass already on disk:
.venv/bin/python run_daily.py --date 2026-12-27 --only render
# Ask the LLM for a new storyboard, then refresh only scenes whose prompts changed:
.venv/bin/python run_daily.py --date 2026-12-27 --only plan --force
.venv/bin/python run_daily.py --date 2026-12-27
# Ignore caches for every stage that runs:
.venv/bin/python run_daily.py --date 2026-12-27 --force
```

`--from` and `--only` take `align`, `plan`, `images`, `clips`, `subtitles`, or `render`. The first unchanged run after an upgrade records prompt fingerprints for existing scenes and leaves those files in place.
Alignment, planning, subtitles, and rendering also track their input fingerprints in `stage_fingerprints.json`; a changed source or setting refreshes only the affected stages and their downstream outputs.

Outputs are written to `output/YYYY-MM-DD/`:
- `aligned.json` — cached forced-alignment timestamps
- `plan.json` — editable CN translations + scene storyboard
- `scenes/scene_001.png ...` — cached AI illustrations (`scenes/manifest.json` stores each prompt fingerprint)
- `clips/scene_001.mp4 ...` — optional image-to-video clips (`clips/manifest.json`)
- `bilingual.ass` — editable Douyin-safe bilingual subtitles
- `video.mp4` — final `1080×1920` Douyin video
- `stage_fingerprints.json` — cached inputs for alignment, planning, subtitles, and rendering
- `cover.jpg` — cover thumbnail with Chinese headline
- `publish.md` — 3 title options, caption, hashtags

## Background Music (Optional)

Drop royalty-free instrumental tracks into `assets/bgm/` (gitignored). When tracks exist, `render.py` loops, fades in/out, and **auto-ducks** BGM under the voiceover (`bgm.enabled: auto` in `config.yaml`). When `assets/bgm/` is empty, videos render voice-only.

Gemini automatically picks a `bgm_mood` in `plan.json` (zero extra API calls) matching these optional subfolders:
- `assets/bgm/tech_minimal/` — general AI/tech news (also the fallback)
- `assets/bgm/cinematic_tension/` — AI safety, risks, controversies
- `assets/bgm/optimistic_pulse/` — breakthroughs, launches, milestones
- `assets/bgm/calm_analytical/` — deep dives, benchmarks, explainers

Optional helper scripts under `scripts/` to build your own local track library:
- `scripts/generate_box_music.py` — uses **api.box** Suno API (`BOX_API_KEY`; includes free signup trial credits).
- `scripts/generate_ace_music.py` — uses **ACE Music API** (`ACE_API_KEY`; **paid only**, no free API tier — \$0.12–\$0.15/song).

## Optional Daily Schedule

- **macOS (`launchd`):** Create `~/Library/LaunchAgents/com.script2video.daily.plist` pointing to:
  - ProgramArguments: `["/path/to/Script2Video/.venv/bin/python", "/path/to/Script2Video/run_daily.py"]`
  - WorkingDirectory: `/path/to/Script2Video`
  - StartCalendarInterval: `{ Hour: 7, Minute: 0 }`
- **Linux (`cron`):**
  ```cron
  0 7 * * * cd /path/to/Script2Video && .venv/bin/python run_daily.py >> logs/cron.log 2>&1
  ```
- **Windows (Task Scheduler):** Create a daily trigger running `.venv\Scripts\python.exe` with argument `run_daily.py` and *Start in* set to your `Script2Video` folder.

## License

This project is licensed under the [MIT License](LICENSE).
