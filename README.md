# Script2Video (Douyin Daily Pipeline)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Zero-cost daily pipeline converting **English audio + English voice script** into a **9:16 Douyin video** (`1080×1920`) with:
- Editorial tech-magazine AI scene illustrations (**Cloudflare Workers AI `flux-1-schnell`** free tier)
- **Option B framing:** blurred darkened vertical backdrop + sharp square artwork above center + subtle Ken Burns motion & crossfades
- **Bilingual EN/CN `.ass` subtitles** positioned inside Douyin UI safe zones
- Voice-only audio normalized to **-14 LUFS**
- Ready-to-post **`video.mp4` + `cover.jpg` + `publish.md`**

## Setup

1. Install Python dependencies (Python 3.12 via `uv`):
   ```bash
   uv venv --python /opt/homebrew/bin/python3.12 .venv
   uv pip install -r requirements.txt
   ```
2. Fill in `.env` (copy from `.env.example`):
   - `GEMINI_API_KEY` — Google AI Studio free key
   - `CLOUDFLARE_API_TOKEN` — token with **Workers AI** permission
   - `CLOUDFLARE_ACCOUNT_ID` — Cloudflare Dashboard → Workers & Pages / AI → Workers AI (right sidebar)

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
# Force re-run ignoring cache/.done:
.venv/bin/python run_daily.py --date 2026-12-27 --force
```

Outputs are written to `output/YYYY-MM-DD/`:
- `aligned.json` — cached forced-alignment timestamps
- `plan.json` — editable CN translations + scene storyboard
- `scenes/scene_001.png ...` — cached AI illustrations
- `bilingual.ass` — editable Douyin-safe bilingual subtitles
- `video.mp4` — final `1080×1920` Douyin video
- `cover.jpg` — cover thumbnail with Chinese headline
- `publish.md` — 3 title options, caption, hashtags

## Optional Daily Schedule (`launchd`)

Create `~/Library/LaunchAgents/com.script2video.daily.plist` pointing to:
- ProgramArguments: `["/path/to/Script2Video/.venv/bin/python", "/path/to/Script2Video/run_daily.py"]`
- WorkingDirectory: `/path/to/Script2Video`
- StartCalendarInterval: `{ Hour: 7, Minute: 0 }`

## License

This project is licensed under the [MIT License](LICENSE).
