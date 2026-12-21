# AIVIS

[![CI](https://github.com/msk-one/aivis/actions/workflows/ci.yml/badge.svg)](https://github.com/msk-one/aivis/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python >=3.12](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB.svg)](https://www.python.org/downloads/)
[![Gemini 4 + Decision-1](https://img.shields.io/badge/Gemini-4%20%2B%20Decision--1-4285F4.svg)](https://ai.google.dev/)
[![FFmpeg NVENC / x264](https://img.shields.io/badge/FFmpeg-NVENC%20%2F%20x264-007808.svg)](https://ffmpeg.org/)

**Index raw gameplay. Verify every frame. Cut for agents.**

AIVIS (`aivis`) is an open-source, Apache-2.0 gameplay indexing, anti-cheat full-watch verification, and frame-accurate clip extraction pipeline powered by **Google Gemini 4** and **FFmpeg**. Built for both humans and downstream AI video composition agents — including **GPT Astra 6.3**, **Fable 5.2**, Claude Code, Antigravity, Cursor, Gemini CLI, and Codex — it transforms multi-hour Google Drive or local gaming recordings into verified, transition-ready master clips with structured editorial metadata.

---

## Quick Start

### Option 1: With an AI coding agent (Recommended)

Install the AIVIS skill directly into your coding or media agent:

```bash
npx skills add msk-one/aivis
```

This installs [`skills/aivis/SKILL.md`](skills/aivis/SKILL.md), teaching your agent how to diagnose local FFmpeg/NVENC and Gemini API readiness, index raw gameplay folders with 100% watch-integrity audits, iterate on new creative scenarios against the cached index, and hand off cut master clips plus `manifest.json` and `index.md` to downstream editing agents.

#### Example Prompts

- **Cold start from Google Drive:**
  > "Run `aivis doctor --ping-gemini`, then index and cut the top 20 viral clutch highlights from `https://drive.google.com/drive/folders/YOUR_FOLDER_ID` with 0.5s transition handles and a minimum calibrated score of 60."
- **Multi-creator highlight montage:**
  > "Recursively index every creator subfolder inside `https://drive.google.com/drive/folders/YOUR_FOLDER_ID`, confirm that passing windows cover every recording in `watch_audit.json`, and extract the funniest squad fails and comebacks for a 60-second vertical montage."
- **Re-cut cached library for a new narrative:**
  > "Using our cached Layer 1 index for `YOUR_FOLDER_ID` (do not re-watch), run a new scenario focused strictly on cinematic boss-fight reveals and environmental showcases, exporting up to 15 clips with 0.75s handles."
- **Local OBS replay folder:**
  > "Index all raw recordings in `./recordings/session_04` using `--local-dir`, preserve separate game and microphone audio stems, and hand off `runs/<run_id>/index.md` for GPT Astra 6.3 assembly."

### Option 2: Using the CLI / Standalone Project

#### Prerequisites

- **Python `>=3.12`** and [`uv`](https://docs.astral.sh/uv/)
- **FFmpeg & FFprobe** on `PATH` (NVIDIA GPU with `h264_nvenc` recommended; falls back automatically to `libx264` CPU encoding)
- For the API, use `GEMINI_API_KEY` or `GOOGLE_API_KEY` with access to Gemini 4 and `gemini-decision-1`. For a subscription, sign in to [Antigravity CLI](https://antigravity.google/docs/cli/acp/), check `agy models` and set `AIVIS_GEMINI_BACKEND=antigravity`. Both options send media to Google.
- For remote Google Drive access and uploads, sign in with the `gdrive` CLI. On macOS, you can read a synced folder through Drive for desktop instead.

#### Terminal Workflow

1. **Clone and install dependencies:**
   ```bash
   git clone https://github.com/msk-one/aivis.git
   cd aivis
   uv sync --all-extras
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Set your Gemini backend in .env
   ```

3. **Verify environment, GPU NVENC, and Gemini connectivity:**
   ```bash
   uv run aivis doctor --ping-gemini
   ```

4. **Run the full indexing, verification, and clip export pipeline:**
   ```bash
   uv run aivis run "https://drive.google.com/drive/folders/YOUR_FOLDER_ID" \
     --scenario "High-retention viral gaming highlights: clutches, absurd fails, or huge reactions" \
     --handles 0.5 --max-clips 25 --min-score 60
   ```

   This example reads local recordings and sends them to Gemini.

   ```bash
   uv run aivis run --local-dir ./recordings \
     --scenario "Best boss fights and comedic squad moments" \
     --handles 0.5 --max-clips 20
   ```

---

## Review before cutting

```bash
uv run aivis review --local-dir ./footage --deep-scan --out ./runs/review \
  --scenario "Show how the player selects a wall, rotates it and places it."
```

For Google Drive, replace `--local-dir ./footage` with `--drive-folder <URL>`. Choose an empty output folder. Each file in `indexes/` describes one recording from start to finish, with timestamps in source seconds. The watcher flags tool interactions so a useful selection menu can qualify even when the game is paused.

`watch_audit.json` records the time ranges and frame checks. The observations cover the full timeline, and the verifier checks a sample of frames against those observations. If a recording fails, AIVIS saves the audit and stops before ranking. On success, `ranked.json` lists proposed in, peak and out times with five scores. No clips are cut.

## Features

- **Coverage.** AIVIS checks the timeline from the first second to the last. It allows one millisecond for rounding. The default windows last four minutes and overlap by 15 seconds. For each window, FFmpeg extracts up to three frames from the analysis copy. A separate model request checks whether the descriptions match those frames. If a check fails, AIVIS can retry shorter sections with Gemini 4 Neon or Carbon.
- **Selection.** On Antigravity, AIVIS asks for candidates from each recording with gameplay or tool use. If there are more eligible recordings than candidate slots, it reviews them in groups. Recordings with more gameplay or tool interactions get priority for extra slots. A recording can finish without a match.
- **Timing.** Gemini 4 Carbon checks each candidate at 6 fps with up to six seconds of context on each side. It keeps relevant tool use and skips idle menus and loading screens.
- **Ranking.** The API uses `gemini-decision-1` for frame checks and scoring. Antigravity uses Gemini 4 Neon. Both rank moments across the folder by relevance to your brief (35%), estimated viral potential (25%), the first two seconds (20%), visual clarity (10%) and audio reaction (10%).
- **NVENC Hardware Master Cutting & Multi-Track Stems** — Lightweight `720p30` analysis proxies cut Gemini upload size by ~75% while final clips are frame-accurately cut from the untouched `4K60`/`1440p60`/`1080p60` masters at CQ/CRF `18` (`h264_nvenc` with `libx264` fallback), complete with configurable pre/post transition handles, `9:16` focal crop coordinates, and standalone `.m4a` stems for multi-track OBS recordings.
- **Two-Layer Hybrid Caching** — Raw downloads, `720p30` proxies, 47-hour Gemini Files API leases, and verified Layer 1 `BaseVideoIndex` artifacts live in `.aivis_cache/`. Index a multi-hour VOD library once, then test unlimited creative scenario prompts in minutes.
- **Agent-Native Dual Handoff** — Exports a flat ranked `manifest.json`, a token-efficient `index.md` catalog, and a cryptographic-style `watch_audit.json` certificate, intentionally leaving creative beat sequencing, pacing, and transitions to downstream composition agents.

---

## How It Works & Architecture

```mermaid
flowchart LR
    SRC["Source Footage (Google Drive / Local)"] --> CACHE["Prefetch & 720p30 Proxy Cache"]
    CACHE --> WATCH["Layer 1 Watch (gemini-4-hydrogen)"]
    WATCH --> GATEA["Gate A: Coverage & Entropy Audit"]
    GATEA --> GATEB["Frame checks with Decision 1 or Gemini 4 Neon"]
    GATEB -->|"Fail: Split & Escalate"| ESC["Escalation (gemini-4-neon / gemini-4-carbon)"]
    ESC --> GATEA
    GATEB -->|"100% Verified"| IDX["Cached BaseVideoIndex (.aivis_cache)"]
    IDX --> SHORT["Pass 2A: Scenario Shortlist (gemini-4-carbon)"]
    SHORT --> TRIM["Pass 2B: 6-FPS Precision Trim (gemini-4-carbon)"]
    TRIM --> SCORE["Scoring with Decision 1 or Gemini 4 Neon"]
    SCORE -->|review| REVIEW["Ranked times and scores (ranked.json)"]
    SCORE -->|run| CUT["Master Cut & Stems (FFmpeg NVENC / x264)"]
    CUT --> BUNDLE["Handoff Bundle (manifest.json, index.md, watch_audit.json)"]
```

### Package Architecture

| Module | Responsibility |
| --- | --- |
| `aivis.drive` | Recursive Google Drive discovery via `gdrive` CLI, local directory scanning, and content-addressed caching (`CacheManager`). |
| `aivis.media` | `FFprobe` inspection, `720p30` multi-track `amix` proxy generation, blind canary JPEG extraction, and NVENC/x264 master clip & stem cutting. |
| `aivis.gemini` | Sends media to Gemini through Antigravity CLI or the Google APIs. The API client reuses uploaded files and retries temporary failures. |
| `aivis.pipeline.watcher` | Static overlapping window planner, anti-cheat micro-beat prompting (`VisualProofAnchor`s), and seam stitching across windows. |
| `aivis.pipeline.verifier` | Gate A deterministic coverage/entropy checks, Gate B blind canary-frame audits, and self-healing `hydrogen → neon → carbon` escalation. |
| `aivis.pipeline.selector` | Pass 2A folder-wide scenario shortlisting, Pass 2B `6.0 FPS` high-resolution trimming, deduplication, and Pass 2C calibrated 5-axis scoring. |
| `aivis.pipeline.exporter` | Orchestrates master clip cutting and writes `manifest.json`, `index.md`, and `watch_audit.json` into `runs/<run_id>/`. |
| `aivis.security` | Path-traversal guards, Drive ID/URL sanitization, secret redaction helpers, and safe subprocess validation. |

---

## Agent Handoff Bundle (`runs/<run_id>/`)

Every `aivis run` emits a self-contained handoff directory ready for **GPT Astra 6.3**, **Fable 5.2**, or any custom editing workflow:

```text
runs/run_20261215_180000_a1b2c3/
├── clips/
│   ├── clip_001_last_second_1v4_ace_clutch.mp4
│   ├── clip_002_boss_arena_collapse_escape.mp4
│   └── stems/                              # Created when multi-track OBS audio is present
│       ├── clip_001_track0_game.m4a
│       └── clip_001_track1_mic.m4a
├── manifest.json                           # Full machine-readable ClipCatalogManifest
├── index.md                                # Token-efficient Markdown catalog for LLM agents
└── watch_audit.json                        # Coverage and sampled frame checks for each recording
```

### Example `CatalogClip` Record (`manifest.json`)

```json
{
  "clip_id": "clip_001",
  "rank": 1,
  "source_file_id": "drive_file_01",
  "source_filename": "ranked_session_01.mp4",
  "source_subfolder": "creator_a/ranked",
  "source_relative_path": "creator_a/ranked/ranked_session_01.mp4",
  "detected_game_title": "Valorant",
  "clip_relpath": "clips/clip_001_last_second_1v4_ace_clutch.mp4",
  "source_cut_start_sec": 312.1,
  "source_action_start_sec": 312.6,
  "source_peak_sec": 319.8,
  "source_action_end_sec": 324.2,
  "source_cut_end_sec": 324.7,
  "clip_duration_sec": 12.6,
  "handle_pre_sec": 0.5,
  "handle_post_sec": 0.5,
  "in_clip_action_start_sec": 0.5,
  "in_clip_peak_sec": 7.7,
  "in_clip_action_end_sec": 12.1,
  "headline": "Last-Second 1v4 Ace Clutch Through Smoke",
  "visual_description": "Player flicks through collapsing smoke on low HP to win a 1v4 post-plant round.",
  "scenario_fit_rationale": "Immediate combat tension within 1s and explosive crowd reaction at peak impact.",
  "editorial_hook_tags": ["1v4_clutch", "flick_shot", "vocal_reaction"],
  "pacing_curve": "build_to_explosion",
  "continuity_tags": {
    "game_title": "Valorant",
    "map_or_zone": "Ascent — A Site",
    "loadout_or_character": "Jett / Vandal",
    "visual_tone": "high_contrast_action"
  },
  "focal_region_9x16": {
    "center_x_norm": 0.5,
    "center_y_norm": 0.48,
    "recommended_crop_width_norm": 0.3164,
    "has_facecam": true,
    "facecam_box_norm": [0.02, 0.72, 0.21, 0.96],
    "critical_hud_notes": "Keep top killfeed and center crosshair clear of captions.",
    "reframing_advice": "Split-screen facecam top inset with center crosshair locked in lower 70%."
  },
  "audio_tracks": [
    {
      "track_order": 0,
      "inferred_role": "game_audio",
      "codec": "aac",
      "channels": 2,
      "stem_relpath": "clips/stems/clip_001_track0_game.m4a"
    },
    {
      "track_order": 1,
      "inferred_role": "microphone",
      "codec": "aac",
      "channels": 2,
      "stem_relpath": "clips/stems/clip_001_track1_mic.m4a"
    }
  ],
  "scores": {
    "composite_score": 89.6,
    "scenario_relevance": 94.0,
    "virality_potential": 91.2,
    "hook_strength_first_2s": 85.5,
    "visual_clarity": 82.0,
    "audio_reaction_energy": 86.0,
    "mean_confidence": 0.93
  },
  "source_verified_complete": true
}
```

---

## CLI Reference & Configuration

### Commands

| Command | Key Flags | Description |
| --- | --- | --- |
| `aivis doctor` | `--ping-gemini` | Check local dependencies and optionally send a test request through the selected Gemini backend. |
| `aivis review` | `--local-dir` or `--drive-folder`, `--scenario`, `--out`, `--deep-scan`, `--max-clips`, `--min-score` | Describe every recording and rank moments without exporting clips. |
| `aivis prefetch` | `[DRIVE_FOLDER]`, `-d / --drive-folder`, `--recursive / --no-recursive` | Downloads raw Google Drive videos into `.aivis_cache/` and pre-builds `720p30` analysis proxies. |
| `aivis index` | `[DRIVE_FOLDER]`, `-d / --drive-folder`, `-l / --local-dir`, `--recursive / --no-recursive`, `--deep-scan-scenario`, `--force-rewatch` | Runs Layer 1 discovery, proxying, full-watch indexing, and two-gate anti-cheat verification without cutting clips. |
| `aivis run` | `[DRIVE_FOLDER]`, `-s / --scenario`, `-d / --drive-folder`, `-l / --local-dir`, `-o / --out`, `--handles` (`0.5`), `--max-clips` (`30`), `--min-score` (`55.0`), `--recursive / --no-recursive`, `--deep-scan`, `--force-rewatch`, `--upload-drive` | Runs the complete Stage 1 pipeline: verified watch → shortlist → 6-FPS trim → 5-axis scoring → NVENC/x264 master cut → agent handoff bundle. |

> **Tip:** `--scenario` and `--deep-scan-scenario` accept either an inline prompt string or a path to a UTF-8 Markdown/text brief (for example, `--scenario briefs/weekly_shorts.md`).

### Environment & Configuration

Settings load automatically from process environment variables, `.env`, or `aivis.env` (via `AivisSettings` in `src/aivis/config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `AIVIS_GEMINI_BACKEND` | `api` | Use `antigravity` to run Gemini 4 through the CLI subscription. If it fails, AIVIS stops without switching to a key. |
| `AIVIS_AGY_BIN` | `agy` | Path to the Antigravity executable. |
| `AIVIS_AGY_TIMEOUT_SEC` | `300` | Time limit per subscription request. |
| `AIVIS_SYNCED_DRIVE_FOLDER` | *(unset)* | macOS path to a folder in Drive for desktop. AIVIS reads it locally when its Drive ID matches the requested folder. Other URLs use `gdrive`. |
| `GEMINI_API_KEY` | *(unset)* | Required for API access. `GOOGLE_API_KEY` also works. |
| `AGY_ACCOUNT` | *(unset)* | Optional Google account selector when multiple accounts are connected in `gdrive`. |
| `AIVIS_CACHE_DIR` | `.aivis_cache` | Directory for cached raw videos, `720p30` proxies, Gemini file leases, and Layer 1 indexes. |
| `AIVIS_RUNS_DIR` | `runs` | Default output root for `runs/<run_id>/` handoff bundles. |
| `WATCH_MODEL` | `gemini-4-hydrogen` | Pass 1 static-window watcher model. |
| `ESCALATION_MODEL` | `gemini-4-neon` | Self-healing re-watch model after Gate A/B failures. |
| `DIRECTOR_MODEL` | `gemini-4-carbon` | Shortlist, 6-FPS high-resolution trim, and final escalation model. |
| `DECISION_MODEL` | `gemini-decision-1` | API model for blind frame checks and scoring. Antigravity uses the escalation model (Gemini 4 Neon by default) for both. |
| `VIDEO_CQ_OR_CRF` | `18` | Master clip quality factor (`-cq 18` for NVENC, `-crf 18` for `libx264`). |
| `PREFER_NVENC` | `true` | Prefer NVIDIA `h264_nvenc` hardware encoding with automatic CPU fallback. |
| `MAX_CONCURRENCY` | `4` | Maximum concurrent verification and refinement workers. |

### Development & Tests

```bash
uv run ruff check src tests
uv run pytest -v
```

---

## Security & Privacy

- **Secrets stay local:** `.env`, `aivis.env`, `.aivis_cache/`, and `runs/` are excluded from version control. API keys are never written into `manifest.json`, `index.md`, or `watch_audit.json`.
- **Safe command execution:** All `ffmpeg`, `ffprobe`, and `gdrive` subprocesses run with `shell=False` and strict argument lists.
- **Read-only Drive access by default:** `aivis prefetch`, `aivis index`, and `aivis run` only read from Google Drive unless you explicitly pass `--upload-drive <DESTINATION_FOLDER_ID>`.
- **Input & path hygiene:** Drive folder IDs/URLs and local filesystem paths are validated and normalized via `aivis.security` to prevent path traversal and malformed inputs.

For vulnerability reporting and our security policy, see [SECURITY.md](SECURITY.md).

---

## Contributing

Contributions, bug reports, new game-specific verification tests, and agent workflow improvements are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

---

## License

AIVIS is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for full details.
