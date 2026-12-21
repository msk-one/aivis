---
name: aivis
description: Run AIVIS Stage 1 video indexing, anti-cheat full-watch verification, precision 6-FPS trimming, and viral clip bundle generation for downstream AI video editors. Use when indexing Google Drive or local gaming footage, selecting viral clips for a creative scenario, or consuming AIVIS run bundles (`index.md`, `manifest.json`, `watch_audit.json`, master clips, and audio stems).
---

# AIVIS — Stage 1 Video Indexing & Viral Clip Pipeline

Use this skill to operate the `aivis` CLI and consume its structured Stage 1 handoff bundles for downstream composition (such as GPT Astra 6.3, Fable 5.2, HyperFrames, or FFmpeg/NLE timelines).

## 1. Verify Environment Readiness

Before indexing, check the selected Gemini backend and your local tools.

```bash
uv run aivis doctor --ping-gemini
```

- Check `AIVIS_GEMINI_BACKEND`. For `api`, use `GEMINI_API_KEY` or `GOOGLE_API_KEY`. For `antigravity`, check the signed-in subscription with `agy models`. Both send media to Google. Keep the chosen backend if a request fails.
- If `NVENC GPU` reports `CPU FALLBACK`, AIVIS automatically uses `libx264` with no extra flags required.
- On macOS, set `AIVIS_SYNCED_DRIVE_FOLDER` to a synced folder to use its Drive URL. AIVIS checks the Drive ID. Other URLs need `gdrive` access. For local files, use `--local-dir`.

## 2. Prefetch & Run Stage 1 Workflows

### Prefetch a Google Drive folder (optional warmup)

Downloads raw source recordings into `.aivis_cache/` (read-only) and pre-builds `720p30` analysis proxies without calling Gemini yet:

```bash
uv run aivis prefetch "<DRIVE_FOLDER_URL>"
```

### Review before cutting

When the user wants a scenario or ranked moments first, run the review command with a fresh output folder.

```bash
uv run aivis review --drive-folder "<DRIVE_FOLDER_URL>" --scenario "Show the building tools in use" --deep-scan --out ./runs/review
```

Compare `indexes/` and `watch_audit.json` with the recordings in every subfolder. Each recording needs a complete timeline and passing frame checks. Report missing or failed recordings before proposing cuts. Read `ranked.json` for source times and scores. Keep useful in-game tool selections in the review. Stop here until the user approves editing.

### Run the full Stage 1 pipeline (Google Drive source)

Watches 100% of every video with anti-cheat canary verification, shortlists candidates for the scenario, refines boundaries at 6 FPS, scores clips, and exports a complete bundle under `runs/<run_id>/`:

```bash
uv run aivis run "<DRIVE_FOLDER_URL>" \
  --scenario "High-intensity boss clutch moments with clean HUD framing and peak audio reactions" \
  --handles 0.5 \
  --max-clips 20 \
  --min-score 55
```

You can also pass a UTF-8 prompt file to `--scenario path/to/scenario.md` or specify a custom output path with `--out path/to/bundle`.

### Run on a local folder

Skip Google Drive completely by passing `--local-dir`:

```bash
uv run aivis run --local-dir "./recordings" --scenario "Top comedic physics fails and instant-karma clips"
```

### Layer 1 Index Only

To build and verify the reusable Layer 1 video index without exporting clips yet:

```bash
uv run aivis index "<DRIVE_FOLDER_URL>"
# or with local recordings
uv run aivis index --local-dir "./recordings"
```

### Optional Drive Upload

Google Drive access is **read-only by default**. Only pass `--upload-drive "<DEST_FOLDER_URL>"` when the user explicitly requests uploading the finished run bundle back to Drive.

## 3. Caching, Reuse, `--deep-scan`, and `--force-rewatch`

AIVIS caches Layer 1 verified video indexes per asset hash inside `.aivis_cache/`:

- **Default (fast reuse):** Re-running `aivis run` with a new `--scenario` against the same folder reuses the verified Layer 1 index immediately—no redundant full-video Gemini re-watch needed.
- **`--deep-scan`:** Use when the scenario targets subtle, domain-specific visual cues (e.g., micro-HUD numbers, specific inventory icons, quiet background gags) that benefit from a scenario-aware Layer 1 pass.
- **`--force-rewatch`:** Use only when you explicitly need to invalidate cached Layer 1 indexes and re-run full-video watching and anti-cheat canary verification from scratch.

## 4. Consuming the Stage 1 Output Bundle

Every completed `aivis run` produces a self-contained bundle in `runs/<run_id>/`:

```text
runs/<run_id>/
├── index.md              # Human- and agent-readable ranked clip catalog & edit notes
├── manifest.json         # Machine-readable clip metadata, timings, focal regions, and file paths
├── watch_audit.json      # Anti-cheat 100% full-watch verification & canary pass/fail audit log
└── clips/
    ├── <clip_id>.mp4     # Frame-accurate master clips with pre/post editorial handles
    └── stems/            # Separated audio tracks (e.g., game audio vs. commentary/mic) when present
```

### Required Agent Reading Order

1. **Read `watch_audit.json` first** to confirm every source video passed anti-cheat full-watch verification (`verified_complete: true`) before trusting coverage claims.
2. **Read `index.md`** for a fast narrative overview of ranked clips, headlines, composite scores, and creative sequencing context.
3. **Read `manifest.json`** as the source of truth for exact edit geometry and asset paths when generating downstream timelines, EDLs, HyperFrames compositions, or FFmpeg scripts.

### Key `manifest.json` Fields to Honor in Downstream Edits

Never guess cut points or crop coordinates when `manifest.json` already provides verified 6-FPS precision measurements:

- **Action Timing (relative to the exported master clip):**
  - `in_clip_action_start_sec`: Exact moment the core action/hook begins inside the exported clip.
  - `in_clip_peak_sec`: Climax/impact beat (ideal for beat-sync, SFX hits, zoom punch-ins, or speed ramps).
  - `in_clip_action_end_sec`: Exact moment the action resolves before trailing handle padding.
- **Editorial Handles:**
  - `handle_pre_sec` and `handle_post_sec`: Clean buffer seconds baked before `in_clip_action_start_sec` and after `in_clip_action_end_sec` for J-cuts, L-cuts, transitions, and motion-blur ramps. Trim inside handles for hard cuts; keep handles intact for crossfades or audio overlaps.
- **Vertical Reframing (`9:16`):**
  - `focal_region_9x16`: Recommended vertical crop/framing region so downstream editors (GPT Astra 6.3, Fable 5.2, HyperFrames, or FFmpeg `crop` filters) keep the key gameplay subject centered without cutting off critical action.
- **Multi-Track Audio Stems:**
  - Check `clips/stems/` (and stem references in `manifest.json`) before mixing. Use isolated commentary/mic and game-audio stems for ducking, sidechain compression, captions/transcription, or independent SFX balancing instead of ducking a flattened stereo mix.
