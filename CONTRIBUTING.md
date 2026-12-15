# Contributing to AIVIS

Thanks for your interest in contributing to **AIVIS**! This guide covers local setup, code quality checks, and pull request expectations.

## Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (Python package & environment manager)
- **FFmpeg & FFprobe** available on `PATH`
  - **Windows:** `choco install ffmpeg -y` or `winget install Gyan.FFmpeg`
  - **macOS:** `brew install ffmpeg`
  - **Ubuntu / Debian:** `sudo apt-get update && sudo apt-get install -y ffmpeg`

## Local Development Setup

1. Fork and clone the repository:

   ```bash
   git clone https://github.com/msk-one/aivis.git
   cd aivis
   ```

2. Sync all runtime and development dependencies with `uv`:

   ```bash
   uv sync --all-extras
   ```

3. Copy `.env.example` to `.env` and populate `GEMINI_API_KEY` if you plan to run live API checks:

   ```bash
   cp .env.example .env
   ```

4. Verify your local environment:

   ```bash
   uv run aivis doctor
   ```

## Linting & Testing

Before opening a pull request, make sure both Ruff linting and the full pytest suite pass cleanly:

```bash
uv run ruff check src tests
uv run pytest -v
```

If you want Ruff to format or auto-fix imports/lint issues during development:

```bash
uv run ruff check --fix src tests
```

## Pull Request Guidelines

- **Keep changes focused:** One logical feature, bug fix, or refactor per PR, with tests covering new behavior or regressions.
- **Maintain strict hygiene:** Never commit real API keys, `.env` files, real Google Drive folder IDs, personal emails, machine-specific absolute paths, or raw video/audio media files.
- **Preserve security invariants:** Do not introduce `shell=True` subprocess calls, bypass path/symlink boundary checks, or log raw credentials. See [SECURITY.md](SECURITY.md) for details.
- **Cross-platform compatibility:** CI runs on both `ubuntu-latest` and `windows-latest`. Use `pathlib.Path`, UTF-8 encoding explicitly when reading/writing text files, and avoid OS-specific shell assumptions.
- **License:** By submitting a contribution, you agree that your work will be licensed under the [Apache License 2.0](LICENSE).
