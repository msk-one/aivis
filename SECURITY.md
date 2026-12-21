# Security Policy

## Supported Versions

Security updates are provided for the latest release in the `0.1.x` series:

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |
| `< 0.1` | No        |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Instead, submit a private report via GitHub Security Advisories:

- **Report URL:** https://github.com/msk-one/aivis/security/advisories/new

When reporting, please include:

1. A clear description of the vulnerability and its potential impact.
2. Steps to reproduce, proof-of-concept inputs, or relevant log excerpts (with any API keys or tokens removed).
3. Affected version(s), OS, and Python/FFmpeg environment details.

We will acknowledge receipt promptly, assess severity, and coordinate disclosure once a fix is ready.

## Security Design & Built-In Controls

AIVIS processes untrusted filenames, external cloud folders, local media directories, and third-party APIs. The codebase enforces the following defense-in-depth controls:

### 1. API Key Isolation & Redaction
- Configuration models mark secret fields with `repr=False` so credentials are excluded from `repr()`, debug dumps, and structured object logs.
- The Typer CLI configures `pretty_exceptions_show_locals=False` to prevent local variables containing API keys from being printed in tracebacks.
- Error handlers and log formatters apply secret-pattern redaction before surfacing diagnostic output.
- `.env`, `.env.*`, and `*.env` are gitignored by default (only the template `.env.example` is tracked). Never commit real API keys or OAuth tokens.

### 2. Read-Only Google Drive by Default
- Discovery, metadata inspection, and video prefetching exclusively invoke read-only Google Drive commands (`gdrive readonly ...`).
- Mutating Google Drive operations (`gdrive mutate ...`) are never invoked during `prefetch`, `index`, or standard `run` executions, and are only triggered when the operator explicitly supplies `--upload-drive <FOLDER_URL_OR_ID>`.

### 3. Subprocess & Path-Boundary Hardening
- **Zero `shell=True`:** All external commands (`ffmpeg`, `ffprobe`, `gdrive`) are executed via argument arrays without invoking a system shell.
- **Leading-hyphen CLI flag injection defenses:** User-supplied Drive IDs, filenames, and paths passed to `gdrive`, `ffprobe`, and `ffmpeg` are validated and guarded against leading-`-` option injection.
- **Path traversal & Windows filename neutralization:** Remote Drive filenames and relative paths are sanitized to stay within the configured cache and run directories, neutralizing path traversal (`..`), invalid characters, and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`, `LPT1`–`LPT9`).
- **Symlink exfiltration guards:** Local directory scanning (`--local-dir`) and bundle uploads (`--upload-drive`) reject symlinks that resolve outside the intended root boundary.
- **Bounded traversal & timeouts:** Recursive folder discovery enforces a bounded maximum depth, and external subprocesses enforce explicit execution timeouts to prevent runaway hangs.

### 4. Local Cache & Media Privacy
- Raw gameplay recordings, extracted master clips, audio stems, and run bundles remain strictly local inside gitignored `.aivis_cache/` and `runs/` directories unless you explicitly pass `--upload-drive`.
- The API backend uses the Gemini Files API for analysis proxies. With `AIVIS_GEMINI_BACKEND=antigravity`, the signed-in CLI sends video segments with audio, sampled frames, prompts and descriptions to Google. AIVIS starts each request in a temporary directory, disables tools and omits provider keys from the CLI environment. A subscription error stops the request.
