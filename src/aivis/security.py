"""Security helpers for secret redaction, input validation, and safe filesystem paths."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

_GOOGLE_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_QUERY_SECRET_RE = re.compile(r"([?&](?:key|api_key|access_token)=)[^&\s\"']+", re.IGNORECASE)
_HEADER_API_KEY_RE = re.compile(r"(x-goog-api-key\s*[:=]\s*)\S+", re.IGNORECASE)
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE)

_DRIVE_ID_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,255}")
_UNSAFE_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_CONTROL_AND_SLASH_RE = re.compile(r"[\x00-\x1f\x7f/\\]+")

_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def redact_secrets(text: str, extra_secrets: Iterable[str | None] = ()) -> str:
    """Scrub API keys, bearer tokens, query/header secrets, and explicit secret literals."""
    if not text:
        return text

    redacted = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", text)
    redacted = _HEADER_API_KEY_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _GOOGLE_API_KEY_RE.sub("[REDACTED]", redacted)

    literals: list[str] = []
    for secret in extra_secrets:
        if not secret:
            continue
        cleaned = secret.strip()
        if len(cleaned) >= 8:
            literals.append(cleaned)

    for literal in sorted(set(literals), key=len, reverse=True):
        redacted = redacted.replace(literal, "[REDACTED]")

    return redacted


def validate_drive_id_token(token: str) -> str:
    """Validate that a Google Drive ID token is safe for CLI arguments and paths."""
    if not isinstance(token, str) or not _DRIVE_ID_TOKEN_RE.fullmatch(token):
        raise ValueError(
            "Invalid Google Drive ID token: must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,255}$"
        )
    return token


def _is_windows_reserved_name(name: str) -> bool:
    stem_before_first_dot = name.split(".", 1)[0].rstrip(" ")
    return stem_before_first_dot.upper() in _WINDOWS_RESERVED_STEMS


def sanitize_filename_safe(name: str, max_len: int = 180) -> str:
    """Sanitize an untrusted filename for safe cross-platform (including Windows) storage."""
    if max_len < 1:
        raise ValueError("max_len must be >= 1")

    fallback = "video.mp4"[:max_len]
    if not name:
        return fallback

    # Strip directory components across both POSIX and Windows separators.
    base = re.split(r"[/\\]", name)[-1]
    cleaned = _UNSAFE_FILENAME_CHARS_RE.sub("_", base)
    cleaned = cleaned.strip(" .")

    if not cleaned or cleaned in {".", ".."}:
        return fallback

    if _is_windows_reserved_name(cleaned):
        cleaned = f"_{cleaned}"

    if len(cleaned) > max_len:
        suffix = PurePosixPath(cleaned).suffix
        if suffix and len(suffix) < max_len:
            stem = cleaned[: len(cleaned) - len(suffix)]
            budget = max_len - len(suffix)
            truncated_stem = stem[:budget].rstrip(" .")
            if not truncated_stem or truncated_stem in {".", ".."}:
                truncated_stem = "video"[:budget] or "v"[:budget]
            cleaned = f"{truncated_stem}{suffix}"
        else:
            cleaned = cleaned[:max_len].rstrip(" .")

    if not cleaned or cleaned in {".", ".."}:
        return fallback

    if _is_windows_reserved_name(cleaned):
        if len(cleaned) >= max_len:
            suffix = PurePosixPath(cleaned).suffix
            if suffix and len(suffix) + 1 < max_len:
                stem = cleaned[: len(cleaned) - len(suffix)]
                cleaned = f"_{stem[: max_len - len(suffix) - 1]}{suffix}"
            else:
                cleaned = f"_{cleaned[: max_len - 1]}"
        else:
            cleaned = f"_{cleaned}"

    return cleaned


def sanitize_rel_path_segment(segment: str) -> str:
    """Sanitize a single relative path folder segment."""
    if not segment:
        return "folder"

    cleaned = _CONTROL_AND_SLASH_RE.sub("", segment)
    cleaned = cleaned.strip().lstrip(" -").strip()

    if not cleaned or cleaned in {".", ".."}:
        return "folder"

    if _is_windows_reserved_name(cleaned):
        cleaned = f"_{cleaned}"

    return cleaned


def ensure_within_directory(target: Path, parent: Path) -> Path:
    """Resolve target and parent paths and ensure target stays within parent."""
    resolved_parent = parent.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_parent):
        raise ValueError(
            f"Path traversal blocked: '{resolved_target}' escapes '{resolved_parent}'"
        )
    return resolved_target
