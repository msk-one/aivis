"""Content-addressed local cache for raw masters, proxies, Gemini leases, and indexes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from aivis.drive.gdrive_cli import DriveAccessError, GDriveClient
from aivis.models.index import BaseVideoIndex
from aivis.models.media import DriveVideoAsset, GeminiFileLease

_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_UNSAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _sanitize_filename(name: str, max_len: int = 180) -> str:
    """Produce a safe single-segment filename compatible with Windows and POSIX."""
    # Drop any path components if present.
    leaf = name.replace("\\", "/").split("/")[-1]
    cleaned = _UNSAFE_FILENAME_RE.sub("_", leaf).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        return "video.mp4"

    if max_len > 0 and len(cleaned) > max_len:
        suffix = Path(cleaned).suffix
        stem = Path(cleaned).stem
        if suffix and len(suffix) < max_len:
            budget = max_len - len(suffix)
            truncated_stem = stem[:budget].rstrip(" .") or "video"[:budget]
            cleaned = f"{truncated_stem}{suffix}"
        else:
            cleaned = cleaned[:max_len].rstrip(" .") or "video.mp4"

    first_segment = cleaned.split(".", 1)[0].strip().upper()
    if first_segment in _WINDOWS_RESERVED_STEMS:
        if max_len > 0 and len(cleaned) >= max_len:
            suffix = Path(cleaned).suffix
            stem = Path(cleaned).stem
            if suffix and len(suffix) + 1 < max_len:
                cleaned = f"_{stem[: max_len - len(suffix) - 1]}{suffix}"
            else:
                cleaned = f"_{cleaned[: max_len - 1]}"
        else:
            cleaned = f"_{cleaned}"

    return cleaned


def _sanitize_key(key: str) -> str:
    cleaned = _UNSAFE_KEY_RE.sub("_", key.strip())
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("Cache key cannot be empty or a relative path segment.")
    return cleaned


def _atomic_write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
        return path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class CacheManager:
    """Manages `<cache_dir>/{raw,proxies,leases,indexes,folders}` on local disk."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.raw_dir = self.cache_dir / "raw"
        self.proxies_dir = self.cache_dir / "proxies"
        self.leases_dir = self.cache_dir / "leases"
        self.indexes_dir = self.cache_dir / "indexes"
        self.folders_dir = self.cache_dir / "folders"
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for directory in (
            self.raw_dir,
            self.proxies_dir,
            self.leases_dir,
            self.indexes_dir,
            self.folders_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def scenario_hash(scenario: str | None) -> str | None:
        """Return a 12-char SHA-256 hex digest of a non-blank scenario prompt, or None."""
        if scenario is None:
            return None
        stripped = scenario.strip()
        if not stripped:
            return None
        return hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:12]

    def _assert_within_cache(self, path: Path) -> Path:
        resolved_cache = self.cache_dir.resolve()
        resolved_path = path.resolve()
        if not resolved_path.is_relative_to(resolved_cache):
            raise ValueError(
                f"Resolved cache path escapes cache directory ({resolved_cache}): {resolved_path}"
            )
        return path

    def raw_path_for(self, asset: DriveVideoAsset) -> Path:
        """Return `<cache_dir>/raw/<fingerprint>/<safe_filename>`."""
        fp = _sanitize_key(asset.fingerprint)
        safe_name = _sanitize_filename(asset.name)
        return self._assert_within_cache(self.raw_dir / fp / safe_name)

    def proxy_path_for(self, asset: DriveVideoAsset) -> Path:
        """Return `<cache_dir>/proxies/<fingerprint>_720p30.mp4`."""
        fp = _sanitize_key(asset.fingerprint)
        return self._assert_within_cache(self.proxies_dir / f"{fp}_720p30.mp4")

    def ensure_raw_downloaded(
        self,
        asset: DriveVideoAsset,
        drive: GDriveClient | None = None,
    ) -> Path:
        """Return local raw video path, downloading from Drive only on a cache miss."""
        if asset.local_source_path:
            local_path = Path(asset.local_source_path)
            if local_path.exists() and local_path.is_file():
                return local_path

        cached_path = self.raw_path_for(asset)
        if cached_path.exists() and cached_path.is_file() and cached_path.stat().st_size > 0:
            return cached_path

        if drive is None:
            raise DriveAccessError(
                f"Video '{asset.relative_display_path}' ({asset.file_id}) is not cached locally "
                "and no GDriveClient was provided to download it."
            )

        self._ensure_dirs()
        return drive.download_file(asset.file_id, cached_path)

    def _lease_path(self, fingerprint: str) -> Path:
        return self._assert_within_cache(self.leases_dir / f"{_sanitize_key(fingerprint)}.json")

    def load_file_lease(self, fingerprint: str) -> GeminiFileLease | None:
        """Load a cached Gemini Files API lease if present and still valid."""
        path = self._lease_path(fingerprint)
        if not path.exists() or not path.is_file():
            return None
        try:
            lease = GeminiFileLease.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            return None
        if not lease.is_valid():
            return None
        return lease

    def save_file_lease(self, lease: GeminiFileLease) -> Path:
        """Persist a Gemini Files API lease atomically to disk."""
        self._ensure_dirs()
        path = self._lease_path(lease.fingerprint)
        return _atomic_write_text(path, lease.model_dump_json(indent=2))

    def _index_path(self, fingerprint: str, scenario_hash: str | None = None) -> Path:
        key = _sanitize_key(scenario_hash) if scenario_hash and scenario_hash.strip() else "base"
        fp = _sanitize_key(fingerprint)
        return self._assert_within_cache(self.indexes_dir / f"{fp}__{key}.json")

    def load_video_index(
        self,
        fingerprint: str,
        scenario_hash: str | None = None,
    ) -> BaseVideoIndex | None:
        """Load a cached Layer 1 video index for `(fingerprint, scenario_hash)`."""
        path = self._index_path(fingerprint, scenario_hash)
        if not path.exists() or not path.is_file():
            return None
        try:
            return BaseVideoIndex.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            return None

    def save_video_index(self, index: BaseVideoIndex) -> Path:
        """Persist a Layer 1 `BaseVideoIndex` keyed by fingerprint and scenario hash."""
        self._ensure_dirs()
        path = self._index_path(
            index.asset.fingerprint,
            index.deep_scan_scenario_hash or "base",
        )
        return _atomic_write_text(path, index.model_dump_json(indent=2))

    def _folder_discovery_path(self, root_id: str) -> Path:
        return self._assert_within_cache(self.folders_dir / f"{_sanitize_key(root_id)}.json")

    def save_folder_discovery(self, root_id: str, assets: list[DriveVideoAsset]) -> Path:
        """Persist a discovered Google Drive folder asset list for offline/cross-sandbox reuse."""
        self._ensure_dirs()
        path = self._folder_discovery_path(root_id)
        payload = [asset.model_dump(mode="json") for asset in assets]
        return _atomic_write_text(path, json.dumps(payload, indent=2))

    def load_folder_discovery(self, root_id: str) -> list[DriveVideoAsset] | None:
        """Load a previously persisted Drive folder discovery list if present."""
        path = self._folder_discovery_path(root_id)
        if not path.exists() or not path.is_file():
            return None
        try:
            adapter = TypeAdapter(list[DriveVideoAsset])
            return adapter.validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            return None
