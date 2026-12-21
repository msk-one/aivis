"""Google Drive CLI wrapper and local video discovery."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from aivis.models.media import DriveVideoAsset

VIDEO_EXTENSIONS: set[str] = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".ts", ".m4v"}

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
SHORTCUT_MIME_TYPE = "application/vnd.google-apps.shortcut"

_MIME_BY_EXTENSION: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".ts": "video/mp2t",
    ".m4v": "video/x-m4v",
}

MAX_FOLDER_DEPTH = 16

_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_PATH_PATTERNS = (
    re.compile(r"(?:^|/)folders/([A-Za-z0-9][A-Za-z0-9_-]*)"),
    re.compile(r"(?:^|/)file/d/([A-Za-z0-9][A-Za-z0-9_-]*)"),
    re.compile(r"(?:^|/)d/([A-Za-z0-9][A-Za-z0-9_-]*)"),
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f]+")
_PATH_SEPS_RE = re.compile(r"[/\\]+")


class DriveAccessError(RuntimeError):
    """Raised when Google Drive CLI access, auth, lookup, download, or upload fails."""


def _guess_video_mime(filename: str) -> str:
    return _MIME_BY_EXTENSION.get(Path(filename).suffix.lower(), "video/mp4")


def _is_video_name_or_mime(name: str, mime_type: str | None) -> bool:
    if mime_type and mime_type.lower().startswith("video/"):
        return True
    return Path(name).suffix.lower() in VIDEO_EXTENSIONS


def _validate_id(file_id: str) -> str:
    """Validate a Google Drive ID so crafted values can never inject CLI flags."""
    if not isinstance(file_id, str):
        raise ValueError("Google Drive ID must be a string.")
    cleaned = file_id.strip()
    if not cleaned or not _DRIVE_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Google Drive ID: {file_id!r}")
    return cleaned


def _sanitize_drive_folder_name(name: str, *, fallback: str = "folder") -> str:
    """Sanitize a Drive folder name segment against path traversal and CLI option injection."""
    cleaned = _CONTROL_CHARS_RE.sub("", name)
    cleaned = _PATH_SEPS_RE.sub("_", cleaned.strip("/\\")).strip()
    while cleaned and (cleaned[0] == "-" or cleaned[0].isspace()):
        cleaned = cleaned[1:]
    cleaned = cleaned.strip()
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def parse_drive_id(url_or_id: str) -> str:
    """Extract a Google Drive file/folder ID from a Drive URL or validate a bare ID."""
    if not isinstance(url_or_id, str):
        raise ValueError("Google Drive URL or ID must be a string.")
    cleaned = url_or_id.strip()
    if not cleaned:
        raise ValueError("Google Drive URL or ID cannot be empty.")

    looks_like_url = "://" in cleaned or "/" in cleaned or "?" in cleaned or "=" in cleaned
    if looks_like_url:
        candidate_url = cleaned if "://" in cleaned else f"https://{cleaned.lstrip('/')}"
        parsed = urlparse(candidate_url)
        for pattern in _PATH_PATTERNS:
            match = pattern.search(parsed.path)
            if match and _DRIVE_ID_RE.fullmatch(match.group(1)):
                return match.group(1)
        query_ids = parse_qs(parsed.query).get("id", [])
        for qid in query_ids:
            qid_clean = qid.strip()
            if qid_clean and _DRIVE_ID_RE.fullmatch(qid_clean):
                return qid_clean
        raise ValueError(f"Could not extract Google Drive ID from URL: {url_or_id!r}")

    return _validate_id(cleaned)


class GDriveClient:
    """Subprocess wrapper around the `gdrive` plugin CLI."""

    def __init__(
        self,
        agy_account: str | None = None,
        gdrive_bin: str = "gdrive",
        max_retries: int = 6,
        retry_backoff_sec: float = 2.0,
        metadata_timeout_sec: float = 60.0,
        transfer_timeout_sec: float = 3600.0,
        synced_folder: Path | None = None,
    ) -> None:
        self.agy_account = agy_account.strip() if agy_account and agy_account.strip() else None
        self.gdrive_bin = gdrive_bin
        self.max_retries = max(0, max_retries)
        self.retry_backoff_sec = max(0.0, retry_backoff_sec)
        self.metadata_timeout_sec = metadata_timeout_sec
        self.transfer_timeout_sec = transfer_timeout_sec
        self.synced_folder = synced_folder

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.agy_account:
            env["AGY_ACCOUNT"] = self.agy_account
        return env

    @staticmethod
    def _is_transient_rate_or_server_error(combined_output: str) -> bool:
        lowered = combined_output.lower()
        return any(
            token in lowered
            for token in (
                "ratelimitexceeded",
                "rate_limit_exceeded",
                "userratelimitexceeded",
                "quota exceeded",
                "error 429",
                "error 503",
                "backenderror",
            )
        )

    def _run(
        self,
        args: list[str],
        *,
        retry_transient: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.gdrive_bin, *args]
        effective_timeout = self.metadata_timeout_sec if timeout is None else timeout
        attempts = (self.max_retries + 1) if retry_transient else 1
        last_proc: subprocess.CompletedProcess[str] | None = None
        for attempt in range(attempts):
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=self._build_env(),
                    timeout=effective_timeout,
                )
            except FileNotFoundError as exc:
                raise DriveAccessError(
                    f"Google Drive CLI binary {self.gdrive_bin!r} was not found on PATH."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise DriveAccessError(
                    f"Google Drive CLI command timed out after {effective_timeout}s: "
                    f"{self.gdrive_bin} {' '.join(args)}"
                ) from exc
            last_proc = proc
            if proc.returncode == 0:
                return proc
            if attempt < attempts - 1 and self._is_transient_rate_or_server_error(
                self._combined_output(proc)
            ):
                if self.retry_backoff_sec > 0:
                    time.sleep(min(15.0, self.retry_backoff_sec * (2**attempt)))
                continue
            return proc
        assert last_proc is not None
        return last_proc

    @staticmethod
    def _combined_output(proc: subprocess.CompletedProcess[str]) -> str:
        parts = [p.strip() for p in (proc.stderr, proc.stdout) if p and p.strip()]
        return "\n".join(parts)

    def _raise_for_failure(
        self,
        proc: subprocess.CompletedProcess[str],
        *,
        action: str,
        file_id: str | None = None,
    ) -> None:
        if proc.returncode == 0:
            return
        combined = self._combined_output(proc)
        lowered = combined.lower()

        if "needs authentication" in lowered:
            raise DriveAccessError(combined)

        if "no credentials found" in lowered or "gdrive auth login" in lowered:
            raise DriveAccessError(
                f"Google Drive CLI is not authenticated: {combined}"
            )

        if file_id and (
            "404" in lowered or "notfound" in lowered or "not found" in lowered
        ):
            account_desc = (
                f"account {self.agy_account!r}" if self.agy_account else "the active gdrive account"
            )
            raise DriveAccessError(
                f"Google Drive folder/file '{file_id}' was not found by {account_desc}. "
                f"Either share '{file_id}' with your connected Google Drive plugin account "
                f"or select the owning account via AGY_ACCOUNT. "
                f"Underlying gdrive output: {combined}"
            )

        raise DriveAccessError(
            f"gdrive {action} failed (exit {proc.returncode}): {combined or 'no output'}"
        )

    @staticmethod
    def _parse_json(stdout: str, *, context: str) -> Any:
        text = stdout.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise DriveAccessError(
                f"Failed to parse JSON output from gdrive ({context}): {exc}"
            ) from exc

    def check_cli(self) -> tuple[bool, str]:
        """Verify that the `gdrive` binary is installed and executable."""
        try:
            proc = self._run(["--version"], timeout=self.metadata_timeout_sec)
        except DriveAccessError as exc:
            return False, str(exc)
        output = self._combined_output(proc)
        if proc.returncode == 0:
            return True, output or f"{self.gdrive_bin} is available"
        return False, output or f"{self.gdrive_bin} --version exited with code {proc.returncode}"

    def check_auth(self) -> tuple[bool, str]:
        """Verify that `gdrive` has valid authenticated access."""
        try:
            proc = self._run(
                ["readonly", "ls", "--max", "1", "--json"],
                timeout=self.metadata_timeout_sec,
            )
        except DriveAccessError as exc:
            return False, str(exc)

        if proc.returncode == 0:
            account_suffix = f" (AGY_ACCOUNT={self.agy_account})" if self.agy_account else ""
            return True, f"Google Drive CLI authenticated and ready{account_suffix}."

        combined = self._combined_output(proc)
        if "needs authentication" in combined.lower():
            return False, combined
        if self._is_transient_rate_or_server_error(combined):
            return (
                True,
                "Authenticated (transient Google Drive API rate limit hit during check; "
                "automatic retry enabled).",
            )
        return (
            False,
            f"Google Drive authentication check failed: {combined or f'exit {proc.returncode}'}. "
            "Sign in via the Google Drive plugin or set AGY_ACCOUNT.",
        )

    def get_info(self, file_id: str) -> dict[str, Any]:
        """Fetch Drive metadata for a single file or folder ID."""
        file_id = _validate_id(file_id)
        proc = self._run(
            ["readonly", "info", file_id, "--json"],
            timeout=self.metadata_timeout_sec,
        )
        self._raise_for_failure(proc, action=f"readonly info {file_id}", file_id=file_id)
        data = self._parse_json(proc.stdout, context=f"readonly info {file_id}")
        if not isinstance(data, dict):
            raise DriveAccessError(
                f"Unexpected non-object JSON from gdrive readonly info {file_id}: {type(data).__name__}"
            )
        return data

    def _list_folder(self, folder_id: str) -> list[dict[str, Any]]:
        folder_id = _validate_id(folder_id)
        proc = self._run(
            ["readonly", "ls", folder_id, "--json"],
            timeout=self.metadata_timeout_sec,
        )
        self._raise_for_failure(proc, action=f"readonly ls {folder_id}", file_id=folder_id)
        data = self._parse_json(proc.stdout, context=f"readonly ls {folder_id}")
        if data is None:
            return []
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            for key in ("files", "items"):
                if key in data:
                    val = data[key]
                    if val is None:
                        return []
                    if isinstance(val, list):
                        return [item for item in val if isinstance(item, dict)]
        raise DriveAccessError(
            f"Unexpected JSON shape from gdrive readonly ls {folder_id}: {type(data).__name__}"
        )

    @staticmethod
    def _parse_size_bytes(raw_size: Any) -> int:
        if raw_size is None or raw_size == "":
            return 0
        try:
            return max(0, int(raw_size))
        except (TypeError, ValueError):
            return 0

    def _build_video_asset(
        self,
        *,
        file_id: str,
        entry: dict[str, Any],
        parent_folder_id: str,
        relative_folder_path: str,
        override_name: str | None = None,
    ) -> DriveVideoAsset:
        meta = dict(entry)
        if meta.get("size") is None or not meta.get("md5Checksum"):
            enriched = self.get_info(file_id)
            for key in ("name", "mimeType", "size", "md5Checksum", "modifiedTime"):
                if (meta.get(key) is None or meta.get(key) == "") and enriched.get(key) is not None:
                    meta[key] = enriched[key]

        name = override_name or str(meta.get("name") or file_id)
        mime_type = str(meta.get("mimeType") or "") or _guess_video_mime(name)
        size_bytes = self._parse_size_bytes(meta.get("size"))
        md5_checksum = str(meta["md5Checksum"]) if meta.get("md5Checksum") else None
        modified_time = str(meta["modifiedTime"]) if meta.get("modifiedTime") else None

        return DriveVideoAsset(
            file_id=file_id,
            name=name,
            mime_type=mime_type,
            size_bytes=size_bytes,
            md5_checksum=md5_checksum,
            modified_time=modified_time,
            parent_folder_id=parent_folder_id,
            relative_folder_path=relative_folder_path,
        )

    def discover_videos(
        self,
        folder_url_or_id: str,
        recursive: bool = True,
    ) -> tuple[str, list[DriveVideoAsset]]:
        """Discover all video assets under a Google Drive folder URL or ID."""
        root_id = parse_drive_id(folder_url_or_id)
        if self.synced_folder:
            local = self.synced_folder.expanduser().resolve()
            if local.is_dir() and _drivefs_id(local) == root_id:
                return root_id, discover_local_videos(local, recursive=recursive)
        root_info = self.get_info(root_id)

        root_mime = str(root_info.get("mimeType") or "")
        root_name = str(root_info.get("name") or root_id)

        # If caller pointed directly at a single video file, return it cleanly.
        if (
            root_mime not in {FOLDER_MIME_TYPE, SHORTCUT_MIME_TYPE}
            and _is_video_name_or_mime(root_name, root_mime)
        ):
                asset = self._build_video_asset(
                    file_id=root_id,
                    entry=root_info,
                    parent_folder_id="",
                    relative_folder_path="",
                )
                return root_id, [asset]

        start_folder_id = root_id
        if root_mime == SHORTCUT_MIME_TYPE:
            details = root_info.get("shortcutDetails") or {}
            target_id = details.get("targetId")
            target_mime = str(details.get("targetMimeType") or "")
            if target_id and target_mime == FOLDER_MIME_TYPE:
                start_folder_id = str(target_id)
            elif target_id:
                target_info = self.get_info(str(target_id))
                target_name = str(target_info.get("name") or root_name)
                resolved_mime = str(target_info.get("mimeType") or target_mime)
                if _is_video_name_or_mime(target_name, resolved_mime):
                    asset = self._build_video_asset(
                        file_id=str(target_id),
                        entry=target_info,
                        parent_folder_id="",
                        relative_folder_path="",
                        override_name=root_name,
                    )
                    return root_id, [asset]

        assets: list[DriveVideoAsset] = []
        visited_folder_ids: set[str] = set()

        def _walk(current_folder_id: str, rel_folder_path: str, depth: int = 0) -> None:
            if depth > MAX_FOLDER_DEPTH or current_folder_id in visited_folder_ids:
                return
            visited_folder_ids.add(current_folder_id)

            for entry in self._list_folder(current_folder_id):
                if entry.get("trashed"):
                    continue

                entry_id = str(entry.get("id") or "").strip()
                if not entry_id:
                    continue
                raw_entry_name = str(entry.get("name") or entry_id)
                entry_name = raw_entry_name.strip("/")
                mime_type = str(entry.get("mimeType") or "")

                if mime_type == FOLDER_MIME_TYPE:
                    if recursive and entry_id not in visited_folder_ids:
                        safe_segment = _sanitize_drive_folder_name(raw_entry_name, fallback="folder")
                        next_rel = (
                            f"{rel_folder_path}/{safe_segment}" if rel_folder_path else safe_segment
                        )
                        _walk(entry_id, next_rel, depth + 1)
                    continue

                if mime_type == SHORTCUT_MIME_TYPE:
                    details = entry.get("shortcutDetails") or {}
                    target_id = str(details.get("targetId") or "").strip()
                    target_mime = str(details.get("targetMimeType") or "")
                    if not target_id:
                        enriched_shortcut = self.get_info(entry_id)
                        details = enriched_shortcut.get("shortcutDetails") or {}
                        target_id = str(details.get("targetId") or "").strip()
                        target_mime = str(details.get("targetMimeType") or "")
                    if not target_id:
                        continue

                    if target_mime == FOLDER_MIME_TYPE:
                        if recursive and target_id not in visited_folder_ids:
                            safe_segment = _sanitize_drive_folder_name(
                                raw_entry_name, fallback="folder"
                            )
                            next_rel = (
                                f"{rel_folder_path}/{safe_segment}"
                                if rel_folder_path
                                else safe_segment
                            )
                            _walk(target_id, next_rel, depth + 1)
                        continue

                    if _is_video_name_or_mime(entry_name, target_mime):
                        target_info = self.get_info(target_id)
                        resolved_name = entry_name
                        if (
                            Path(resolved_name).suffix.lower() not in VIDEO_EXTENSIONS
                            and target_info.get("name")
                        ):
                            resolved_name = str(target_info["name"])
                        assets.append(
                            self._build_video_asset(
                                file_id=target_id,
                                entry=target_info,
                                parent_folder_id=current_folder_id,
                                relative_folder_path=rel_folder_path,
                                override_name=resolved_name,
                            )
                        )
                    continue

                if _is_video_name_or_mime(entry_name, mime_type):
                    assets.append(
                        self._build_video_asset(
                            file_id=entry_id,
                            entry=entry,
                            parent_folder_id=current_folder_id,
                            relative_folder_path=rel_folder_path,
                        )
                    )

        _walk(start_folder_id, "")
        assets.sort(key=lambda item: item.relative_display_path)
        return root_id, assets

    def download_file(self, file_id: str, dest_path: Path) -> Path:
        """Download a Drive file to `dest_path` atomically via a temporary sibling file."""
        file_id = _validate_id(file_id)
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.part"

        try:
            proc = self._run(
                ["readonly", "download", file_id, "--out", str(tmp_path)],
                timeout=self.transfer_timeout_sec,
            )
            self._raise_for_failure(
                proc,
                action=f"readonly download {file_id}",
                file_id=file_id,
            )
            if not tmp_path.exists():
                raise DriveAccessError(
                    f"gdrive readonly download {file_id} exited 0 but did not create {tmp_path}."
                )
            if tmp_path.stat().st_size == 0:
                raise DriveAccessError(
                    f"gdrive readonly download {file_id} produced an empty 0-byte file."
                )
            os.replace(tmp_path, dest)
            return dest
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _extract_id(payload: Any, *, context: str) -> str:
        if isinstance(payload, dict):
            if payload.get("id"):
                return str(payload["id"])
            nested = payload.get("file")
            if isinstance(nested, dict) and nested.get("id"):
                return str(nested["id"])
        raise DriveAccessError(f"gdrive {context} did not return a valid 'id' in JSON output.")

    def _mkdir(self, name: str, parent_folder_id: str) -> str:
        parent_folder_id = _validate_id(parent_folder_id)
        safe_name = _sanitize_drive_folder_name(name, fallback="bundle")
        proc = self._run(
            ["mutate", "mkdir", safe_name, "--parent", parent_folder_id, "--json"],
            timeout=self.metadata_timeout_sec,
        )
        self._raise_for_failure(
            proc,
            action=f"mutate mkdir {safe_name}",
            file_id=parent_folder_id,
        )
        data = self._parse_json(proc.stdout, context=f"mutate mkdir {safe_name}")
        return self._extract_id(data, context=f"mutate mkdir {safe_name}")

    def _upload_file(self, local_path: Path, parent_folder_id: str) -> str:
        parent_folder_id = _validate_id(parent_folder_id)
        resolved_local = local_path.resolve()
        proc = self._run(
            ["mutate", "upload", str(resolved_local), "--parent", parent_folder_id, "--json"],
            timeout=self.transfer_timeout_sec,
        )
        self._raise_for_failure(
            proc,
            action=f"mutate upload {local_path.name}",
            file_id=parent_folder_id,
        )
        data = self._parse_json(proc.stdout, context=f"mutate upload {local_path.name}")
        return self._extract_id(data, context=f"mutate upload {local_path.name}")

    def upload_run_bundle(self, run_dir: Path, parent_folder_id: str) -> dict[str, str]:
        """Upload a run directory and its nested subfolders (`clips`, `stems`, etc.) to Drive."""
        root = Path(run_dir)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
        root_resolved = root.resolve()

        parent_id = parse_drive_id(parent_folder_id)
        remote_root_id = self._mkdir(root.name, parent_id)
        remote_folders: dict[str, str] = {"": remote_root_id}

        def _ensure_remote_dir(rel_dir: str) -> str:
            if rel_dir in remote_folders:
                return remote_folders[rel_dir]
            parts = rel_dir.split("/")
            current_key = ""
            current_parent = remote_root_id
            for part in parts:
                next_key = f"{current_key}/{part}" if current_key else part
                if next_key not in remote_folders:
                    remote_folders[next_key] = self._mkdir(part, current_parent)
                current_key = next_key
                current_parent = remote_folders[next_key]
            return current_parent

        uploaded: dict[str, str] = {}
        files: list[Path] = []
        for path in root.rglob("*"):
            if path.is_symlink():
                continue
            if not path.is_file():
                continue
            if not path.resolve().is_relative_to(root_resolved):
                continue
            files.append(path)
        files.sort(key=lambda p: p.relative_to(root).as_posix())
        for file_path in files:
            rel_posix = file_path.relative_to(root).as_posix()
            rel_parent_path = file_path.parent.relative_to(root)
            rel_parent = "" if rel_parent_path == Path(".") else rel_parent_path.as_posix()
            target_folder_id = _ensure_remote_dir(rel_parent)
            uploaded[rel_posix] = self._upload_file(file_path, target_folder_id)

        return uploaded


def _drivefs_id(folder: Path) -> str | None:
    """Read the exact Drive for desktop item ID on macOS, never match by folder name."""
    try:
        result = subprocess.run(
            ["/usr/bin/xattr", "-p", "com.google.drivefs.item-id#S", str(folder)],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (
        result.stdout.decode("ascii", errors="replace").strip() if result.returncode == 0 else None
    )


def discover_local_videos(local_dir: Path, recursive: bool = True) -> list[DriveVideoAsset]:
    """Scan a local directory for video files and wrap them as `DriveVideoAsset` entries."""
    root = Path(local_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Local video directory does not exist: {local_dir}")

    candidates = root.rglob("*") if recursive else root.iterdir()
    assets: list[DriveVideoAsset] = []

    for path in candidates:
        if path.is_symlink():
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            continue
        rel = resolved.relative_to(root)
        rel_folder = "" if rel.parent == Path(".") else rel.parent.as_posix()
        stat = resolved.stat()
        sha_prefix = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
        modified_time = datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat()

        assets.append(
            DriveVideoAsset(
                file_id=f"local_{sha_prefix}",
                name=resolved.name,
                mime_type=_guess_video_mime(resolved.name),
                size_bytes=stat.st_size,
                md5_checksum=None,
                modified_time=modified_time,
                parent_folder_id=str(resolved.parent),
                relative_folder_path=rel_folder,
                local_source_path=str(resolved),
            )
        )

    assets.sort(key=lambda item: item.relative_display_path)
    return assets
