"""Media, Drive asset, FFprobe, and Gemini Files API lease models."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, Field


class DriveVideoAsset(BaseModel):
    """Metadata for a single video discovered in Google Drive or a local folder."""

    file_id: str
    name: str
    mime_type: str = "video/mp4"
    size_bytes: int = 0
    md5_checksum: str | None = None
    modified_time: str | None = None
    parent_folder_id: str = ""
    relative_folder_path: str = ""
    relative_display_path: str = ""
    fingerprint: str = ""
    local_source_path: str | None = None

    @classmethod
    def compute_fingerprint(
        cls,
        file_id: str,
        md5_checksum: str | None,
        size_bytes: int,
        modified_time: str | None,
    ) -> str:
        raw = f"{file_id}|{md5_checksum or ''}|{size_bytes}|{modified_time or ''}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def model_post_init(self, __context: object) -> None:
        if not self.relative_display_path:
            folder = self.relative_folder_path.strip("/\\")
            self.relative_display_path = f"{folder}/{self.name}" if folder else self.name
        if not self.fingerprint:
            self.fingerprint = self.compute_fingerprint(
                self.file_id,
                self.md5_checksum,
                self.size_bytes,
                self.modified_time,
            )


class AudioStreamMeta(BaseModel):
    """Information about a single audio track inside a source video."""

    stream_index: int
    audio_track_order: int
    codec_name: str = "unknown"
    channels: int = 2
    sample_rate: int = 48000
    title_or_tag: str | None = None


class VideoProbeMeta(BaseModel):
    """FFprobe metadata for a local video file."""

    duration_sec: float = Field(ge=0.0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    fps: float = Field(ge=0.0)
    video_codec: str = "unknown"
    size_bytes: int = Field(ge=0)
    bit_rate: int = Field(default=0, ge=0)
    audio_streams: list[AudioStreamMeta] = Field(default_factory=list)


class CachedMediaEntry(BaseModel):
    """Resolved local raw master and analysis proxy paths for an asset."""

    asset: DriveVideoAsset
    raw_local_path: Path
    proxy_local_path: Path
    probe: VideoProbeMeta


class GeminiFileLease(BaseModel):
    """Cached Gemini Files API upload handle with a 47h safety expiry (48h server TTL)."""

    fingerprint: str
    file_name: str
    file_uri: str
    mime_type: str = "video/mp4"
    uploaded_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at_utc: datetime = Field(
        default_factory=lambda: datetime.now(UTC) + timedelta(hours=47)
    )

    def is_valid(self, now: datetime | None = None) -> bool:
        check_time = now or datetime.now(UTC)
        expires = self.expires_at_utc
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
        if check_time.tzinfo is None:
            check_time = check_time.replace(tzinfo=UTC)
        return check_time < expires
