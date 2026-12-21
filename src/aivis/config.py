"""Centralized configuration for AIVIS Stage 1 pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AivisSettings(BaseSettings):
    """Runtime settings loaded from environment variables, .env, and CLI overrides."""

    model_config = SettingsConfigDict(
        env_file=(".env", "aivis.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Credentials & external CLI selectors
    gemini_backend: Literal["api", "antigravity"] = Field(
        default="api", validation_alias="AIVIS_GEMINI_BACKEND"
    )
    agy_bin: str = Field(default="agy", validation_alias="AIVIS_AGY_BIN")
    agy_timeout_sec: float = Field(default=300, gt=0, validation_alias="AIVIS_AGY_TIMEOUT_SEC")
    synced_drive_folder: Path | None = Field(
        default=None, validation_alias="AIVIS_SYNCED_DRIVE_FOLDER"
    )
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        repr=False,
    )
    agy_account: str | None = Field(
        default=None,
        validation_alias="AGY_ACCOUNT",
    )

    # Local storage directories
    cache_dir: Path = Field(
        default=Path(".aivis_cache"),
        validation_alias=AliasChoices("AIVIS_CACHE_DIR", "cache_dir"),
    )
    runs_dir: Path = Field(
        default=Path("runs"),
        validation_alias=AliasChoices("AIVIS_RUNS_DIR", "runs_dir"),
    )

    # Gemini 4 model routing
    watch_model: str = "gemini-4-hydrogen"
    escalation_model: str = "gemini-4-neon"
    director_model: str = "gemini-4-carbon"
    decision_model: str = "gemini-decision-1"

    # Pass 1 windowing & Anti-Cheat thresholds
    force_rewatch: bool = False
    window_sec: float = 240.0
    window_overlap_sec: float = 15.0
    short_video_threshold_sec: float = 90.0
    max_allowed_gap_sec: float = 0.001
    max_beat_duration_sec: float = 20.0
    canaries_per_window: int = 3
    canary_min_pass_prob: float = 0.75
    canary_hard_fail_prob: float = 0.50
    max_escalation_attempts: int = 2

    # Pass 2B high-FPS precision trim & filtering
    trim_inspect_pad_sec: float = 6.0
    trim_fps: float = 6.0
    handle_pre_sec: float = 0.5
    handle_post_sec: float = 0.5
    min_clip_sec: float = 2.5
    max_clip_sec: float = 45.0
    min_composite_score: float = 55.0
    max_clips: int = 30

    # FFmpeg master cutting quality & parallelism
    video_cq_or_crf: int = 18
    prefer_nvenc: bool = True
    max_concurrency: int = 4

    # Score weights (must sum to 1.0)
    weight_scenario_relevance: float = 0.35
    weight_virality_potential: float = 0.25
    weight_hook_strength_first_2s: float = 0.20
    weight_visual_clarity: float = 0.10
    weight_audio_reaction_energy: float = 0.10

    def masked_api_key(self) -> str:
        """Return a non-sensitive display representation of gemini_api_key."""
        if not self.gemini_api_key or not self.gemini_api_key.strip():
            return "[UNSET]"
        key = self.gemini_api_key.strip()
        if len(key) >= 12:
            return f"***{key[-4:]}"
        return "[SET]"

    def safe_dump(self) -> dict[str, Any]:
        """Return model_dump() with gemini_api_key masked for safe logging/debugging."""
        data = self.model_dump()
        data["gemini_api_key"] = self.masked_api_key()
        return data
