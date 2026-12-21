"""Layer 1 exhaustive watch & anti-cheat verification models."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from aivis.models.media import DriveVideoAsset, VideoProbeMeta


class VisualProofAnchor(BaseModel):
    """Falsifiable visual observation grounded at a specific timestamp."""

    offset_sec: float = Field(
        description="Exact second offset from the start of the full source video."
    )
    hud_or_onscreen_text: str = Field(
        description=(
            "Concrete readable HUD value, timer, health/ammo counter, score, killfeed text, "
            "or 'none' if HUDless."
        )
    )
    visible_entities_and_gear: str = Field(
        description="Specific weapon/item held, player character/vehicle, enemies, or salient objects."
    )
    environment_and_lighting: str = Field(
        description="Distinct visual location, map/room geometry, and dominant lighting/color cues."
    )


class MicroBeat(BaseModel):
    """Contiguous 10-15s gameplay segment with mandatory grounded proof anchor."""

    start_sec: float = Field(description="Absolute start second in the full source video.")
    end_sec: float = Field(description="Absolute end second in the full source video.")
    is_active_gameplay: bool = Field(
        description="False for pause menus, loading screens, idle lobbies, or black frames."
    )
    is_tool_interaction: bool = Field(
        default=False,
        description="A visible in-game editing or building action, including tool and piece selection.",
    )
    summary: str = Field(description="Concise factual description of what happens in this beat.")
    event_tags: list[str] = Field(
        default_factory=list,
        description=(
            "Tags such as clutch, multi_kill, skill_shot, funny_fail, physics_glitch, "
            "close_call, boss_mechanic, jumpscare, rare_loot, big_reaction, tactical_setup, "
            "cinematic_moment, dialogue_banter, routine_traversal, menu_or_loading, technical_defect."
        ),
    )
    action_intensity: int = Field(ge=0, le=10, description="Visual/gameplay intensity from 0 to 10.")
    audio_reaction_intensity: int = Field(
        ge=0, le=10, description="Voice/reaction/SFX energy from 0 to 10."
    )
    speech_or_sfx_note: str = Field(
        default="", description="Key spoken line, vocal reaction, or standout sound effect."
    )
    quality_warning: str | None = Field(
        default=None,
        description="Optional defect note: stutter, screen tear, popup overlay, or mic clipping.",
    )
    proof_anchor: VisualProofAnchor


class WindowWatchResponse(BaseModel):
    """Structured output schema returned by Gemini 4 for a single static video window."""

    detected_game_title: str = Field(
        description="Best-effort game title observed in this window (or 'Unknown Game')."
    )
    window_summary: str = Field(description="Short summary of events across the full window.")
    beats: list[MicroBeat] = Field(
        description="Exhaustive contiguous list of micro-beats covering the entire window without gaps."
    )


class CanaryCheckResult(BaseModel):
    """Result of one blind FFmpeg canary-frame verification check via gemini-decision-1."""

    timestamp_sec: float
    stratum: str = Field(description="One of: early_mid, deep_middle, late_quiet.")
    claimed_anchor: VisualProofAnchor
    match_probability: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    passed: bool


class WindowAuditRecord(BaseModel):
    """Audit record for a single watch attempt on a video time window."""

    window_start_sec: float
    window_end_sec: float
    attempt: int = 0
    model_used: str
    fps_used: float
    resolution_used: str
    gate_a_passed: bool
    gate_a_issues: list[str] = Field(default_factory=list)
    canary_results: list[CanaryCheckResult] = Field(default_factory=list)
    gate_b_passed: bool
    overall_passed: bool


class WatchIntegrityCertificate(BaseModel):
    """Per-file verification certificate proving non-cheating full-video inspection."""

    file_id: str
    relative_display_path: str
    duration_sec: float
    covered_ratio: float = Field(ge=0.0, le=1.0)
    max_internal_gap_sec: float = Field(ge=0.0)
    total_windows_audited: int = Field(ge=0)
    escalated_windows_count: int = Field(ge=0)
    total_canaries_checked: int = Field(ge=0)
    canaries_passed: int = Field(ge=0)
    mean_canary_match_prob: float = Field(ge=0.0, le=1.0)
    verified_complete: bool
    window_audits: list[WindowAuditRecord] = Field(default_factory=list)


class BaseVideoIndex(BaseModel):
    """Cached Layer 1 verified timeline index for a single source video."""

    schema_version: str = "1.0.0"
    indexed_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    deep_scan_scenario_hash: str | None = None
    asset: DriveVideoAsset
    probe: VideoProbeMeta
    detected_game_title: str = "Unknown Game"
    overall_summary: str = ""
    beats: list[MicroBeat] = Field(default_factory=list)
    certificate: WatchIntegrityCertificate
