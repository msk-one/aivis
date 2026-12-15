"""Layer 2 scenario selection, precision trim, and Astra 6.3 / Fable 5.2 catalog models."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from aivis.models.index import WatchIntegrityCertificate


class FocalRegion9x16(BaseModel):
    """Normalized vertical reframing metadata for 9:16 TikTok/Shorts/Reels composition."""

    center_x_norm: float = Field(default=0.5, ge=0.0, le=1.0)
    center_y_norm: float = Field(default=0.5, ge=0.0, le=1.0)
    recommended_crop_width_norm: float = Field(default=0.3164, gt=0.0, le=1.0)
    has_facecam: bool = False
    facecam_box_norm: list[float] | None = Field(
        default=None,
        description="Optional [x1, y1, x2, y2] normalized bounding box for streamer facecam.",
    )
    critical_hud_notes: str = ""
    reframing_advice: str = ""


class TranscriptSegment(BaseModel):
    """Spoken dialogue or salient vocal reaction timed relative to clip start."""

    start_in_clip_sec: float = Field(ge=0.0)
    end_in_clip_sec: float = Field(ge=0.0)
    speaker_or_source: str = "player"
    text: str
    tone_or_emotion: str = "neutral"


class AudioStemExport(BaseModel):
    """Metadata for an audio track embedded in the clip and optional standalone stem file."""

    track_order: int = Field(ge=0)
    inferred_role: str = "mixed_or_primary"
    codec: str = "aac"
    channels: int = 2
    stem_relpath: str | None = None


class CalibratedClipScores(BaseModel):
    """Calibrated 0-100 rubric scores from gemini-decision-1."""

    composite_score: float = Field(ge=0.0, le=100.0)
    scenario_relevance: float = Field(ge=0.0, le=100.0)
    virality_potential: float = Field(ge=0.0, le=100.0)
    hook_strength_first_2s: float = Field(ge=0.0, le=100.0)
    visual_clarity: float = Field(ge=0.0, le=100.0)
    audio_reaction_energy: float = Field(ge=0.0, le=100.0)
    mean_confidence: float = Field(ge=0.0, le=1.0)


class ShortlistedCandidate(BaseModel):
    """Initial candidate interval proposed by gemini-4-carbon across the folder."""

    file_id: str
    approx_start_sec: float = Field(ge=0.0)
    approx_end_sec: float = Field(ge=0.0)
    initial_rationale: str
    expected_hook_tags: list[str] = Field(default_factory=list)


class CandidateShortlistResponse(BaseModel):
    """Structured response for Pass 2A folder-wide scenario candidate discovery."""

    candidates: list[ShortlistedCandidate] = Field(default_factory=list)


class RefinedClipAnalysis(BaseModel):
    """Structured response for Pass 2B 6-FPS high-resolution precision trim by gemini-4-carbon."""

    reject_clip: bool = Field(
        default=False,
        description="True if high-FPS inspection reveals pause menus, glitches, stutters, or weak payoff.",
    )
    rejection_reason: str | None = None
    action_start_sec: float = Field(
        description="Exact absolute source second where the action/hook cleanly begins."
    )
    peak_sec: float = Field(
        description="Exact absolute source second of the climax impact/punchline frame."
    )
    action_end_sec: float = Field(
        description="Exact absolute source second where payoff and vocal reaction cleanly finish."
    )
    headline: str
    visual_description: str
    scenario_fit_rationale: str
    editorial_hook_tags: list[str] = Field(default_factory=list)
    pacing_curve: str = "build_to_explosion"
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    notable_sound_cues: list[str] = Field(default_factory=list)
    game_title: str = "Unknown Game"
    map_or_zone: str = "unknown"
    loadout_or_character: str = "unknown"
    visual_tone: str = "dynamic"
    focal_region_9x16: FocalRegion9x16 = Field(default_factory=FocalRegion9x16)


class CatalogClip(BaseModel):
    """Final ranked, cut, and documented clip record for GPT Astra 6.3 / Fable 5.2."""

    clip_id: str
    rank: int = Field(ge=1)
    source_file_id: str
    source_filename: str
    source_subfolder: str = ""
    source_relative_path: str
    detected_game_title: str = "Unknown Game"
    clip_relpath: str

    # Source master coordinates
    source_cut_start_sec: float
    source_action_start_sec: float
    source_peak_sec: float
    source_action_end_sec: float
    source_cut_end_sec: float

    # Clip-local coordinates (for frame-accurate transitions & beat sync)
    clip_duration_sec: float
    handle_pre_sec: float
    handle_post_sec: float
    in_clip_action_start_sec: float
    in_clip_peak_sec: float
    in_clip_action_end_sec: float

    # Editorial intelligence
    headline: str
    visual_description: str
    scenario_fit_rationale: str
    editorial_hook_tags: list[str] = Field(default_factory=list)
    pacing_curve: str = "build_to_explosion"
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    notable_sound_cues: list[str] = Field(default_factory=list)
    continuity_tags: dict[str, str] = Field(default_factory=dict)
    focal_region_9x16: FocalRegion9x16 = Field(default_factory=FocalRegion9x16)
    audio_tracks: list[AudioStemExport] = Field(default_factory=list)
    scores: CalibratedClipScores
    source_verified_complete: bool = True


class ClipCatalogManifest(BaseModel):
    """Top-level manifest.json contract handed off to GPT Astra 6.3 / Fable 5.2."""

    schema_version: str = "1.0.0"
    run_id: str
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    drive_root_folder_id: str
    scenario_prompt: str
    deep_scan_used: bool = False
    total_source_videos: int = Field(ge=0)
    all_videos_verified_100_percent: bool = False
    source_certificates: list[WatchIntegrityCertificate] = Field(default_factory=list)
    clips: list[CatalogClip] = Field(default_factory=list)
