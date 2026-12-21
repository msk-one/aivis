"""Unit and integration tests for selector, exporter, orchestrator, and Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from aivis.cli import app
from aivis.config import AivisSettings
from aivis.drive import DriveAccessError
from aivis.models.catalog import (
    AudioStemExport,
    CalibratedClipScores,
    CandidateShortlistResponse,
    ClipCatalogManifest,
    FocalRegion9x16,
    RefinedClipAnalysis,
    ShortlistedCandidate,
    TranscriptSegment,
)
from aivis.models.index import (
    BaseVideoIndex,
    CanaryCheckResult,
    MicroBeat,
    VisualProofAnchor,
    WatchIntegrityCertificate,
    WindowAuditRecord,
)
from aivis.models.media import (
    AudioStreamMeta,
    CachedMediaEntry,
    DriveVideoAsset,
    GeminiFileLease,
    VideoProbeMeta,
)
from aivis.pipeline.exporter import export_run_bundle, render_index_markdown, slugify
from aivis.pipeline.orchestrator import (
    MissingApiKeyError,
    resolve_scenario_text,
    run_full_pipeline,
    run_index_pipeline,
)
from aivis.pipeline.selector import (
    SelectedClipPlan,
    deduplicate_and_rank_plans,
    refine_candidate_high_fps,
    select_and_score_clips,
    shortlist_candidates,
)

runner = CliRunner()


# ---------------------------------------------------------------------------
# Test Helpers & Factories
# ---------------------------------------------------------------------------


def _make_asset(
    file_id: str = "vid_001",
    name: str = "match_01.mp4",
    subfolder: str = "day1/ranked",
    local_path: Path | None = None,
) -> DriveVideoAsset:
    return DriveVideoAsset(
        file_id=file_id,
        name=name,
        size_bytes=12_345_678,
        relative_folder_path=subfolder,
        local_source_path=str(local_path) if local_path else None,
    )


def _make_probe(duration_sec: float = 120.0, multitrack: bool = False) -> VideoProbeMeta:
    streams = [
        AudioStreamMeta(
            stream_index=1,
            audio_track_order=0,
            codec_name="aac",
            channels=2,
            sample_rate=48000,
            title_or_tag="Game Audio",
        )
    ]
    if multitrack:
        streams.append(
            AudioStreamMeta(
                stream_index=2,
                audio_track_order=1,
                codec_name="aac",
                channels=1,
                sample_rate=48000,
                title_or_tag="Streamer Mic",
            )
        )
    return VideoProbeMeta(
        duration_sec=duration_sec,
        width=1920,
        height=1080,
        fps=60.0,
        video_codec="h264",
        size_bytes=12_345_678,
        bit_rate=8_000_000,
        audio_streams=streams,
    )


def _make_index(
    file_id: str = "vid_001",
    name: str = "match_01.mp4",
    subfolder: str = "day1/ranked",
    game: str = "Valorant",
    duration_sec: float = 120.0,
    multitrack: bool = False,
    verified_complete: bool = True,
    local_path: Path | None = None,
) -> tuple[BaseVideoIndex, CachedMediaEntry, GeminiFileLease]:
    asset = _make_asset(file_id=file_id, name=name, subfolder=subfolder, local_path=local_path)
    probe = _make_probe(duration_sec=duration_sec, multitrack=multitrack)
    anchor_menu = VisualProofAnchor(
        offset_sec=5.0,
        hud_or_onscreen_text="MAIN MENU - PLAY",
        visible_entities_and_gear="lobby screen",
        environment_and_lighting="dark blue UI menu",
    )
    anchor_clutch = VisualProofAnchor(
        offset_sec=45.0,
        hud_or_onscreen_text="HP 12 | AMMO 4/12 | 1v3",
        visible_entities_and_gear="Jett holding Vandal on A site",
        environment_and_lighting="Ascent bright afternoon courtyard",
    )
    beats = [
        MicroBeat(
            start_sec=0.0,
            end_sec=15.0,
            is_active_gameplay=False,
            summary="Waiting in lobby menu before queue pops.",
            event_tags=["menu_or_loading"],
            action_intensity=0,
            audio_reaction_intensity=1,
            speech_or_sfx_note="",
            proof_anchor=anchor_menu,
        ),
        MicroBeat(
            start_sec=35.0,
            end_sec=55.0,
            is_active_gameplay=True,
            summary="Insane 1v3 clutch ace with three instant headshots.",
            event_tags=["clutch", "multi_kill"],
            action_intensity=9,
            audio_reaction_intensity=10,
            speech_or_sfx_note="NO WAY! I JUST HIT THAT!",
            proof_anchor=anchor_clutch,
        ),
    ]
    # Fill the quiet intervals too, so verified fixtures cover the full source.
    for start, end in [(15, 35), (55, duration_sec)]:
        while start < end:
            stop = min(start + 15, end)
            beats.append(
                beats[0].model_copy(
                    update={
                        "start_sec": start,
                        "end_sec": stop,
                        "proof_anchor": anchor_menu.model_copy(
                            update={"offset_sec": (start + stop) / 2}
                        ),
                    }
                )
            )
            start = stop
    beats.sort(key=lambda beat: beat.start_sec)
    canary = CanaryCheckResult(
        timestamp_sec=45.0,
        stratum="early_mid",
        claimed_anchor=anchor_clutch,
        match_probability=0.96,
        confidence=0.94,
        passed=True,
    )
    window_audit = WindowAuditRecord(
        window_start_sec=0.0,
        window_end_sec=duration_sec,
        attempt=0,
        model_used="gemini-4-hydrogen",
        fps_used=1.0,
        resolution_used="low",
        gate_a_passed=True,
        canary_results=[canary],
        gate_b_passed=True,
        overall_passed=verified_complete,
    )
    cert = WatchIntegrityCertificate(
        file_id=file_id,
        relative_display_path=asset.relative_display_path,
        duration_sec=duration_sec,
        covered_ratio=1.0,
        max_internal_gap_sec=0,
        total_windows_audited=1,
        escalated_windows_count=0,
        total_canaries_checked=3,
        canaries_passed=3,
        mean_canary_match_prob=0.95,
        verified_complete=verified_complete,
        window_audits=[window_audit],
    )
    index = BaseVideoIndex(
        asset=asset,
        probe=probe,
        detected_game_title=game,
        overall_summary="High-energy ranked match featuring a 1v3 clutch.",
        beats=beats,
        certificate=cert,
    )
    raw_p = local_path or Path(f"/fake/raw/{file_id}.mp4")
    media = CachedMediaEntry(
        asset=asset,
        raw_local_path=raw_p,
        proxy_local_path=Path(f"/fake/proxies/{asset.fingerprint}_720p30.mp4"),
        probe=probe,
    )
    lease = GeminiFileLease(
        fingerprint=asset.fingerprint,
        file_name=f"files/{asset.fingerprint}",
        file_uri=f"https://generativelanguage.googleapis.com/v1/files/{asset.fingerprint}",
        mime_type="video/mp4",
    )
    return index, media, lease


def _make_refined(
    *,
    action_start: float = 40.0,
    peak: float = 47.5,
    action_end: float = 52.0,
    headline: str = "1v3 Jett Vandal Headshot Clutch!",
    reject_clip: bool = False,
    game_title: str = "Valorant",
) -> RefinedClipAnalysis:
    return RefinedClipAnalysis(
        reject_clip=reject_clip,
        rejection_reason="Pause menu detected" if reject_clip else None,
        action_start_sec=action_start,
        peak_sec=peak,
        action_end_sec=action_end,
        headline=headline,
        visual_description="Player dashes onto Ascent A site and lands three crisp one-taps.",
        scenario_fit_rationale="Directly fulfills the high-tension clutch headshot brief.",
        editorial_hook_tags=["clutch", "headshot", "scream_reaction"],
        pacing_curve="build_to_explosion",
        transcript=[
            TranscriptSegment(
                start_in_clip_sec=1.2,
                end_in_clip_sec=3.8,
                speaker_or_source="streamer",
                text="Wait, they're all pushing A!",
                tone_or_emotion="tense",
            ),
            TranscriptSegment(
                start_in_clip_sec=7.5,
                end_in_clip_sec=10.0,
                speaker_or_source="streamer",
                text="NO WAY! CLIP THAT!",
                tone_or_emotion="ecstatic",
            ),
        ],
        notable_sound_cues=["Vandal triple headshot dink", "Spike defuse chime"],
        game_title=game_title,
        map_or_zone="Ascent - Site A",
        loadout_or_character="Jett / Vandal",
        visual_tone="high_contrast_competitive",
        focal_region_9x16=FocalRegion9x16(
            center_x_norm=0.52,
            center_y_norm=0.48,
            recommended_crop_width_norm=0.3164,
            has_facecam=True,
            facecam_box_norm=[0.02, 0.72, 0.22, 0.96],
            critical_hud_notes="Killfeed top-right; HP bottom-center",
            reframing_advice="Track crosshair center; stack facecam in upper 30% split.",
        ),
    )


def _make_scores(
    composite: float = 88.5,
    scenario_rel: float = 92.0,
    virality: float = 87.0,
    hook_2s: float = 85.0,
    clarity: float = 90.0,
    audio: float = 88.0,
    confidence: float = 0.93,
) -> CalibratedClipScores:
    return CalibratedClipScores(
        composite_score=composite,
        scenario_relevance=scenario_rel,
        virality_potential=virality,
        hook_strength_first_2s=hook_2s,
        visual_clarity=clarity,
        audio_reaction_energy=audio,
        mean_confidence=confidence,
    )


class FakeGateway:
    """In-memory mock conforming to GeminiGatewayProtocol."""

    def __init__(
        self,
        shortlist_response: CandidateShortlistResponse | None = None,
        refined_by_call: list[RefinedClipAnalysis] | None = None,
        scores_by_call: list[CalibratedClipScores] | None = None,
    ) -> None:
        self.shortlist_response = shortlist_response or CandidateShortlistResponse()
        self.refined_queue = list(refined_by_call or [])
        self.scores_queue = list(scores_by_call or [])
        self.text_calls: list[dict[str, Any]] = []
        self.window_calls: list[dict[str, Any]] = []
        self.score_calls: list[dict[str, Any]] = []
        self.upload_calls: list[dict[str, Any]] = []

    def ensure_file_uploaded(
        self, media_path: Path, fingerprint: str, cache: Any
    ) -> GeminiFileLease:
        self.upload_calls.append({"media_path": media_path, "fingerprint": fingerprint})
        lease = GeminiFileLease(
            fingerprint=fingerprint,
            file_name=f"files/{fingerprint}",
            file_uri=f"https://generativelanguage.googleapis.com/v1/files/{fingerprint}",
        )
        if cache is not None and hasattr(cache, "save_file_lease"):
            cache.save_file_lease(lease)
        return lease

    def generate_structured_text(
        self,
        model: str,
        prompt: str,
        schema_cls: type[Any],
        thinking_level: str = "high",
    ) -> Any:
        self.text_calls.append(
            {
                "model": model,
                "prompt": prompt,
                "schema_cls": schema_cls,
                "thinking_level": thinking_level,
            }
        )
        return self.shortlist_response

    def analyze_video_window(
        self,
        file_uri: str,
        mime_type: str,
        start_sec: float,
        end_sec: float,
        fps: float,
        resolution: str,
        model: str,
        prompt: str,
        schema_cls: type[Any],
        thinking_level: str = "high",
        use_background: bool = True,
    ) -> Any:
        self.window_calls.append(
            {
                "file_uri": file_uri,
                "mime_type": mime_type,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "fps": fps,
                "resolution": resolution,
                "model": model,
                "prompt": prompt,
                "schema_cls": schema_cls,
                "thinking_level": thinking_level,
            }
        )
        if self.refined_queue:
            return self.refined_queue.pop(0)
        return _make_refined()

    def verify_canary_frame(
        self,
        jpeg_bytes: bytes,
        timestamp_sec: float,
        anchor: VisualProofAnchor,
        detected_game: str,
    ) -> tuple[float, float]:
        return 0.96, 0.95

    def score_candidate_clip(
        self,
        file_uri: str,
        mime_type: str,
        start_sec: float,
        end_sec: float,
        scenario_prompt: str,
        clip_summary: str,
    ) -> CalibratedClipScores:
        self.score_calls.append(
            {
                "file_uri": file_uri,
                "mime_type": mime_type,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "scenario_prompt": scenario_prompt,
                "clip_summary": clip_summary,
            }
        )
        if self.scores_queue:
            return self.scores_queue.pop(0)
        return _make_scores()

    def ping(self) -> tuple[bool, str]:
        return True, "OK"


# ---------------------------------------------------------------------------
# 1. Selector Tests
# ---------------------------------------------------------------------------


def test_shortlist_candidates_builds_compact_prompt_and_filters_invalid() -> None:
    settings = AivisSettings()
    idx1, _, _ = _make_index(file_id="vid_001", duration_sec=120.0)
    gateway = FakeGateway(
        shortlist_response=CandidateShortlistResponse(
            candidates=[
                # Valid
                ShortlistedCandidate(
                    file_id="vid_001",
                    approx_start_sec=38.0,
                    approx_end_sec=54.0,
                    initial_rationale="1v3 clutch",
                    expected_hook_tags=["clutch"],
                ),
                # Unknown file_id -> dropped
                ShortlistedCandidate(
                    file_id="unknown_999",
                    approx_start_sec=10.0,
                    approx_end_sec=20.0,
                    initial_rationale="Hallucinated file",
                ),
                # Inverted interval -> dropped
                ShortlistedCandidate(
                    file_id="vid_001",
                    approx_start_sec=60.0,
                    approx_end_sec=50.0,
                    initial_rationale="Invalid inverted range",
                ),
                # Starts beyond video duration -> dropped
                ShortlistedCandidate(
                    file_id="vid_001",
                    approx_start_sec=125.0,
                    approx_end_sec=135.0,
                    initial_rationale="Past EOF",
                ),
                # Slight overshoot of end -> clamped cleanly to duration
                ShortlistedCandidate(
                    file_id="vid_001",
                    approx_start_sec=110.0,
                    approx_end_sec=130.0,
                    initial_rationale="End-of-VOD moment",
                ),
            ]
        )
    )

    result = shortlist_candidates([idx1], "Best 1v3 clutches", gateway, settings)

    assert len(result) == 2
    assert result[0].file_id == "vid_001"
    assert result[0].approx_start_sec == 38.0
    assert result[0].approx_end_sec == 54.0
    assert result[1].approx_end_sec == 120.0

    # Verify model, schema, thinking_level, and prompt content
    assert len(gateway.text_calls) == 1
    call = gateway.text_calls[0]
    assert call["model"] == settings.director_model
    assert call["schema_cls"] is CandidateShortlistResponse
    assert call["thinking_level"] == "high"
    prompt_text = call["prompt"]
    assert "vid_001" in prompt_text
    assert "day1/ranked/match_01.mp4" in prompt_text
    assert "Valorant" in prompt_text
    assert "120.00s" in prompt_text
    assert "Insane 1v3 clutch ace" in prompt_text
    assert "NO WAY! I JUST HIT THAT!" in prompt_text
    # Non-active gameplay beat (menu) must be excluded from prompt
    assert "Waiting in lobby menu" not in prompt_text


def test_build_actions_survive_the_inactive_menu_filter() -> None:
    idx, _, _ = _make_index()
    idx.beats[0].is_tool_interaction = True
    idx.beats[0].summary = "The player picks Bonfire under Lights"
    gateway = FakeGateway()
    shortlist_candidates([idx], "Show building controls", gateway, AivisSettings())
    prompt = gateway.text_calls[0]["prompt"]
    assert "picks Bonfire" in prompt
    assert "Waiting in lobby menu" not in prompt


def test_shortlist_reserves_space_for_short_recordings_and_ignores_idle_video() -> None:
    long, short, menu, idle = [
        _make_index(file_id=key)[0] for key in ("long", "short", "menu", "idle")
    ]
    for beat in long.beats:
        beat.is_active_gameplay = True
    for index in (idle, menu):
        for beat in index.beats:
            beat.is_active_gameplay = False
    menu.beats[0].is_tool_interaction = True
    # Each call returns too many proposals, including IDs from other recordings.
    gateway = FakeGateway(
        shortlist_response=CandidateShortlistResponse(
            candidates=[
                ShortlistedCandidate(
                    file_id=key,
                    approx_start_sec=start,
                    approx_end_sec=start + 4,
                    initial_rationale="Place a wall",
                )
                for key in ("long", "short", "menu", "idle")
                for start in (1, 6, 11, 16)
            ]
        )
    )
    picks = shortlist_candidates(
        [long, idle, short, menu],
        "Show tools",
        gateway,
        AivisSettings(),
        per_source=True,
        limit=5,
    )
    assert [c.file_id for c in picks] == ["long", "long", "long", "short", "menu"]
    prompts = [call["prompt"] for call in gateway.text_calls]
    assert len(prompts) == 3
    assert all(p.count("### Video") == 1 and "file_id=idle" not in p for p in prompts)
    assert "up to 3 " in next(p for p in prompts if "file_id=long" in p)
    assert all("up to 1 " in p for p in prompts if "file_id=long" not in p)


def test_shortlist_bounds_calls_and_includes_every_source_when_budget_is_small() -> None:
    indexes = [_make_index(file_id=f"vid{i}")[0] for i in range(5)]
    gateway = FakeGateway()
    picks = shortlist_candidates(
        indexes,
        "Show tools",
        gateway,
        AivisSettings(max_concurrency=1),
        per_source=True,
        limit=2,
    )
    assert not picks
    assert len(gateway.text_calls) == 2
    prompts = "".join(call["prompt"] for call in gateway.text_calls)
    assert all(prompts.count(f"file_id=vid{i} ") == 1 for i in range(5))


def test_shortlist_candidates_empty_indexes_returns_empty() -> None:
    settings = AivisSettings()
    gateway = FakeGateway()
    assert shortlist_candidates([], "Any prompt", gateway, settings) == []
    assert gateway.text_calls == []


def test_refine_candidate_high_fps_clamps_boundaries_and_calls_carbon_6fps() -> None:
    settings = AivisSettings(trim_inspect_pad_sec=6.0, trim_fps=6.0, min_clip_sec=2.5, max_clip_sec=45.0)
    idx, _, lease = _make_index(file_id="vid_001", duration_sec=60.0)
    cand = ShortlistedCandidate(
        file_id="vid_001",
        approx_start_sec=2.0,  # 2 - 6 clamps to 0.0
        approx_end_sec=58.0,   # 58 + 6 clamps to 60.0
        initial_rationale="Fast opening play",
    )
    # Return out-of-bounds timestamps & peak outside [start, end] to verify clamping
    gateway = FakeGateway(
        refined_by_call=[
            _make_refined(
                action_start=-3.0,   # clamps to 0.0
                peak=99.0,           # clamps to action_end (18.0)
                action_end=18.0,
                game_title="Unknown Game",  # falls back to video_index.detected_game_title
            )
        ]
    )

    refined = refine_candidate_high_fps(cand, idx, lease, "Epic plays", gateway, settings)
    assert refined is not None
    assert refined.action_start_sec == 0.0
    assert refined.action_end_sec == 18.0
    assert refined.peak_sec == 18.0
    assert refined.game_title == "Valorant"

    call = gateway.window_calls[0]
    assert call["start_sec"] == 0.0
    assert call["end_sec"] == 60.0
    assert call["fps"] == 6.0
    assert call["resolution"] == "high"
    assert call["model"] == settings.director_model
    assert call["schema_cls"] is RefinedClipAnalysis
    assert "Omit catalog totals" in call["prompt"]
    assert call["thinking_level"] == "high"
    assert call["file_uri"] == lease.file_uri


def test_refine_candidate_high_fps_rejects_flagged_and_out_of_duration_clips() -> None:
    settings = AivisSettings(min_clip_sec=2.5, max_clip_sec=45.0)
    idx, _, lease = _make_index(file_id="vid_001", duration_sec=120.0)
    cand = ShortlistedCandidate(
        file_id="vid_001",
        approx_start_sec=30.0,
        approx_end_sec=45.0,
        initial_rationale="Candidate",
    )

    # 1) Explicit reject_clip=True
    gw_reject = FakeGateway(refined_by_call=[_make_refined(reject_clip=True)])
    assert refine_candidate_high_fps(cand, idx, lease, "Brief", gw_reject, settings) is None

    # 2) Too short (< 2.5s)
    gw_short = FakeGateway(refined_by_call=[_make_refined(action_start=35.0, peak=36.0, action_end=36.5)])
    assert refine_candidate_high_fps(cand, idx, lease, "Brief", gw_short, settings) is None

    # 3) Too long (> 45.0s)
    gw_long = FakeGateway(refined_by_call=[_make_refined(action_start=10.0, peak=35.0, action_end=70.0)])
    assert refine_candidate_high_fps(cand, idx, lease, "Brief", gw_long, settings) is None


def test_deduplicate_and_rank_plans_iou_overlap_tiebreak_and_cap() -> None:
    idx1, media1, _ = _make_index(file_id="vid_001")
    idx2, media2, _ = _make_index(file_id="vid_002", name="match_02.mp4")

    # Plan A: highest score on vid_001 [40..50]
    plan_a = SelectedClipPlan(
        source_index=idx1,
        media_entry=media1,
        refined=_make_refined(action_start=40.0, peak=45.0, action_end=50.0, headline="Clip A"),
        scores=_make_scores(composite=90.0, scenario_rel=90.0, virality=85.0),
    )
    # Plan B: lower score on vid_001 [44..54] -> overlap = 6s, min_dur = 10s => 0.60 > 0.40 => DROPPED
    plan_b = SelectedClipPlan(
        source_index=idx1,
        media_entry=media1,
        refined=_make_refined(action_start=44.0, peak=49.0, action_end=54.0, headline="Clip B Dup"),
        scores=_make_scores(composite=82.0),
    )
    # Plan C: same composite as A (90.0) but HIGHER scenario_relevance (96.0) on vid_002 [40..50] -> ranks #1!
    plan_c = SelectedClipPlan(
        source_index=idx2,
        media_entry=media2,
        refined=_make_refined(action_start=40.0, peak=45.0, action_end=50.0, headline="Clip C TieWinner"),
        scores=_make_scores(composite=90.0, scenario_rel=96.0, virality=80.0),
    )
    # Plan D: non-overlapping (overlap 3s / 10s = 0.30 <= 0.40) on vid_001 [47..57] -> KEPT
    plan_d = SelectedClipPlan(
        source_index=idx1,
        media_entry=media1,
        refined=_make_refined(action_start=47.0, peak=52.0, action_end=57.0, headline="Clip D Adjacent"),
        scores=_make_scores(composite=75.0),
    )
    # Plan E: below min_composite_score -> DROPPED
    plan_e = SelectedClipPlan(
        source_index=idx2,
        media_entry=media2,
        refined=_make_refined(action_start=70.0, peak=75.0, action_end=80.0, headline="Clip E Low"),
        scores=_make_scores(composite=49.9),
    )

    ranked = deduplicate_and_rank_plans(
        [plan_b, plan_e, plan_d, plan_a, plan_c],
        min_composite_score=55.0,
        max_clips=10,
    )
    assert [p.refined.headline for p in ranked] == [
        "Clip C TieWinner",
        "Clip A",
        "Clip D Adjacent",
    ]

    # Test max_clips cap
    capped = deduplicate_and_rank_plans(
        [plan_b, plan_e, plan_d, plan_a, plan_c],
        min_composite_score=55.0,
        max_clips=2,
    )
    assert [p.refined.headline for p in capped] == ["Clip C TieWinner", "Clip A"]


def test_select_and_score_clips_end_to_end() -> None:
    settings = AivisSettings(min_composite_score=60.0, max_clips=5)
    idx, media, lease = _make_index(file_id="vid_001")
    gateway = FakeGateway(
        shortlist_response=CandidateShortlistResponse(
            candidates=[
                ShortlistedCandidate(
                    file_id="vid_001",
                    approx_start_sec=38.0,
                    approx_end_sec=52.0,
                    initial_rationale="Clutch",
                ),
                ShortlistedCandidate(
                    file_id="vid_001",
                    approx_start_sec=70.0,
                    approx_end_sec=85.0,
                    initial_rationale="Rejected moment",
                ),
            ]
        ),
        refined_by_call=[
            _make_refined(action_start=40.0, peak=46.0, action_end=51.0, headline="Winning Clutch"),
            _make_refined(reject_clip=True, headline="Bad Menu"),
        ],
        scores_by_call=[_make_scores(composite=91.2)],
    )
    progress_messages: list[str] = []

    plans = select_and_score_clips(
        video_indexes=[idx],
        media_by_file_id={"vid_001": media},
        leases_by_file_id={"vid_001": lease},
        scenario_prompt="Best clutches",
        gateway=gateway,
        settings=settings,
        progress_cb=progress_messages.append,
    )

    assert len(plans) == 1
    assert plans[0].refined.headline == "Winning Clutch"
    assert plans[0].scores.composite_score == 91.2
    assert len(gateway.score_calls) == 1
    assert len(progress_messages) >= 3


# ---------------------------------------------------------------------------
# 2. Exporter & Index Markdown Tests
# ---------------------------------------------------------------------------


def test_slugify_normalizes_and_bounds() -> None:
    assert slugify("1v3 Jett Vandal Headshot Clutch!") == "1v3_jett_vandal_headshot_clutch"
    assert slugify("Café — Crème Brûlée!!!") == "cafe_creme_brulee"
    assert len(slugify("a " * 40, max_len=20)) <= 20
    assert slugify("!!!") == "clip"


def test_export_run_bundle_writes_manifest_audit_and_astra_fable_index_md(tmp_path: Path) -> None:
    settings = AivisSettings(handle_pre_sec=0.5, handle_post_sec=0.5)
    idx, media, _ = _make_index(file_id="vid_001", multitrack=True)
    plan = SelectedClipPlan(
        source_index=idx,
        media_entry=media,
        refined=_make_refined(action_start=40.0, peak=47.5, action_end=52.0),
        scores=_make_scores(composite=92.4, scenario_rel=95.0, virality=90.0, hook_2s=88.0),
    )

    cut_invocations: list[dict[str, Any]] = []

    def fake_cutter(
        raw_path: Path,
        probe: VideoProbeMeta,
        action_start_sec: float,
        peak_sec: float,
        action_end_sec: float,
        handle_pre_sec: float,
        handle_post_sec: float,
        out_mp4: Path,
        stems_dir: Path | None,
        clip_id: str,
        cq_or_crf: int = 18,
        prefer_nvenc: bool = True,
    ) -> tuple[dict[str, float], list[AudioStemExport]]:
        cut_invocations.append(
            {
                "clip_id": clip_id,
                "out_mp4": out_mp4,
                "stems_dir": stems_dir,
                "action_start_sec": action_start_sec,
            }
        )
        out_mp4.write_bytes(b"fake_mp4_bytes")
        assert stems_dir is not None
        (stems_dir / f"{clip_id}_track0.m4a").write_bytes(b"stem0")
        (stems_dir / f"{clip_id}_track1.m4a").write_bytes(b"stem1")
        timings = {
            "source_cut_start_sec": 39.5,
            "source_cut_end_sec": 52.5,
            "clip_duration_sec": 13.0,
            "handle_pre_sec": 0.5,
            "handle_post_sec": 0.5,
            "in_clip_action_start_sec": 0.5,
            "in_clip_peak_sec": 8.0,
            "in_clip_action_end_sec": 12.5,
        }
        stems = [
            AudioStemExport(
                track_order=0,
                inferred_role="game_audio",
                codec="aac",
                channels=2,
                stem_relpath=f"clips/stems/{clip_id}_track0.m4a",
            ),
            AudioStemExport(
                track_order=1,
                inferred_role="voice_or_mic",
                codec="aac",
                channels=1,
                stem_relpath=f"clips/stems/{clip_id}_track1.m4a",
            ),
        ]
        return timings, stems

    run_dir = tmp_path / "run_test_001"
    manifest = export_run_bundle(
        run_dir=run_dir,
        run_id="run_test_001",
        drive_root_folder_id="drive_folder_abc",
        scenario_prompt="High-stakes ranked clutches with explosive voice reactions",
        deep_scan_used=True,
        video_indexes=[idx],
        ranked_plans=[plan],
        settings=settings,
        cutter_fn=fake_cutter,
    )

    assert len(cut_invocations) == 1
    assert (run_dir / "clips").is_dir()
    assert (run_dir / "clips" / "stems").is_dir()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "watch_audit.json").is_file()
    assert (run_dir / "index.md").is_file()

    # Validate manifest.json round-trips cleanly
    loaded_manifest = ClipCatalogManifest.model_validate_json(
        (run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert loaded_manifest.run_id == "run_test_001"
    assert loaded_manifest.all_videos_verified_100_percent is True
    assert len(loaded_manifest.clips) == 1
    clip = loaded_manifest.clips[0]
    assert clip.clip_id == "clip_001"
    assert clip.clip_relpath.startswith("clips/clip_001_")
    assert clip.clip_relpath.endswith(".mp4")
    assert clip.in_clip_action_start_sec == 0.5
    assert clip.in_clip_peak_sec == 8.0
    assert clip.in_clip_action_end_sec == 12.5
    assert len(clip.audio_tracks) == 2

    # Validate watch_audit.json
    audit_data = json.loads((run_dir / "watch_audit.json").read_text(encoding="utf-8"))
    assert audit_data["run_id"] == "run_test_001"
    assert audit_data["all_videos_verified_100_percent"] is True
    assert len(audit_data["certificates"]) == 1

    # Validate index.md contains all Astra 6.3 / Fable 5.2 required sections & fields
    md = (run_dir / "index.md").read_text(encoding="utf-8")
    required_fragments = [
        "run_test_001",
        "drive_folder_abc",
        "High-stakes ranked clutches with explosive voice reactions",
        "Deep Scan Used:** `Yes`",
        "PASSED — 100% Verified Complete",
        "Source Watch Integrity Table",
        "day1/ranked/match_01.mp4",
        "3/3",
        "95.0%",
        "Ranked Flat Clip Catalog Quick-Reference",
        "### #1 — clip_001: 1v3 Jett Vandal Headshot Clutch!",
        clip.clip_relpath,
        "clips/stems/clip_001_track0.m4a",
        "clips/stems/clip_001_track1.m4a",
        "Handle Pre: `0.00s..0.50s`",
        "Action Start: `0.50s`",
        "Peak Impact: `8.00s`",
        "Action End: `12.50s`",
        "Handle Post: `12.50s..13.00s`",
        "Composite `92.4/100`",
        "Directly fulfills the high-tension clutch headshot brief.",
        "build_to_explosion",
        "game_title=Valorant",
        "map_or_zone=Ascent - Site A",
        "loadout_or_character=Jett / Vandal",
        "visual_tone=high_contrast_competitive",
        "center_x=0.520",
        "center_y=0.480",
        "crop_width=0.3164",
        "facecam_box=`[0.02, 0.72, 0.22, 0.96]`",
        "Killfeed top-right; HP bottom-center",
        "NO WAY! CLIP THAT!",
        "Vandal triple headshot dink",
    ]
    for fragment in required_fragments:
        assert fragment in md, f"Missing expected fragment in index.md: {fragment!r}"

    # Also verify standalone render_index_markdown works identically
    assert "### #1 — clip_001:" in render_index_markdown(manifest)


# ---------------------------------------------------------------------------
# 3. Orchestrator Tests
# ---------------------------------------------------------------------------


def test_resolve_scenario_text_literal_and_file(tmp_path: Path) -> None:
    assert resolve_scenario_text("  Funny fails compilation  ") == "Funny fails compilation"

    prompt_file = tmp_path / "brief.txt"
    prompt_file.write_text("  Epic boss fights with dramatic audio.\n", encoding="utf-8")
    assert resolve_scenario_text(str(prompt_file)) == "Epic boss fights with dramatic audio."


def test_run_index_pipeline_local_caches_and_rewatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    videos_dir = tmp_path / "vods"
    videos_dir.mkdir()
    vid_file = videos_dir / "session1.mp4"
    vid_file.write_bytes(b"dummy_video_payload")

    settings = AivisSettings(cache_dir=tmp_path / "cache", runs_dir=tmp_path / "runs")
    gateway = FakeGateway()
    watch_calls: list[str] = []

    monkeypatch.setattr(
        "aivis.pipeline.orchestrator.probe_video",
        lambda path: _make_probe(duration_sec=90.0),
    )
    monkeypatch.setattr(
        "aivis.pipeline.orchestrator.ensure_analysis_proxy",
        lambda raw_path, probe, proxy_out, prefer_nvenc=True: raw_path,
    )

    def fake_watch_and_verify(
        *,
        media_entry: CachedMediaEntry,
        lease: GeminiFileLease,
        gateway: Any,
        settings: AivisSettings,
        deep_scan_scenario: str | None,
        progress_cb: Any = None,
    ) -> BaseVideoIndex:
        watch_calls.append(media_entry.asset.file_id)
        idx, _, _ = _make_index(
            file_id=media_entry.asset.file_id,
            name=media_entry.asset.name,
            subfolder=media_entry.asset.relative_folder_path,
            duration_sec=media_entry.probe.duration_sec,
            local_path=media_entry.raw_local_path,
        )
        return idx.model_copy(update={"asset": media_entry.asset})

    monkeypatch.setattr("aivis.pipeline.orchestrator._watch_and_verify", fake_watch_and_verify)

    quiet_console = Console(quiet=True)

    # First run: cache miss -> calls watch_and_verify
    root_id, indexes, media_map, lease_map = run_index_pipeline(
        settings=settings,
        local_dir=videos_dir,
        deep_scan_scenario="Clutch moments",
        gateway=gateway,
        console=quiet_console,
    )
    assert root_id.startswith("local:")
    assert len(indexes) == 1
    assert len(media_map) == 1
    assert len(lease_map) == 1
    assert len(watch_calls) == 1

    # Second run with same deep_scan_scenario: cache hit -> does NOT re-watch
    _, indexes_2, _, _ = run_index_pipeline(
        settings=settings,
        local_dir=videos_dir,
        deep_scan_scenario="Clutch moments",
        gateway=gateway,
        console=quiet_console,
    )
    assert len(indexes_2) == 1
    assert len(watch_calls) == 1

    # Third run with force_rewatch=True: bypasses cache
    run_index_pipeline(
        settings=settings,
        local_dir=videos_dir,
        deep_scan_scenario="Clutch moments",
        force_rewatch=True,
        gateway=gateway,
        console=quiet_console,
    )
    assert len(watch_calls) == 2


def test_run_full_pipeline_end_to_end_with_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    videos_dir = tmp_path / "vods"
    videos_dir.mkdir()
    vid_file = videos_dir / "highlight.mp4"
    vid_file.write_bytes(b"dummy_video_payload")

    settings = AivisSettings(cache_dir=tmp_path / "cache", runs_dir=tmp_path / "runs")
    out_dir = tmp_path / "custom_out"

    monkeypatch.setattr(
        "aivis.pipeline.orchestrator.probe_video",
        lambda path: _make_probe(duration_sec=100.0),
    )
    monkeypatch.setattr(
        "aivis.pipeline.orchestrator.ensure_analysis_proxy",
        lambda raw_path, probe, proxy_out, prefer_nvenc=True: raw_path,
    )

    created_file_id: list[str] = []

    def fake_watch_and_verify(
        *,
        media_entry: CachedMediaEntry,
        lease: GeminiFileLease,
        gateway: Any,
        settings: AivisSettings,
        deep_scan_scenario: str | None,
        progress_cb: Any = None,
    ) -> BaseVideoIndex:
        created_file_id.append(media_entry.asset.file_id)
        idx, _, _ = _make_index(
            file_id=media_entry.asset.file_id,
            name=media_entry.asset.name,
            subfolder=media_entry.asset.relative_folder_path,
            duration_sec=100.0,
            local_path=media_entry.raw_local_path,
        )
        return idx.model_copy(update={"asset": media_entry.asset})

    monkeypatch.setattr("aivis.pipeline.orchestrator._watch_and_verify", fake_watch_and_verify)

    def fake_cut_master_clip(**kwargs: Any) -> tuple[dict[str, float], list[AudioStemExport]]:
        kwargs["out_mp4"].write_bytes(b"cut_mp4")
        return (
            {
                "source_cut_start_sec": 39.5,
                "source_cut_end_sec": 52.5,
                "clip_duration_sec": 13.0,
                "handle_pre_sec": 0.5,
                "handle_post_sec": 0.5,
                "in_clip_action_start_sec": 0.5,
                "in_clip_peak_sec": 8.0,
                "in_clip_action_end_sec": 12.5,
            },
            [AudioStemExport(track_order=0, inferred_role="mixed_or_primary")],
        )

    monkeypatch.setattr("aivis.pipeline.exporter._resolve_default_cutter", lambda: fake_cut_master_clip)

    class DynamicShortlistGateway(FakeGateway):
        def generate_structured_text(
            self,
            model: str,
            prompt: str,
            schema_cls: type[Any],
            thinking_level: str = "high",
        ) -> Any:
            return CandidateShortlistResponse(
                candidates=[
                    ShortlistedCandidate(
                        file_id=created_file_id[0],
                        approx_start_sec=38.0,
                        approx_end_sec=53.0,
                        initial_rationale="Clutch headshot",
                    )
                ]
            )

    class FakeDriveUploader:
        def __init__(self) -> None:
            self.uploads: list[tuple[Path, str]] = []

        def upload_run_bundle(self, run_dir: Path, parent_folder_id: str) -> dict[str, str]:
            self.uploads.append((run_dir, parent_folder_id))
            return {"index.md": "remote_id_1", "manifest.json": "remote_id_2"}

    uploader = FakeDriveUploader()
    gateway = DynamicShortlistGateway(
        refined_by_call=[_make_refined(action_start=40.0, peak=47.5, action_end=52.0)],
        scores_by_call=[_make_scores(composite=89.0)],
    )

    final_dir, manifest = run_full_pipeline(
        settings=settings,
        scenario_arg="Clutch moments",
        local_dir=videos_dir,
        out_dir=out_dir,
        upload_drive_folder="dest_drive_folder_123",
        gateway=gateway,
        drive_client=uploader,
        console=Console(quiet=True),
    )

    assert final_dir == out_dir
    assert len(manifest.clips) == 1
    assert (out_dir / "index.md").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "watch_audit.json").is_file()
    assert uploader.uploads == [(out_dir, "dest_drive_folder_123")]


def test_run_full_pipeline_raises_missing_api_key_without_gateway(tmp_path: Path) -> None:
    settings = AivisSettings(gemini_api_key=None, cache_dir=tmp_path / "cache")
    with pytest.raises(MissingApiKeyError):
        run_full_pipeline(
            settings=settings,
            scenario_arg="Epic plays",
            local_dir=tmp_path,
            console=Console(quiet=True),
        )


# ---------------------------------------------------------------------------
# 4. Typer CLI Tests
# ---------------------------------------------------------------------------


def test_cli_doctor_renders_diagnostics_table(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aivis.cli.ffmpeg_version", lambda: (True, "ffmpeg version 7.1"))
    monkeypatch.setattr("aivis.cli.ffprobe_version", lambda: (True, "ffprobe version 7.1"))
    monkeypatch.setattr("aivis.cli.detect_nvenc", lambda: True)
    monkeypatch.setattr(
        "aivis.cli._load_settings",
        lambda **overrides: AivisSettings(gemini_api_key="test-key-123"),
    )

    class StubGDrive:
        def __init__(self, agy_account: str | None = None) -> None:
            pass

        def check_cli(self) -> tuple[bool, str]:
            return True, "gdrive 1.2.3"

        def check_auth(self) -> tuple[bool, str]:
            return True, "Authenticated as tester@example.com"

    monkeypatch.setattr("aivis.cli.GDriveClient", StubGDrive)

    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "FFmpeg" in result.stdout
    assert "NVENC" in result.stdout
    assert "gdrive CLI" in result.stdout
    assert "GEMINI_API_KEY" in result.stdout


def test_cli_doctor_ping_gemini_failure_exits_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aivis.cli.ffmpeg_version", lambda: (True, "ffmpeg 7.1"))
    monkeypatch.setattr("aivis.cli.ffprobe_version", lambda: (True, "ffprobe 7.1"))
    monkeypatch.setattr("aivis.cli.detect_nvenc", lambda: False)
    monkeypatch.setattr(
        "aivis.cli._load_settings",
        lambda **overrides: AivisSettings(gemini_api_key="bad-key"),
    )

    class StubGDrive:
        def __init__(self, agy_account: str | None = None) -> None:
            pass

        def check_cli(self) -> tuple[bool, str]:
            return False, "not found"

        def check_auth(self) -> tuple[bool, str]:
            return False, "unauthenticated"

    class FailingGateway:
        def __init__(self, settings: AivisSettings) -> None:
            pass

        def ping(self) -> tuple[bool, str]:
            return False, "401 Unauthorized"

    monkeypatch.setattr("aivis.cli.GDriveClient", StubGDrive)
    monkeypatch.setattr("aivis.cli.GeminiGateway", FailingGateway)

    result = runner.invoke(app, ["doctor", "--ping-gemini"])
    assert result.exit_code == 1
    assert "401 Unauthorized" in result.stdout


def test_cli_index_success_and_error_handling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    idx, media, lease = _make_index(file_id="vid_001")

    monkeypatch.setattr(
        "aivis.cli.run_index_pipeline",
        lambda **kwargs: ("folder_xyz", [idx], {"vid_001": media}, {"vid_001": lease}),
    )

    ok_res = runner.invoke(app, ["index", "--local-dir", str(tmp_path)])
    assert ok_res.exit_code == 0
    assert "Valorant" in ok_res.stdout
    assert "3/3" in ok_res.stdout

    # DriveAccessError -> clean panel + exit code 1
    def raise_drive_err(**kwargs: Any) -> Any:
        raise DriveAccessError("Folder not shared with current account")

    monkeypatch.setattr("aivis.cli.run_index_pipeline", raise_drive_err)
    err_res = runner.invoke(app, ["index", "--drive-folder", "bad_folder"])
    assert err_res.exit_code == 1
    assert "Google Drive Access Error" in err_res.stdout
    assert "Folder not shared" in err_res.stdout


def test_cli_run_success_overrides_and_missing_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured_settings: list[AivisSettings] = []
    idx, _, _ = _make_index(file_id="vid_001")
    out_dir = tmp_path / "run_cli_out"

    manifest = ClipCatalogManifest(
        run_id="run_cli_001",
        drive_root_folder_id="local:/tmp",
        scenario_prompt="Best clutches",
        total_source_videos=1,
        all_videos_verified_100_percent=True,
        source_certificates=[idx.certificate],
        clips=[],
    )

    def fake_run_full(**kwargs: Any) -> tuple[Path, ClipCatalogManifest]:
        captured_settings.append(kwargs["settings"])
        return out_dir, manifest

    monkeypatch.setattr("aivis.cli.run_full_pipeline", fake_run_full)

    res = runner.invoke(
        app,
        [
            "run",
            "--local-dir",
            str(tmp_path),
            "--scenario",
            "Best clutches",
            "--out",
            str(out_dir),
            "--handles",
            "0.75",
            "--max-clips",
            "12",
            "--min-score",
            "70.0",
            "--deep-scan",
        ],
    )
    assert res.exit_code == 0
    assert "run_cli_001" in res.stdout
    assert len(captured_settings) == 1
    assert captured_settings[0].handle_pre_sec == 0.75
    assert captured_settings[0].handle_post_sec == 0.75
    assert captured_settings[0].max_clips == 12
    assert captured_settings[0].min_composite_score == 70.0

    # MissingApiKeyError -> clean error panel + exit code 1
    def raise_missing_key(**kwargs: Any) -> Any:
        raise MissingApiKeyError("GEMINI_API_KEY is not set.")

    monkeypatch.setattr("aivis.cli.run_full_pipeline", raise_missing_key)
    err_res = runner.invoke(
        app,
        ["run", "--local-dir", str(tmp_path), "--scenario", "Best clutches"],
    )
    assert err_res.exit_code == 1
    assert "Missing Gemini API Key" in err_res.stdout


def test_no_ranking_for_failed_missing_or_partial_verification(tmp_path, monkeypatch):
    from aivis.pipeline import orchestrator
    from aivis.pipeline.verifier import verified_index

    idx, media, lease = _make_index()
    cfg = AivisSettings(cache_dir=tmp_path / "cache")
    assert verified_index(idx)
    for i, patch in enumerate(
        [
            {"verified_complete": False},
            {"covered_ratio": 0.99},
            {"window_audits": []},
            {"file_id": "unrelated"},
            {"max_internal_gap_sec": 0.5},
            {
                "window_audits": [
                    idx.certificate.window_audits[0].model_copy(update={"gate_b_passed": False})
                ]
            },
        ]
    ):
        bad = idx.model_copy(update={"certificate": idx.certificate.model_copy(update=patch)})
        monkeypatch.setattr(
            orchestrator, "run_index_pipeline", lambda bad=bad, **kw: ("root", [bad], {}, {})
        )
        gateway = FakeGateway()
        with pytest.raises(ValueError, match="Incomplete watch"):
            orchestrator.review_sources(cfg, "Show tools", tmp_path / str(i), gateway=gateway)
        assert not gateway.text_calls and not gateway.score_calls
        assert not (tmp_path / str(i) / "ranked.json").exists()
        assert (tmp_path / str(i) / "indexes" / "000.json").is_file()
        assert (
            json.loads((tmp_path / str(i) / "watch_audit.json").read_text())[
                "all_videos_verified_100_percent"
            ]
            is False
        )
    assert not verified_index(idx.model_copy(update={"beats": idx.beats[:-1]}))
    for patch in ({"summary": " "}, {"start_sec": 0.5}, {"end_sec": 20.0}):
        beats = [idx.beats[0].model_copy(update=patch), *idx.beats[1:]]
        assert not verified_index(idx.model_copy(update={"beats": beats}))


def test_review_only_writes_observations_and_ranks_without_cutting(tmp_path, monkeypatch):
    from aivis.pipeline import orchestrator

    idx, media, lease = _make_index(local_path=tmp_path / "private.mp4")
    cfg = AivisSettings(cache_dir=tmp_path / "cache", gemini_backend="antigravity")
    monkeypatch.setattr(
        orchestrator,
        "run_index_pipeline",
        lambda **kw: ("root", [idx], {idx.asset.file_id: media}, {idx.asset.file_id: lease}),
    )
    monkeypatch.setattr(
        orchestrator, "export_run_bundle", lambda **kw: pytest.fail("No export in review mode")
    )

    def select(**kw):
        assert kw["per_source"]
        return []

    monkeypatch.setattr(orchestrator, "select_and_score_clips", select)
    out = tmp_path / "review"
    ranked = orchestrator.review_sources(cfg, "Show tools", out, gateway=FakeGateway())
    assert json.loads(ranked.read_text())["scoring_model"] == "gemini-4-neon"
    assert (
        json.loads((out / "watch_audit.json").read_text())["all_videos_verified_100_percent"]
        is True
    )
    obs = json.loads((out / "indexes" / "000.json").read_text())
    assert (
        obs["beats"]
        and "local_source_path" not in obs["asset"]
        and "parent_folder_id" not in obs["asset"]
    )
    assert not (out / "manifest.json").exists()
    with pytest.raises(ValueError, match="empty review"):
        orchestrator.review_sources(cfg, "Show tools", out, gateway=FakeGateway())
