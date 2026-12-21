"""Unit tests for GeminiGateway, watcher, Gate A/B verifier, and self-healing escalation."""

from __future__ import annotations

import base64
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors

from aivis.config import AivisSettings
from aivis.gemini import GeminiGateway, GeminiGatewayProtocol
from aivis.models.catalog import CalibratedClipScores
from aivis.models.index import (
    MicroBeat,
    VisualProofAnchor,
    WindowWatchResponse,
)
from aivis.models.media import (
    CachedMediaEntry,
    DriveVideoAsset,
    GeminiFileLease,
    VideoProbeMeta,
)
from aivis.pipeline import (
    audit_window_coverage,
    build_watch_prompt,
    compute_watch_windows,
    select_canary_targets,
    stitch_window_beats,
    watch_and_verify_video,
    watch_window,
)


def _make_beat(
    start: float,
    end: float,
    *,
    offset: float | None = None,
    active: bool = True,
    summary: str | None = None,
    action: int = 5,
    audio: int = 4,
    hud: str | None = None,
    entities: str | None = None,
    env: str | None = None,
    tags: list[str] | None = None,
) -> MicroBeat:
    mid = (start + end) / 2.0
    anchor = VisualProofAnchor(
        offset_sec=mid if offset is None else offset,
        hud_or_onscreen_text=f"HP 100 | Ammo {int(start) % 30 + 1}/30" if hud is None else hud,
        visible_entities_and_gear=(
            f"Rifle MK-{int(start)} held by player" if entities is None else entities
        ),
        environment_and_lighting=(
            f"Neon corridor sector {int(start)} with blue key light" if env is None else env
        ),
    )
    return MicroBeat(
        start_sec=start,
        end_sec=end,
        is_active_gameplay=active,
        summary=f"Gameplay beat {start:.0f}-{end:.0f}s" if summary is None else summary,
        event_tags=tags or ["routine_traversal"],
        action_intensity=action,
        audio_reaction_intensity=audio,
        proof_anchor=anchor,
    )


def _make_contiguous_beats(
    start: float,
    end: float,
    step: float = 12.0,
    *,
    tag_prefix: str = "real",
) -> list[MicroBeat]:
    beats: list[MicroBeat] = []
    cursor = start
    idx = 0
    while cursor < end - 1e-6:
        nxt = min(end, cursor + step)
        if end - nxt < 3.0:
            nxt = end
        beats.append(
            _make_beat(
                cursor,
                nxt,
                hud=f"{tag_prefix} HP {100 - idx} timer {cursor:.1f}",
                entities=f"{tag_prefix} weapon #{idx} and opponent",
                env=f"{tag_prefix} zone {idx} bright arena",
                action=5 + (idx % 4),
                audio=2 + (idx % 5),
            )
        )
        cursor = nxt
        idx += 1
    return beats


def _make_media_entry(duration_sec: float = 240.0) -> CachedMediaEntry:
    asset = DriveVideoAsset(
        file_id="drive-file-123",
        name="clutch_run.mp4",
        mime_type="video/mp4",
        size_bytes=10_000_000,
        relative_folder_path="valorant/ranked",
    )
    probe = VideoProbeMeta(
        duration_sec=duration_sec,
        width=1920,
        height=1080,
        fps=60.0,
        video_codec="h264",
        size_bytes=10_000_000,
    )
    return CachedMediaEntry(
        asset=asset,
        raw_local_path=Path("fake_raw.mp4"),
        proxy_local_path=Path("fake_proxy.mp4"),
        probe=probe,
    )


def _make_lease() -> GeminiFileLease:
    return GeminiFileLease(
        fingerprint="fp-123",
        file_name="files/abc123",
        file_uri="https://generativelanguage.googleapis.com/v1/files/abc123",
        mime_type="video/mp4",
    )


# ---------------------------------------------------------------------------
# 1. Window math tests
# ---------------------------------------------------------------------------


def test_compute_watch_windows_short_and_exact() -> None:
    assert compute_watch_windows(0.0) == []
    assert compute_watch_windows(-5.0) == []
    assert compute_watch_windows(45.0, window_sec=240.0, overlap_sec=15.0) == [(0.0, 45.0)]
    assert compute_watch_windows(240.0, window_sec=240.0, overlap_sec=15.0) == [(0.0, 240.0)]
    assert compute_watch_windows(3.5, window_sec=240.0, overlap_sec=15.0) == [(0.0, 3.5)]


def test_compute_watch_windows_prevents_tiny_tail_sliver() -> None:
    # 243.5s has only 3.5s remaining after 240s -> merged into single window
    assert compute_watch_windows(243.5, window_sec=240.0, overlap_sec=15.0) == [(0.0, 243.5)]
    # 468s -> window 0: (0, 240), window 1: (225, 465) with 3s tail -> extended to (225, 468)
    assert compute_watch_windows(468.0, window_sec=240.0, overlap_sec=15.0) == [
        (0.0, 240.0),
        (225.0, 468.0),
    ]
    # 245s -> 5.0s tail is NOT < 5s, creates cleanly overlapping 20s second window
    assert compute_watch_windows(245.0, window_sec=240.0, overlap_sec=15.0) == [
        (0.0, 240.0),
        (225.0, 245.0),
    ]


def test_compute_watch_windows_multi_window_overlap_invariants() -> None:
    windows = compute_watch_windows(600.0, window_sec=240.0, overlap_sec=15.0)
    assert windows == [(0.0, 240.0), (225.0, 465.0), (450.0, 600.0)]
    assert windows[0][0] == 0.0
    assert windows[-1][1] == 600.0
    for (_s1, e1), (s2, e2) in zip(windows, windows[1:], strict=False):
        assert s2 < e1
        assert e1 - s2 == pytest.approx(15.0)
        assert e2 > e1


def test_compute_watch_windows_invalid_args() -> None:
    with pytest.raises(ValueError):
        compute_watch_windows(100.0, window_sec=0.0)
    with pytest.raises(ValueError):
        compute_watch_windows(100.0, window_sec=60.0, overlap_sec=60.0)


# ---------------------------------------------------------------------------
# 2. Prompt builder, watch_window clamping, and seam stitching
# ---------------------------------------------------------------------------


def test_build_watch_prompt_contains_anti_cheat_and_modes() -> None:
    prompt = build_watch_prompt(
        window_start=225.0,
        window_end=465.0,
        total_duration=600.0,
        deep_scan_scenario="insane sniper noscope clutches",
        is_escalation=True,
    )
    assert "225.00" in prompt
    assert "465.00" in prompt
    assert "600.00" in prompt
    assert "10-15" in prompt
    assert "omit catalog totals" in prompt
    assert "static idle shots" in prompt
    assert "ABSOLUTE" in prompt
    assert "FFmpeg" in prompt
    assert "insane sniper noscope clutches" in prompt
    assert "ESCALATION" in prompt


def test_watch_window_clamps_and_sorts_beats() -> None:
    class StubGateway:
        def analyze_video_window(self, **kwargs: Any) -> WindowWatchResponse:
            return WindowWatchResponse(
                detected_game_title="Valorant",
                window_summary="Clutch round.",
                beats=[
                    _make_beat(110.0, 125.0, offset=118.0),  # overflows end=120
                    _make_beat(-5.0, -1.0, offset=-3.0),  # completely outside
                    _make_beat(95.0, 110.0, offset=102.0),  # out of order
                ],
            )

    resp = watch_window(
        lease=_make_lease(),
        window_start=100.0,
        window_end=120.0,
        total_duration=240.0,
        fps=1.0,
        resolution="low",
        model="gemini-4-hydrogen",
        gateway=StubGateway(),  # type: ignore[arg-type]
    )
    assert [(b.start_sec, b.end_sec) for b in resp.beats] == [(100.0, 110.0), (110.0, 120.0)]
    assert resp.beats[0].proof_anchor.offset_sec == 102.0
    assert resp.beats[1].proof_anchor.offset_sec == 118.0


def test_stitch_window_beats_prefers_higher_intensity_and_detail_at_seam() -> None:
    w0 = [
        _make_beat(210.0, 225.0, action=3, audio=2, summary="Walking down mid"),
        _make_beat(
            225.0,
            240.0,
            action=2,
            audio=1,
            summary="Quiet seam",
            hud="HP 100",
            entities="Pistol",
            env="Hallway",
        ),
    ]
    w1 = [
        _make_beat(
            225.0,
            240.0,
            action=9,
            audio=8,
            summary="Explosive 1v3 clutch ace with flick headshot through smoke",
            hud="HP 12 | Ammo 3/25 | 3K Killfeed",
            entities="Vandal rifle, 3 enemy agents rushing A site",
            env="Ascent A site sunset orange lighting with purple smoke cloud",
            tags=["clutch", "multi_kill"],
        ),
        _make_beat(240.0, 255.0, action=4, audio=3, summary="Post-round celebration"),
    ]

    stitched = stitch_window_beats([w0, w1], duration_sec=255.0)
    assert len(stitched) == 3
    assert [(b.start_sec, b.end_sec) for b in stitched] == [
        (210.0, 225.0),
        (225.0, 240.0),
        (240.0, 255.0),
    ]
    assert stitched[1].action_intensity == 9
    assert "1v3 clutch ace" in stitched[1].summary


def test_stitch_window_beats_partial_overlap_preserves_monotonicity_and_coverage() -> None:
    w0 = [
        _make_beat(0.0, 14.0, action=4, audio=4, summary="Opening push"),
        _make_beat(14.0, 28.0, action=3, audio=2, summary="Low detail overlap"),
    ]
    w1 = [
        _make_beat(20.0, 34.0, action=9, audio=9, summary="High detail intense firefight"),
        _make_beat(34.0, 48.0, action=5, audio=5, summary="Aftermath looting"),
    ]
    stitched = stitch_window_beats([w0, w1], duration_sec=48.0)

    # Strictly monotonic, non-overlapping, zero gaps from 0 to 48
    assert stitched[0].start_sec == 0.0
    assert stitched[-1].end_sec == 48.0
    for prev, curr in zip(stitched, stitched[1:], strict=False):
        assert prev.start_sec < prev.end_sec
        assert prev.end_sec <= curr.start_sec + 1e-6
        assert curr.start_sec - prev.end_sec <= 1e-6
    assert any("intense firefight" in b.summary for b in stitched)


# ---------------------------------------------------------------------------
# 3. Gate A deterministic audit tests
# ---------------------------------------------------------------------------


def test_audit_window_coverage_passes_clean_window() -> None:
    beats = _make_contiguous_beats(0.0, 120.0, step=12.0)
    passed, issues, max_gap = audit_window_coverage(beats, 0.0, 120.0)
    assert passed is True
    assert issues == []
    assert max_gap == 0.0


def test_audit_window_coverage_detects_gaps_duration_and_bad_anchor() -> None:
    # Empty fails
    passed, issues, max_gap = audit_window_coverage([], 0.0, 60.0)
    assert passed is False
    assert max_gap == 60.0
    assert issues

    # Leading gap (8s), internal gap (10s), trailing gap (7s), oversized beat (25s), bad anchor
    beats = [
        _make_beat(8.0, 33.0, offset=15.0),  # leading gap 8s + duration 25s > 20s
        _make_beat(43.0, 53.0, offset=60.0),  # internal gap 10s + anchor 7s outside beat
    ]
    passed, issues, max_gap = audit_window_coverage(
        beats, 0.0, 60.0, max_allowed_gap_sec=5.0, max_beat_duration_sec=20.0
    )
    assert passed is False
    assert max_gap == pytest.approx(10.0)
    joined = " ".join(issues)
    assert "Leading gap" in joined
    assert "Internal gap" in joined
    assert "Trailing gap" in joined
    assert "exceeds max_beat_duration_sec" in joined
    assert "outside beat bounds" in joined


def test_audit_window_coverage_detects_boilerplate_active_beats_only() -> None:
    # 3 consecutive active beats with identical anchor text (different whitespace/case) -> FAIL
    boilerplate_beats = [
        _make_beat(0.0, 12.0, hud="HP 100", entities="Sword", env="Dark cave"),
        _make_beat(12.0, 24.0, hud="hp   100", entities="sword", env="dark  cave"),
        _make_beat(24.0, 36.0, hud="HP 100 ", entities="SWORD", env="Dark Cave"),
    ]
    passed, issues, _ = audit_window_coverage(boilerplate_beats, 0.0, 36.0)
    assert passed is False
    assert any("Boilerplate" in issue for issue in issues)

    # 3 consecutive INACTIVE beats (e.g. pause/loading screen) with same anchor -> PASS
    loading_beats = [
        _make_beat(0.0, 12.0, active=False, hud="Loading...", entities="Spinner", env="Black"),
        _make_beat(12.0, 24.0, active=False, hud="Loading...", entities="Spinner", env="Black"),
        _make_beat(24.0, 36.0, active=False, hud="Loading...", entities="Spinner", env="Black"),
    ]
    passed_loading, issues_loading, _ = audit_window_coverage(loading_beats, 0.0, 36.0)
    assert passed_loading is True
    assert issues_loading == []


# ---------------------------------------------------------------------------
# 4. Gate B stratified canary selection tests
# ---------------------------------------------------------------------------


def test_select_canary_targets_stratified_and_prefers_quiet_late_active_beat() -> None:
    beats = [
        _make_beat(0.0, 15.0, audio=5),
        _make_beat(15.0, 30.0, audio=6),  # early_mid (15-35% of 100 = 15..35)
        _make_beat(30.0, 45.0, audio=7),
        _make_beat(45.0, 60.0, audio=8),  # deep_middle (45-65% = 45..65)
        _make_beat(65.0, 75.0, active=True, audio=9, summary="Loud late fight"),
        _make_beat(75.0, 85.0, active=True, audio=1, summary="Quiet late stealth"),
        _make_beat(85.0, 95.0, active=False, audio=0, summary="Pause menu"),
        _make_beat(95.0, 100.0, active=True, audio=6, summary="End skirmish"),
    ]
    targets = select_canary_targets(beats, window_start=0.0, window_end=100.0, count=3)
    assert len(targets) == 3
    strata = [s for s, _ in targets]
    assert strata == ["early_mid", "deep_middle", "late_quiet"]

    # Distinct beats
    chosen_starts = [b.start_sec for _, b in targets]
    assert len(set(chosen_starts)) == 3

    # late_quiet MUST choose the active-gameplay beat with lowest audio_reaction_intensity (audio=1)
    late_beat = targets[2][1]
    assert late_beat.summary == "Quiet late stealth"
    assert late_beat.is_active_gameplay is True
    assert late_beat.audio_reaction_intensity == 1


def test_select_canary_targets_handles_fewer_beats_than_count() -> None:
    beats = [_make_beat(0.0, 10.0), _make_beat(10.0, 20.0)]
    targets = select_canary_targets(beats, 0.0, 20.0, count=3)
    assert len(targets) == 2
    assert targets[0][1].start_sec != targets[1][1].start_sec


# ---------------------------------------------------------------------------
# 5. End-to-end watch_and_verify_video self-healing escalation tests
# ---------------------------------------------------------------------------


def test_watch_and_verify_self_healing_escalation_attempt0_to_neon() -> None:
    """Fake watcher skims/hallucinates the middle on Attempt 0 (fails Gate B),
    then passes after splitting into halves and escalating to gemini-4-neon on Attempt 1."""
    settings = AivisSettings(
        gemini_api_key="test-key",
        window_sec=240.0,
        window_overlap_sec=15.0,
        canaries_per_window=3,
        canary_min_pass_prob=0.75,
        canary_hard_fail_prob=0.50,
    )
    media_entry = _make_media_entry(duration_sec=240.0)
    lease = _make_lease()
    analyze_calls: list[dict[str, Any]] = []
    progress_messages: list[str] = []

    class SkimmingThenHonestGateway:
        def ensure_file_uploaded(
            self, media_path: Path, fingerprint: str, cache: Any
        ) -> GeminiFileLease:
            return lease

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
        ) -> WindowWatchResponse:
            analyze_calls.append(
                {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "fps": fps,
                    "resolution": resolution,
                    "model": model,
                }
            )
            if model == settings.watch_model:
                # Attempt 0: passes Gate A coverage, but hallucinates anchors in middle/late!
                beats = _make_contiguous_beats(start_sec, end_sec, step=15.0, tag_prefix="HALLUCINATED")
                return WindowWatchResponse(
                    detected_game_title="Apex Legends",
                    window_summary="Skimmed pass 0.",
                    beats=beats,
                )
            # Attempt 1 (gemini-4-neon at 2fps high-res): honest grounded anchors
            beats = _make_contiguous_beats(start_sec, end_sec, step=12.0, tag_prefix="GROUNDED")
            return WindowWatchResponse(
                detected_game_title="Apex Legends",
                window_summary=f"Grounded escalation {start_sec:.0f}-{end_sec:.0f}s.",
                beats=beats,
            )

        def generate_structured_text(
            self, model: str, prompt: str, schema_cls: type[Any], thinking_level: str = "high"
        ) -> Any:
            raise NotImplementedError

        def verify_canary_frame(
            self,
            jpeg_bytes: bytes,
            timestamp_sec: float,
            anchor: VisualProofAnchor,
            detected_game: str,
        ) -> tuple[float, float]:
            assert jpeg_bytes == b"FAKE_JPEG"
            if "HALLUCINATED" in anchor.hud_or_onscreen_text and timestamp_sec >= 90.0:
                return 0.18, 0.94  # Hard fail (< 0.50)!
            return 0.93, 0.91

        def score_candidate_clip(
            self,
            file_uri: str,
            mime_type: str,
            start_sec: float,
            end_sec: float,
            scenario_prompt: str,
            clip_summary: str,
        ) -> CalibratedClipScores:
            raise NotImplementedError

        def ping(self) -> tuple[bool, str]:
            return True, "OK"

    gateway = SkimmingThenHonestGateway()
    assert isinstance(gateway, GeminiGatewayProtocol)

    index = watch_and_verify_video(
        media_entry=media_entry,
        lease=lease,
        gateway=gateway,
        settings=settings,
        frame_extractor=lambda _path, _ts, _dur: b"FAKE_JPEG",
        progress_cb=progress_messages.append,
    )

    # Attempt 0 on [0, 240] with watch_model (1fps, high), then split into [0, 120] & [120, 240]
    # on escalation_model (gemini-4-neon, 2fps, high)
    assert len(analyze_calls) == 3
    assert analyze_calls[0] == {
        "start_sec": 0.0,
        "end_sec": 240.0,
        "fps": 1.0,
        "resolution": "high",
        "model": "gemini-4-hydrogen",
    }
    assert analyze_calls[1] == {
        "start_sec": 0.0,
        "end_sec": 120.0,
        "fps": 2.0,
        "resolution": "high",
        "model": "gemini-4-neon",
    }
    assert analyze_calls[2] == {
        "start_sec": 120.0,
        "end_sec": 240.0,
        "fps": 2.0,
        "resolution": "high",
        "model": "gemini-4-neon",
    }

    cert = index.certificate
    assert cert.verified_complete is True
    assert cert.escalated_windows_count == 1
    assert cert.total_windows_audited == 3
    assert cert.window_audits[0].attempt == 0
    assert cert.window_audits[0].gate_a_passed is True
    assert cert.window_audits[0].gate_b_passed is False
    assert cert.window_audits[0].overall_passed is False
    assert cert.window_audits[1].attempt == 1
    assert cert.window_audits[1].overall_passed is True
    assert cert.window_audits[2].attempt == 1
    assert cert.window_audits[2].overall_passed is True
    assert cert.covered_ratio == pytest.approx(1.0)
    assert cert.max_internal_gap_sec == pytest.approx(0.0)
    assert cert.mean_canary_match_prob == pytest.approx(0.93)
    assert index.detected_game_title == "Apex Legends"
    assert all("GROUNDED" in b.proof_anchor.hud_or_onscreen_text for b in index.beats)
    assert sum(m.startswith("Watching ") for m in progress_messages) == 3


def test_watch_and_verify_escalates_to_carbon_on_attempt_2_and_short_video_fps() -> None:
    """Short video (<= 90s) starts at 2fps; failing Attempt 0 & Attempt 1 escalates to gemini-4-carbon."""
    settings = AivisSettings(gemini_api_key="test-key", short_video_threshold_sec=90.0)
    media_entry = _make_media_entry(duration_sec=28.0)  # <= 30s -> no split on escalation
    lease = _make_lease()
    models_called: list[tuple[str, float, str]] = []

    class EscalateToCarbonGateway:
        def ensure_file_uploaded(
            self, media_path: Path, fingerprint: str, cache: Any
        ) -> GeminiFileLease:
            return lease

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
        ) -> WindowWatchResponse:
            models_called.append((model, fps, resolution))
            if model in (settings.watch_model, settings.escalation_model):
                # Fail Gate A with huge gap
                return WindowWatchResponse(
                    detected_game_title="CS2",
                    window_summary="Gappy.",
                    beats=[_make_beat(0.0, 10.0)],
                )
            return WindowWatchResponse(
                detected_game_title="CS2",
                window_summary="Carbon full coverage.",
                beats=_make_contiguous_beats(start_sec, end_sec, step=10.0),
            )

        def generate_structured_text(
            self, model: str, prompt: str, schema_cls: type[Any], thinking_level: str = "high"
        ) -> Any:
            raise NotImplementedError

        def verify_canary_frame(
            self,
            jpeg_bytes: bytes,
            timestamp_sec: float,
            anchor: VisualProofAnchor,
            detected_game: str,
        ) -> tuple[float, float]:
            return 0.91, 0.90

        def score_candidate_clip(
            self,
            file_uri: str,
            mime_type: str,
            start_sec: float,
            end_sec: float,
            scenario_prompt: str,
            clip_summary: str,
        ) -> CalibratedClipScores:
            raise NotImplementedError

        def ping(self) -> tuple[bool, str]:
            return True, "OK"

    index = watch_and_verify_video(
        media_entry=media_entry,
        lease=lease,
        gateway=EscalateToCarbonGateway(),
        settings=settings,
        deep_scan_scenario="knife kills",
        frame_extractor=lambda _p, _t, _d: b"JPEG",
    )

    assert models_called == [
        ("gemini-4-hydrogen", 2.0, "high"),  # short video + deep_scan -> 2fps high
        ("gemini-4-neon", 2.0, "high"),  # <= 30s -> single sub-window
        ("gemini-4-carbon", 2.0, "high"),  # Attempt 2 director model
    ]
    assert index.certificate.verified_complete is True
    assert index.certificate.escalated_windows_count == 1
    assert index.deep_scan_scenario_hash is not None


def test_watch_window_shifts_slice_relative_when_window_start_equals_span() -> None:
    """Slice-relative [0..120s] beats on window [120s..240s] must shift by +120s cleanly."""
    lease = _make_lease()

    class RelativeOffsetGateway:
        def ensure_file_uploaded(self, media_path: Path, fingerprint: str, cache: Any) -> GeminiFileLease:
            return lease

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
        ) -> WindowWatchResponse:
            return WindowWatchResponse(
                detected_game_title="Oblivion",
                window_summary="Relative offsets returned.",
                beats=_make_contiguous_beats(0.0, 120.0, step=15.0),
            )

        def generate_structured_text(
            self, model: str, prompt: str, schema_cls: type[Any], thinking_level: str = "high"
        ) -> Any:
            raise NotImplementedError

        def verify_canary_frame(
            self,
            jpeg_bytes: bytes,
            timestamp_sec: float,
            anchor: VisualProofAnchor,
            detected_game: str,
        ) -> tuple[float, float]:
            return 0.9, 0.9

        def score_candidate_clip(
            self,
            file_uri: str,
            mime_type: str,
            start_sec: float,
            end_sec: float,
            scenario_prompt: str,
            clip_summary: str,
        ) -> CalibratedClipScores:
            raise NotImplementedError

        def ping(self) -> tuple[bool, str]:
            return True, "OK"

    resp = watch_window(
        lease=lease,
        window_start=120.0,
        window_end=240.0,
        total_duration=480.0,
        fps=2.0,
        resolution="high",
        model="gemini-4-neon",
        gateway=RelativeOffsetGateway(),
    )
    assert len(resp.beats) == 8
    assert resp.beats[0].start_sec == pytest.approx(120.0)
    assert resp.beats[-1].end_sec == pytest.approx(240.0)
    assert resp.beats[0].proof_anchor.offset_sec >= 120.0


def test_repair_rechecks_unproven_coverage_and_fills_only_missing_gap() -> None:
    """Never infer successful verification from an average canary score."""
    from aivis.models.index import BaseVideoIndex, WatchIntegrityCertificate
    from aivis.pipeline.verifier import find_uncovered_gaps, repair_incomplete_video_index

    settings = AivisSettings(gemini_api_key="test-key")
    media_entry = _make_media_entry(duration_sec=360.0)
    lease = _make_lease()

    # A mean score with no passing audits must trigger a new watch.
    full_beats = _make_contiguous_beats(0.0, 360.0, step=15.0)
    partial_clean = BaseVideoIndex(
        asset=media_entry.asset,
        probe=media_entry.probe,
        detected_game_title="Oblivion",
        overall_summary="Full coverage",
        beats=full_beats,
        certificate=WatchIntegrityCertificate(
            file_id=media_entry.asset.file_id,
            relative_display_path=media_entry.asset.relative_display_path,
            duration_sec=360.0,
            covered_ratio=1.0,
            max_internal_gap_sec=0.0,
            total_windows_audited=2,
            escalated_windows_count=1,
            total_canaries_checked=6,
            canaries_passed=4,
            mean_canary_match_prob=0.748,
            verified_complete=False,
        ),
    )
    calls: list[tuple[float, float]] = []

    class GapRepairGateway:
        def ensure_file_uploaded(self, media_path: Path, fingerprint: str, cache: Any) -> GeminiFileLease:
            return lease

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
        ) -> WindowWatchResponse:
            calls.append((start_sec, end_sec))
            return WindowWatchResponse(
                detected_game_title="Oblivion",
                window_summary="Repaired gap",
                beats=_make_contiguous_beats(start_sec, end_sec, step=15.0),
            )

        def generate_structured_text(
            self, model: str, prompt: str, schema_cls: type[Any], thinking_level: str = "high"
        ) -> Any:
            raise NotImplementedError

        def verify_canary_frame(
            self,
            jpeg_bytes: bytes,
            timestamp_sec: float,
            anchor: VisualProofAnchor,
            detected_game: str,
        ) -> tuple[float, float]:
            return 0.91, 0.91

        def score_candidate_clip(
            self,
            file_uri: str,
            mime_type: str,
            start_sec: float,
            end_sec: float,
            scenario_prompt: str,
            clip_summary: str,
        ) -> CalibratedClipScores:
            raise NotImplementedError

        def ping(self) -> tuple[bool, str]:
            return True, "OK"

    gw = GapRepairGateway()
    upgraded = repair_incomplete_video_index(
        existing_index=partial_clean,
        media_entry=media_entry,
        lease=lease,
        gateway=gw,
        settings=settings,
        frame_extractor=lambda _p, _t, _d: b"JPEG",
    )
    assert upgraded.certificate.verified_complete is True
    assert sorted(calls) == [(0, 240), (225, 360)]
    calls.clear()

    # Case 2: single uncovered gap [120s..240s] -> watches ONLY that padded gap!
    gappy_beats = [b for b in full_beats if b.end_sec <= 120.0 or b.start_sec >= 240.0]
    assert find_uncovered_gaps(gappy_beats, 360.0, 5.0) == [(120.0, 240.0)]
    gappy_index = upgraded.model_copy(
        update={
            "beats": gappy_beats,
            "certificate": upgraded.certificate.model_copy(
                update={"covered_ratio": 0.66, "max_internal_gap_sec": 120.0, "mean_canary_match_prob": 0.82}
            ),
        }
    )
    repaired = repair_incomplete_video_index(
        existing_index=gappy_index,
        media_entry=media_entry,
        lease=lease,
        gateway=gw,
        settings=settings,
        frame_extractor=lambda _p, _t, _d: b"JPEG",
    )
    assert len(calls) == 1
    assert calls[0] == (118.0, 242.0)
    assert repaired.certificate.verified_complete is True
    assert repaired.certificate.max_internal_gap_sec == pytest.approx(0.0)
    assert repaired.certificate.covered_ratio == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("duration", "failed_start", "expected_repair"),
    [(120, 0, (0, 120)), (240, 0, (0, 122)), (360, 120, (118, 242))],
)
def test_repair_rewatches_failed_window_beyond_missing_beats(
    duration: int, failed_start: int, expected_repair: tuple[int, int]
) -> None:
    from aivis.pipeline.verifier import repair_incomplete_video_index, verified_index

    media = _make_media_entry(duration)
    lease = _make_lease()
    settings = AivisSettings(gemini_backend="api", max_escalation_attempts=0, max_concurrency=1)
    gateway = MagicMock(spec=GeminiGatewayProtocol)
    plan = [(start, start + 120) for start in range(0, duration, 120)]
    calls: list[tuple[float, float]] = []

    def watch(**kwargs: Any) -> WindowWatchResponse:
        start, end = kwargs["start_sec"], kwargs["end_sec"]
        calls.append((start, end))
        beats = _make_contiguous_beats(start, end, step=10.0)
        if len(calls) <= len(plan) and start == failed_start:
            # Only ten seconds are missing, but the entire window failed its audit.
            beats = [b for b in beats if b.start_sec != start + 60.0]
            beats[0].summary = "Unverified observation"
        return WindowWatchResponse(
            detected_game_title="Test", window_summary="Test segment", beats=beats
        )

    gateway.analyze_video_window.side_effect = watch
    gateway.verify_canary_frame.return_value = (0.95, 0.9)
    cached = watch_and_verify_video(
        media, lease, gateway, settings, frame_extractor=lambda *_: b"frame", window_plan=plan
    )
    assert not verified_index(cached)
    assert [a.window_start_sec for a in cached.certificate.window_audits if not a.gate_a_passed] == [
        failed_start
    ]

    repaired = repair_incomplete_video_index(
        cached, media, lease, gateway, settings, frame_extractor=lambda *_: b"frame"
    )
    assert verified_index(repaired)
    assert calls[len(plan) :] == [expected_repair]
    assert all(b.summary != "Unverified observation" for b in repaired.beats)

    gateway.verify_canary_frame.return_value = (0.1, 0.9)
    rejected = repair_incomplete_video_index(
        cached, media, lease, gateway, settings, frame_extractor=lambda *_: b"frame"
    )
    assert not verified_index(rejected)


# ---------------------------------------------------------------------------
# 6. GeminiGateway exact v1 Interactions & v1beta Decisions payload tests
# ---------------------------------------------------------------------------


def test_gemini_gateway_analyze_video_window_payload_and_polling() -> None:
    settings = AivisSettings(gemini_api_key="secret-key")
    mock_v1 = MagicMock()
    mock_v1beta = MagicMock()

    expected_resp = WindowWatchResponse(
        detected_game_title="Elden Ring",
        window_summary="Boss fight.",
        beats=[_make_beat(0.0, 12.0)],
    )
    mock_v1.interactions.create.return_value = SimpleNamespace(
        id="inter-999", status="queued", output_text=None
    )
    mock_v1.interactions.get.side_effect = [
        SimpleNamespace(id="inter-999", status="in_progress", output_text=None),
        SimpleNamespace(
            id="inter-999",
            status="completed",
            output_text=expected_resp.model_dump_json(),
        ),
    ]

    with patch("aivis.gemini.client.genai.Client", side_effect=[mock_v1, mock_v1beta]) as mock_cls:
        gw = GeminiGateway(settings, poll_interval_sec=0.0, file_poll_interval_sec=0.0)
        parsed = gw.analyze_video_window(
            file_uri="https://files/vid1",
            mime_type="video/mp4",
            start_sec=10.5,
            end_sec=250.5,
            fps=2.0,
            resolution="high",
            model="gemini-4-carbon",
            prompt="Audit every second.",
            schema_cls=WindowWatchResponse,
            thinking_level="xhigh",  # Must clamp to "high" for gemini-4-carbon!
            use_background=True,
        )

    assert parsed == expected_resp
    mock_cls.assert_called_once_with(api_key="secret-key")

    kwargs = mock_v1.interactions.create.call_args.kwargs
    assert kwargs["model"] == "gemini-4-carbon"
    assert kwargs["background"] is True
    assert kwargs["generation_config"] == {"thinking_level": "high"}
    assert kwargs["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": WindowWatchResponse.model_json_schema(),
    }
    # Video part MUST precede text part
    assert len(kwargs["input"]) == 2
    assert kwargs["input"][0] == {
        "type": "video",
        "uri": "https://files/vid1",
        "mime_type": "video/mp4",
        "resolution": "high",
        "processing": {
            "type": "static",
            "start_offset": "10.50s",
            "end_offset": "250.50s",
            "fps": 2.0,
        },
    }
    assert kwargs["input"][1] == {"type": "text", "text": "Audit every second."}
    assert mock_v1.interactions.get.call_count == 2
    mock_v1.interactions.get.assert_called_with("inter-999")


def test_gemini_gateway_neon_preserves_xhigh_and_generate_structured_text() -> None:
    settings = AivisSettings(gemini_api_key="secret-key")
    mock_v1 = MagicMock()
    expected = WindowWatchResponse(
        detected_game_title="Halo",
        window_summary="Summary.",
        beats=[_make_beat(0.0, 10.0)],
    )
    mock_v1.interactions.create.return_value = SimpleNamespace(
        id="inter-txt",
        status="completed",
        output_text=expected.model_dump_json(),
    )

    gw = GeminiGateway(settings, v1_client=mock_v1, poll_interval_sec=0.0)
    res = gw.generate_structured_text(
        model="gemini-4-neon",
        prompt="Generate shortlist.",
        schema_cls=WindowWatchResponse,
        thinking_level="xhigh",
    )
    assert res == expected
    kwargs = mock_v1.interactions.create.call_args.kwargs
    assert kwargs["generation_config"] == {"thinking_level": "xhigh"}
    assert kwargs["response_format"]["mime_type"] == "application/json"
    assert kwargs["input"] == [{"type": "text", "text": "Generate shortlist."}]


def test_gemini_gateway_decisions_canary_and_clip_scoring_v1beta() -> None:
    settings = AivisSettings(gemini_api_key="secret-key")
    mock_v1beta = MagicMock()

    # 1) verify_canary_frame (noul)
    mock_v1beta.decisions.create.return_value = SimpleNamespace(
        answers={"anchor_matches_frame": SimpleNamespace(noul=0.88, confidence=0.92)}
    )
    anchor = VisualProofAnchor(
        offset_sec=42.5,
        hud_or_onscreen_text="HP 75 | Round 4",
        visible_entities_and_gear="Shotgun and glowing crate",
        environment_and_lighting="Warehouse interior warm sodium lights",
    )

    with patch("aivis.gemini.client.genai.Client", return_value=mock_v1beta) as mock_cls:
        gw = GeminiGateway(settings)
        prob, conf = gw.verify_canary_frame(
            jpeg_bytes=b"\xff\xd8\xffFAKE",
            timestamp_sec=42.5,
            anchor=anchor,
            detected_game="CS2",
        )

    mock_cls.assert_called_once_with(
        api_key="secret-key", http_options={"api_version": "v1beta"}
    )
    assert (prob, conf) == (0.88, 0.92)
    canary_kwargs = mock_v1beta.decisions.create.call_args.kwargs
    assert canary_kwargs["model"] == "gemini-decision-1"
    assert canary_kwargs["input"][0] == {
        "type": "image",
        "data": base64.b64encode(b"\xff\xd8\xffFAKE").decode("ascii"),
        "mime_type": "image/jpeg",
        "resolution": "high",
    }
    assert canary_kwargs["input"][1]["type"] == "text"
    q = canary_kwargs["questions"]["anchor_matches_frame"]
    assert q["type"] == "noul"
    assert "true_description" in q["criteria"]
    assert "false_description" in q["criteria"]

    # 2) score_candidate_clip (5-axis score rubric)
    mock_v1beta.decisions.create.reset_mock()
    mock_v1beta.decisions.create.return_value = SimpleNamespace(
        answers={
            "scenario_relevance": SimpleNamespace(score=4.0, confidence=0.95),  # 100
            "virality_potential": SimpleNamespace(score=3.0, confidence=0.85),  # 75
            "hook_strength_first_2s": SimpleNamespace(score=2.0, confidence=0.80),  # 50
            "visual_clarity": SimpleNamespace(score=4.0, confidence=0.90),  # 100
            "audio_reaction_energy": SimpleNamespace(score=1.0, confidence=0.75),  # 25
        }
    )

    scores = gw.score_candidate_clip(
        file_uri="https://files/vid1",
        mime_type="video/mp4",
        start_sec=30.0,
        end_sec=45.0,
        scenario_prompt="crazy clutches",
        clip_summary="1v4 clutch defuse",
    )

    score_kwargs = mock_v1beta.decisions.create.call_args.kwargs
    assert score_kwargs["model"] == "gemini-decision-1"
    assert score_kwargs["input"][0] == {
        "type": "video",
        "uri": "https://files/vid1",
        "mime_type": "video/mp4",
        "resolution": "low",
        "processing": {
            "type": "static",
            "start_offset": "30.00s",
            "end_offset": "45.00s",
            "fps": 2.0,
        },
    }
    assert score_kwargs["input"][1]["type"] == "text"
    questions = score_kwargs["questions"]
    assert set(questions.keys()) == {
        "scenario_relevance",
        "virality_potential",
        "hook_strength_first_2s",
        "visual_clarity",
        "audio_reaction_energy",
    }
    for q_def in questions.values():
        assert q_def["type"] == "score"
        assert len(q_def["criteria"]) == 5

    # Weighted composite: 100*0.35 + 75*0.25 + 50*0.20 + 100*0.10 + 25*0.10 = 76.25
    assert scores.scenario_relevance == pytest.approx(100.0)
    assert scores.virality_potential == pytest.approx(75.0)
    assert scores.hook_strength_first_2s == pytest.approx(50.0)
    assert scores.visual_clarity == pytest.approx(100.0)
    assert scores.audio_reaction_energy == pytest.approx(25.0)
    assert scores.composite_score == pytest.approx(76.25)
    assert scores.mean_confidence == pytest.approx((0.95 + 0.85 + 0.80 + 0.90 + 0.75) / 5.0)


def test_gemini_gateway_file_upload_polling_and_cache_reuse(tmp_path: Path) -> None:
    settings = AivisSettings(gemini_api_key="secret-key")
    mock_v1 = MagicMock()
    media_file = tmp_path / "sample.mp4"
    media_file.write_bytes(b"video-bytes")

    processing_state = SimpleNamespace(name="PROCESSING")
    active_state = SimpleNamespace(name="ACTIVE")

    mock_v1.files.upload.return_value = SimpleNamespace(
        name="files/vid-01",
        uri="https://files/vid-01",
        mime_type="video/mp4",
        state=processing_state,
    )
    mock_v1.files.get.side_effect = [
        SimpleNamespace(
            name="files/vid-01",
            uri="https://files/vid-01",
            mime_type="video/mp4",
            state=active_state,
        ),
        SimpleNamespace(
            name="files/vid-01",
            uri="https://files/vid-01",
            mime_type="video/mp4",
            state=active_state,
        ),
    ]

    cache: dict[str, GeminiFileLease] = {}
    gw = GeminiGateway(settings, v1_client=mock_v1, file_poll_interval_sec=0.0)

    lease1 = gw.ensure_file_uploaded(media_file, "fp-abc", cache)
    assert lease1.file_name == "files/vid-01"
    assert lease1.file_uri == "https://files/vid-01"
    assert "fp-abc" in cache
    assert mock_v1.files.upload.call_count == 1

    # Second call with valid cached lease reuses without re-uploading
    lease2 = gw.ensure_file_uploaded(media_file, "fp-abc", cache)
    assert lease2 == lease1
    assert mock_v1.files.upload.call_count == 1

    # Expired lease triggers fresh upload
    cache["fp-abc"] = lease1.model_copy(
        update={"expires_at_utc": datetime.now(UTC) - timedelta(hours=1)}
    )
    mock_v1.files.upload.return_value = SimpleNamespace(
        name="files/vid-02",
        uri="https://files/vid-02",
        mime_type="video/mp4",
        state=active_state,
    )
    lease3 = gw.ensure_file_uploaded(media_file, "fp-abc", cache)
    assert lease3.file_name == "files/vid-02"
    assert mock_v1.files.upload.call_count == 2


def test_gemini_gateway_retries_transient_server_error_and_ping() -> None:
    settings = AivisSettings(gemini_api_key="secret-key")
    mock_v1 = MagicMock()
    transient_err = errors.ServerError(503, {"error": {"message": "Service unavailable"}})
    mock_v1.interactions.create.side_effect = [
        transient_err,
        SimpleNamespace(output_text="OK"),
    ]

    gw = GeminiGateway(
        settings,
        v1_client=mock_v1,
        retry_attempts=3,
        retry_min_wait_sec=0.0,
        retry_max_wait_sec=0.0,
    )
    ok, msg = gw.ping()
    assert ok is True
    assert "OK" in msg
    assert mock_v1.interactions.create.call_count == 2

    # Missing key returns (False, ...)
    gw_no_key = GeminiGateway(AivisSettings(gemini_api_key=None))
    ok_missing, msg_missing = gw_no_key.ping()
    assert ok_missing is False
    assert "GEMINI_API_KEY" in msg_missing


def test_gate_b_threshold_edge_cases() -> None:
    """Verify Gate B exact pass/fail rules for 3-canary and <=2-canary windows."""
    from aivis.models.index import CanaryCheckResult
    from aivis.pipeline.verifier import _evaluate_gate_b

    settings = AivisSettings(canary_min_pass_prob=0.75, canary_hard_fail_prob=0.50)
    anchor = _make_beat(0.0, 12.0).proof_anchor

    def _c(prob: float) -> CanaryCheckResult:
        return CanaryCheckResult(
            timestamp_sec=6.0,
            stratum="early_mid",
            claimed_anchor=anchor,
            match_probability=prob,
            confidence=0.9,
            passed=prob >= settings.canary_min_pass_prob,
        )

    assert _evaluate_gate_b([], settings) is False
    # 3 canaries: 0 hard fails, 1 soft fail -> PASS
    assert _evaluate_gate_b([_c(0.92), _c(0.81), _c(0.62)], settings) is True
    # 3 canaries: 0 hard fails, 2 soft fails -> FAIL
    assert _evaluate_gate_b([_c(0.92), _c(0.70), _c(0.62)], settings) is False
    # 3 canaries: 1 hard fail (< 0.50) -> FAIL
    assert _evaluate_gate_b([_c(0.95), _c(0.90), _c(0.49)], settings) is False
    # <= 2 canaries: all must be >= 0.75
    assert _evaluate_gate_b([_c(0.90), _c(0.76)], settings) is True
    assert _evaluate_gate_b([_c(0.90), _c(0.74)], settings) is False
    assert _evaluate_gate_b([_c(0.80)], settings) is True
    assert _evaluate_gate_b([_c(0.70)], settings) is False


def test_gemini_gateway_does_not_retry_400_client_error() -> None:
    settings = AivisSettings(gemini_api_key="secret-key")
    mock_v1 = MagicMock()
    mock_v1.interactions.create.side_effect = errors.ClientError(
        400, {"error": {"message": "INVALID_ARGUMENT"}}
    )
    gw = GeminiGateway(
        settings,
        v1_client=mock_v1,
        retry_attempts=4,
        retry_min_wait_sec=0.0,
        retry_max_wait_sec=0.0,
    )
    with pytest.raises(errors.ClientError):
        gw.generate_structured_text(
            model="gemini-4-hydrogen",
            prompt="Bad prompt",
            schema_cls=WindowWatchResponse,
        )
    assert mock_v1.interactions.create.call_count == 1


def test_subscription_resumes_only_verified_windows_after_interruption(tmp_path: Path) -> None:
    from aivis.pipeline.verifier import verified_index

    calls = []
    settings = AivisSettings(
        cache_dir=tmp_path,
        gemini_backend="antigravity",
        window_sec=30,
        window_overlap_sec=0,
        max_concurrency=1,
        max_escalation_attempts=0,
    )
    gateway = MagicMock(spec=GeminiGatewayProtocol)

    def watch(**kwargs: Any) -> WindowWatchResponse:
        start = kwargs["start_sec"]
        calls.append(start)
        if len(calls) == 2:
            raise TimeoutError("interrupted window")
        return WindowWatchResponse(
            detected_game_title="Test",
            window_summary="Test segment",
            beats=_make_contiguous_beats(start, kwargs["end_sec"]),
        )

    gateway.analyze_video_window.side_effect = watch
    gateway.verify_canary_frame.return_value = (0.95, 0.9)

    def run(force: bool = False):
        return watch_and_verify_video(
            _make_media_entry(60.0),
            _make_lease(),
            gateway,
            settings.model_copy(update={"force_rewatch": force}),
            frame_extractor=lambda *_: b"frame",
        )

    with pytest.raises(TimeoutError):
        run()
    assert len(list((tmp_path / "windows").glob("*.json"))) == 1
    assert verified_index(run())
    assert calls == [0, 30, 30]
    gateway.verify_canary_frame.return_value = (0.1, 0.9)
    assert not verified_index(run(force=True))
    assert not list((tmp_path / "windows").glob("*.json"))
    assert not verified_index(run())
    assert calls == [0, 30, 30, 0, 30, 0, 30]

    gateway.verify_canary_frame.return_value = (0.95, 0.9)
    for bad_plan in [[], [(0, 30)], [(0, 20), (22, 60)], [(0, 61)]]:
        with pytest.raises(ValueError, match="plan"):
            watch_and_verify_video(
                _make_media_entry(60.0), _make_lease(), gateway, settings, window_plan=bad_plan
            )
    assert len(calls) == 7
    result = watch_and_verify_video(
        _make_media_entry(60.0), _make_lease(), gateway, settings,
        frame_extractor=lambda *_: b"frame",
        window_plan=[(0, 30), (30, 45), (45, 60)],
    )
    assert verified_index(result)
    assert calls[-3:] == [0, 30, 45]
