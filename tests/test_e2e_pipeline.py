"""Full end-to-end integration test combining real FFmpeg, multi-subdirectory discovery, anti-cheat escalation, hybrid caching, and Astra 6.3 / Fable 5.2 export."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from aivis.config import AivisSettings
from aivis.media import create_synthetic_gaming_vod, probe_video
from aivis.models.catalog import (
    CalibratedClipScores,
    CandidateShortlistResponse,
    ClipCatalogManifest,
    FocalRegion9x16,
    RefinedClipAnalysis,
    ShortlistedCandidate,
    TranscriptSegment,
)
from aivis.models.index import MicroBeat, VisualProofAnchor, WindowWatchResponse
from aivis.models.media import GeminiFileLease
from aivis.pipeline.orchestrator import run_full_pipeline

T = TypeVar("T", bound=BaseModel)


class E2EFakeGeminiGateway:
    """Deterministic gateway simulating a skim on first attempt, then verified escalation & Carbon trim."""

    def __init__(self) -> None:
        self.upload_calls: list[str] = []
        self.watch_calls: list[tuple[str, str, float, float, float, str]] = []
        self.canary_calls: list[tuple[float, int]] = []
        self.refine_calls: list[tuple[str, float, float, float, str]] = []
        self.score_calls: list[tuple[str, float, float]] = []
        self._failed_first_canary = False
        self._file_uri_to_id: dict[str, str] = {}

    def ensure_file_uploaded(
        self,
        media_path: Path,
        fingerprint: str,
        cache: Any,
    ) -> GeminiFileLease:
        existing = cache.load_file_lease(fingerprint)
        if existing is not None:
            return existing
        self.upload_calls.append(fingerprint)
        uri = f"https://generativelanguage.googleapis.com/v1beta/files/{fingerprint}"
        lease = GeminiFileLease(
            fingerprint=fingerprint,
            file_name=f"files/{fingerprint}",
            file_uri=uri,
            mime_type="video/mp4",
            uploaded_at_utc=datetime.now(UTC),
            expires_at_utc=datetime.now(UTC) + timedelta(hours=47),
        )
        cache.save_file_lease(lease)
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
        schema_cls: type[T],
        thinking_level: str = "high",
        use_background: bool = True,
    ) -> T:
        if schema_cls is WindowWatchResponse:
            self.watch_calls.append((file_uri, model, start_sec, end_sec, fps, resolution))
            # Build clean contiguous 3s micro-beats across [start_sec, end_sec]
            beats: list[MicroBeat] = []
            cursor = start_sec
            beat_idx = 0
            while cursor < end_sec - 0.05:
                nxt = min(end_sec, round(cursor + 3.0, 2))
                mid = round((cursor + nxt) / 2.0, 2)
                is_peak = beat_idx == 1
                beats.append(
                    MicroBeat(
                        start_sec=round(cursor, 2),
                        end_sec=nxt,
                        is_active_gameplay=True,
                        summary=(
                            "Insane 1v3 clutch flick shot through smoke"
                            if is_peak
                            else f"Active tactical combat rotation segment {beat_idx}"
                        ),
                        event_tags=["clutch", "skill_shot"] if is_peak else ["tactical_setup"],
                        action_intensity=9 if is_peak else 4,
                        audio_reaction_intensity=8 if is_peak else 2,
                        speech_or_sfx_note="Let's go!! No way!" if is_peak else "Footsteps left",
                        proof_anchor=VisualProofAnchor(
                            offset_sec=mid,
                            hud_or_onscreen_text=f"HP 84 | AMMO {24 - beat_idx * 3}/30 | 01:{10 + beat_idx:02d}",
                            visible_entities_and_gear=f"Rifle skin #{beat_idx} aiming down corridor",
                            environment_and_lighting=f"Neon arena sector {beat_idx} warm rim light",
                        ),
                    )
                )
                cursor = nxt
                beat_idx += 1
            return WindowWatchResponse(
                detected_game_title="Apex Strike",
                window_summary="High-intensity arena gameplay with a standout clutch.",
                beats=beats,
            )  # type: ignore[return-value]

        if schema_cls is RefinedClipAnalysis:
            self.refine_calls.append((file_uri, start_sec, end_sec, fps, resolution))
            act_start = round(max(0.0, start_sec + 1.5), 2)
            act_end = round(min(end_sec, act_start + 4.0), 2)
            peak = round((act_start + act_end) / 2.0, 2)
            return RefinedClipAnalysis(
                reject_clip=False,
                action_start_sec=act_start,
                peak_sec=peak,
                action_end_sec=act_end,
                headline="Insane 1v3 Smoke Flick Clutch",
                visual_description="Player snaps through smoke for a clean triple elimination.",
                scenario_fit_rationale="Delivers an immediate visual hook and high-tension viral payoff.",
                editorial_hook_tags=["cold_open_hook", "climax_payoff"],
                pacing_curve="build_to_explosion",
                transcript=[
                    TranscriptSegment(
                        start_in_clip_sec=1.2,
                        end_in_clip_sec=2.6,
                        speaker_or_source="player",
                        text="No way I just hit that!",
                        tone_or_emotion="hyped",
                    )
                ],
                notable_sound_cues=["headshot dink", "crowd cheer"],
                game_title="Apex Strike",
                map_or_zone="Neon Foundry",
                loadout_or_character="Phantom Rifle",
                visual_tone="high_contrast_neon",
                focal_region_9x16=FocalRegion9x16(
                    center_x_norm=0.5,
                    center_y_norm=0.48,
                    recommended_crop_width_norm=0.3164,
                    has_facecam=True,
                    facecam_box_norm=[0.02, 0.72, 0.22, 0.96],
                    critical_hud_notes="Killfeed top-right; ammo bottom-right.",
                    reframing_advice="Center crosshair and place facecam inset at top.",
                ),
            )  # type: ignore[return-value]

        raise AssertionError(f"Unexpected schema_cls: {schema_cls}")

    def generate_structured_text(
        self,
        model: str,
        prompt: str,
        schema_cls: type[T],
        thinking_level: str = "high",
    ) -> T:
        assert schema_cls is CandidateShortlistResponse
        candidates: list[ShortlistedCandidate] = []
        # Extract every local_ file_id listed in prompt
        for line in prompt.splitlines():
            if "file_id=" in line:
                fid = line.split("file_id=")[1].split()[0].strip(",)`\"'")
                if fid and all(c.file_id != fid for c in candidates):
                    candidates.append(
                        ShortlistedCandidate(
                            file_id=fid,
                            approx_start_sec=2.5,
                            approx_end_sec=7.0,
                            initial_rationale="High intensity clutch beat",
                            expected_hook_tags=["cold_open_hook"],
                        )
                    )
        return CandidateShortlistResponse(candidates=candidates)  # type: ignore[return-value]

    def verify_canary_frame(
        self,
        jpeg_bytes: bytes,
        timestamp_sec: float,
        anchor: VisualProofAnchor,
        detected_game: str,
    ) -> tuple[float, float]:
        # Real FFmpeg must have produced valid JPEG bytes!
        assert jpeg_bytes.startswith(b"\xff\xd8")
        assert len(jpeg_bytes) > 500
        self.canary_calls.append((timestamp_sec, len(jpeg_bytes)))
        # Intentionally fail the very first canary to prove real self-healing escalation!
        if not self._failed_first_canary:
            self._failed_first_canary = True
            return 0.28, 0.72
        return 0.94, 0.94

    def score_candidate_clip(
        self,
        file_uri: str,
        mime_type: str,
        start_sec: float,
        end_sec: float,
        scenario_prompt: str,
        clip_summary: str,
    ) -> CalibratedClipScores:
        self.score_calls.append((file_uri, start_sec, end_sec))
        return CalibratedClipScores(
            composite_score=89.5,
            scenario_relevance=92.0,
            virality_potential=90.0,
            hook_strength_first_2s=88.0,
            visual_clarity=86.0,
            audio_reaction_energy=85.0,
            mean_confidence=0.93,
        )

    def ping(self) -> tuple[bool, str]:
        return True, "ok"


def test_full_end_to_end_multi_subdir_real_ffmpeg_and_hybrid_cache(tmp_path: Path) -> None:
    """Runs the complete Stage 1 pipeline end-to-end with real FFmpeg media across subdirectories."""
    media_root = tmp_path / "drive_mirror"
    sub_a = media_root / "Session_A"
    sub_b = media_root / "Session_B" / "Nested"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)

    # Video 1: 10s 60fps 2-track audio (forces NVENC/x264 proxy mixdown + multi-track .m4a stems!)
    vid1 = create_synthetic_gaming_vod(
        sub_a / "match1.mp4", duration_sec=10.0, width=1280, height=720, fps=60, audio_tracks=2
    )
    # Video 2: 9s 30fps 1-track audio inside nested subdirectory
    vid2 = create_synthetic_gaming_vod(
        sub_b / "clutch2.mp4", duration_sec=9.0, width=1280, height=720, fps=30, audio_tracks=1
    )
    assert vid1.exists() and vid2.exists()

    settings = AivisSettings(
        cache_dir=tmp_path / ".aivis_cache",
        runs_dir=tmp_path / "runs",
        handle_pre_sec=0.5,
        handle_post_sec=0.5,
        min_composite_score=50.0,
    )
    gateway = E2EFakeGeminiGateway()

    # Run 1: full Layer 1 watch + canary failure + self-healing escalation + Layer 2 + real FFmpeg cut
    run1_dir, manifest1 = run_full_pipeline(
        settings=settings,
        scenario_arg="Viral 1v3 clutch highlights with huge payoff for TikTok Shorts",
        local_dir=media_root,
        out_dir=tmp_path / "runs" / "run_one",
        recursive=True,
        gateway=gateway,
    )

    assert manifest1.total_source_videos == 2
    assert manifest1.all_videos_verified_100_percent is True
    assert len(manifest1.clips) == 2

    # Prove self-healing escalation ran on the first video's failed canary
    escalated_total = sum(c.escalated_windows_count for c in manifest1.source_certificates)
    assert escalated_total >= 1
    assert any(call[1] == settings.escalation_model for call in gateway.watch_calls)
    assert len(gateway.canary_calls) >= 3

    # Verify subdirectory preservation
    subfolders = {clip.source_subfolder for clip in manifest1.clips}
    assert "Session_A" in subfolders
    assert "Session_B/Nested" in subfolders

    # Verify exported artifacts & playable master clips + multi-track stems
    assert (run1_dir / "manifest.json").is_file()
    assert (run1_dir / "index.md").is_file()
    assert (run1_dir / "watch_audit.json").is_file()

    # Round-trip validate manifest.json
    loaded_manifest = ClipCatalogManifest.model_validate_json(
        (run1_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert len(loaded_manifest.clips) == 2

    audit_json = json.loads((run1_dir / "watch_audit.json").read_text(encoding="utf-8"))
    assert audit_json["all_videos_verified_100_percent"] is True
    assert len(audit_json["certificates"]) == 2

    index_md = (run1_dir / "index.md").read_text(encoding="utf-8")
    assert "Session_A/match1.mp4" in index_md
    assert "Session_B/Nested/clutch2.mp4" in index_md
    assert "Insane 1v3 Smoke Flick Clutch" in index_md
    assert "Handle Pre:" in index_md
    assert "9:16 Vertical Reframing:" in index_md

    for clip in manifest1.clips:
        clip_path = run1_dir / clip.clip_relpath
        assert clip_path.is_file()
        probed = probe_video(clip_path)
        assert abs(probed.duration_sec - clip.clip_duration_sec) < 0.35
        if clip.source_filename == "match1.mp4":
            assert len(probed.audio_streams) == 2
            assert len(clip.audio_tracks) == 2
            for stem in clip.audio_tracks:
                assert stem.stem_relpath is not None
                assert (run1_dir / stem.stem_relpath).is_file()

    # Run 2: Brand-new scenario prompt against same folder -> MUST hit Layer 1 cache (0 new watches/uploads!)
    watches_before = len(gateway.watch_calls)
    uploads_before = len(gateway.upload_calls)
    canaries_before = len(gateway.canary_calls)

    run2_dir, manifest2 = run_full_pipeline(
        settings=settings,
        scenario_arg="Different scenario: fastest aggressive plays for YouTube Shorts",
        local_dir=media_root,
        out_dir=tmp_path / "runs" / "run_two",
        recursive=True,
        gateway=gateway,
    )

    assert len(gateway.watch_calls) == watches_before  # Zero Pass 1 re-watching!
    assert len(gateway.upload_calls) == uploads_before  # Zero Gemini re-uploads!
    assert len(gateway.canary_calls) == canaries_before  # Cached 100% verified certificates reused!
    assert len(manifest2.clips) == 2
    assert (run2_dir / "index.md").is_file()
