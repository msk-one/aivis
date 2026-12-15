"""Real FFmpeg / FFprobe integration and unit tests for aivis.media."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from aivis.media import (
    FFmpegError,
    create_synthetic_gaming_vod,
    cut_master_clip,
    detect_nvenc,
    ensure_analysis_proxy,
    extract_canary_frame_jpeg,
    ffmpeg_version,
    ffprobe_version,
    probe_video,
)
from aivis.media.ffmpeg import _parse_rational_fps


def test_ffmpeg_and_ffprobe_versions() -> None:
    ff_ok, ff_line = ffmpeg_version()
    fp_ok, fp_line = ffprobe_version()

    assert ff_ok is True
    assert "ffmpeg" in ff_line.lower()
    assert fp_ok is True
    assert "ffprobe" in fp_line.lower()


def test_detect_nvenc_is_cached_bool() -> None:
    detect_nvenc.cache_clear()
    first = detect_nvenc()
    second = detect_nvenc()

    assert isinstance(first, bool)
    assert second == first
    assert detect_nvenc.cache_info().hits >= 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("60000/1001", 60000 / 1001),
        ("30/1", 30.0),
        ("60", 60.0),
        ("29.97", 29.97),
        ("0/0", 0.0),
        ("30/0", 0.0),
        ("0/1", 0.0),
        ("-30/1", 0.0),
        ("N/A", 0.0),
        ("", 0.0),
        (None, 0.0),
    ],
)
def test_parse_rational_fps(raw: str | None, expected: float) -> None:
    assert _parse_rational_fps(raw) == pytest.approx(expected, rel=1e-6)


def test_probe_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FFmpegError):
        probe_video(tmp_path / "does_not_exist.mp4")


def test_synthetic_and_probe_zero_one_two_audio_tracks(tmp_path: Path) -> None:
    vid_0 = create_synthetic_gaming_vod(
        tmp_path / "vod_0audio.mp4",
        duration_sec=4.0,
        width=1280,
        height=720,
        fps=30,
        audio_tracks=0,
    )
    vid_1 = create_synthetic_gaming_vod(
        tmp_path / "vod_1audio.mp4",
        duration_sec=4.0,
        width=1280,
        height=720,
        fps=30,
        audio_tracks=1,
    )
    vid_2 = create_synthetic_gaming_vod(
        tmp_path / "vod_2audio_60fps.mp4",
        duration_sec=6.0,
        width=1280,
        height=720,
        fps=60,
        audio_tracks=2,
    )

    p0 = probe_video(vid_0)
    assert p0.width == 1280
    assert p0.height == 720
    assert p0.fps == pytest.approx(30.0, abs=0.5)
    assert p0.duration_sec == pytest.approx(4.0, abs=0.25)
    assert p0.video_codec == "h264"
    assert p0.size_bytes > 0
    assert p0.audio_streams == []

    p1 = probe_video(vid_1)
    assert len(p1.audio_streams) == 1
    assert p1.audio_streams[0].audio_track_order == 0
    assert p1.audio_streams[0].channels == 2
    assert p1.audio_streams[0].sample_rate == 48000

    p2 = probe_video(vid_2)
    assert p2.fps == pytest.approx(60.0, abs=0.5)
    assert p2.duration_sec == pytest.approx(6.0, abs=0.25)
    assert len(p2.audio_streams) == 2
    assert [s.audio_track_order for s in p2.audio_streams] == [0, 1]


def test_ensure_analysis_proxy_fast_path_and_mixdown(tmp_path: Path) -> None:
    # 1) Fast-path for 720p 30fps <= 1 audio MP4
    raw_fast = create_synthetic_gaming_vod(
        tmp_path / "fast_1audio.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        fps=30,
        audio_tracks=1,
    )
    probe_fast = probe_video(raw_fast)
    proxy_target_fast = tmp_path / "proxies" / "fast_proxy.mp4"
    resolved_fast = ensure_analysis_proxy(raw_fast, probe_fast, proxy_target_fast)
    assert resolved_fast == raw_fast
    assert not proxy_target_fast.exists()

    # 2) Transcode + downmix for 60fps 2-audio video -> <=720p, <=30fps, 1 audio track
    raw_2a = create_synthetic_gaming_vod(
        tmp_path / "raw_1080p_60fps_2audio.mp4",
        duration_sec=4.0,
        width=1920,
        height=1080,
        fps=60,
        audio_tracks=2,
    )
    probe_2a = probe_video(raw_2a)
    proxy_2a = tmp_path / "proxies" / "proxy_2a.mp4"
    resolved_2a = ensure_analysis_proxy(raw_2a, probe_2a, proxy_2a, prefer_nvenc=True)

    assert resolved_2a == proxy_2a
    assert proxy_2a.exists() and proxy_2a.stat().st_size > 0

    proxy_probe = probe_video(proxy_2a)
    assert proxy_probe.height <= 720
    assert proxy_probe.fps <= 30.5
    assert len(proxy_probe.audio_streams) == 1
    assert proxy_probe.audio_streams[0].channels == 2

    # 3) Existing non-empty proxy is returned immediately without re-encoding
    mtime_before = proxy_2a.stat().st_mtime_ns
    resolved_cached = ensure_analysis_proxy(raw_2a, probe_2a, proxy_2a, prefer_nvenc=True)
    assert resolved_cached == proxy_2a
    assert proxy_2a.stat().st_mtime_ns == mtime_before


def test_ensure_analysis_proxy_zero_and_one_audio_transcode(tmp_path: Path) -> None:
    raw_0a = create_synthetic_gaming_vod(
        tmp_path / "raw_60fps_0audio.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        fps=60,
        audio_tracks=0,
    )
    probe_0a = probe_video(raw_0a)
    proxy_0a = ensure_analysis_proxy(
        raw_0a, probe_0a, tmp_path / "proxies" / "proxy_0a.mp4", prefer_nvenc=False
    )
    p0 = probe_video(proxy_0a)
    assert p0.fps <= 30.5
    assert p0.audio_streams == []

    raw_1a = create_synthetic_gaming_vod(
        tmp_path / "raw_60fps_1audio.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        fps=60,
        audio_tracks=1,
    )
    probe_1a = probe_video(raw_1a)
    proxy_1a = ensure_analysis_proxy(
        raw_1a, probe_1a, tmp_path / "proxies" / "proxy_1a.mp4", prefer_nvenc=False
    )
    p1 = probe_video(proxy_1a)
    assert p1.fps <= 30.5
    assert len(p1.audio_streams) == 1


def test_nvenc_runtime_fallback_to_libx264(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = create_synthetic_gaming_vod(
        tmp_path / "raw_fallback.mp4",
        duration_sec=3.0,
        width=1280,
        height=720,
        fps=60,
        audio_tracks=1,
    )
    probe = probe_video(raw)
    proxy_out = tmp_path / "proxies" / "fallback_proxy.mp4"

    monkeypatch.setattr("aivis.media.ffmpeg.detect_nvenc", lambda: True)
    real_run = subprocess.run
    seen_codecs: list[str] = []

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if "h264_nvenc" in cmd:
            seen_codecs.append("h264_nvenc")
            return subprocess.CompletedProcess(
                args=cmd, returncode=1, stdout="", stderr="simulated nvenc failure"
            )
        if "libx264" in cmd:
            seen_codecs.append("libx264")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("aivis.media.ffmpeg.subprocess.run", fake_run)

    out = ensure_analysis_proxy(raw, probe, proxy_out, prefer_nvenc=True)
    assert out == proxy_out
    assert proxy_out.exists() and proxy_out.stat().st_size > 0
    assert seen_codecs == ["h264_nvenc", "libx264"]


def test_extract_canary_frame_jpeg_and_clamping(tmp_path: Path) -> None:
    raw = create_synthetic_gaming_vod(
        tmp_path / "canary_src.mp4",
        duration_sec=4.0,
        width=640,
        height=360,
        fps=30,
        audio_tracks=0,
    )
    probe = probe_video(raw)

    mid_jpg = extract_canary_frame_jpeg(raw, timestamp_sec=2.0, duration_sec=probe.duration_sec)
    assert mid_jpg[:2] == b"\xff\xd8"
    assert len(mid_jpg) > 1000

    # Negative timestamp clamps to 0.0
    neg_jpg = extract_canary_frame_jpeg(raw, timestamp_sec=-5.0, duration_sec=probe.duration_sec)
    assert neg_jpg[:2] == b"\xff\xd8"

    # Past-EOF timestamp clamps to duration_sec - 0.1
    eof_jpg = extract_canary_frame_jpeg(raw, timestamp_sec=999.0, duration_sec=probe.duration_sec)
    assert eof_jpg[:2] == b"\xff\xd8"

    with pytest.raises(FFmpegError):
        extract_canary_frame_jpeg(tmp_path / "missing.mp4", timestamp_sec=1.0)


def test_cut_master_clip_handles_clamping_and_stems(tmp_path: Path) -> None:
    raw = create_synthetic_gaming_vod(
        tmp_path / "master_2audio_60fps.mp4",
        duration_sec=10.0,
        width=1280,
        height=720,
        fps=60,
        audio_tracks=2,
    )
    probe = probe_video(raw)
    clips_dir = tmp_path / "run_001" / "clips"
    stems_dir = clips_dir / "stems"

    # 1) Interior cut with full pre & post handles + 2 standalone .m4a stems
    out_mid = clips_dir / "clip_001.mp4"
    timings, stems = cut_master_clip(
        raw_path=raw,
        probe=probe,
        action_start_sec=3.0,
        peak_sec=4.5,
        action_end_sec=6.0,
        handle_pre_sec=0.5,
        handle_post_sec=0.5,
        out_mp4=out_mid,
        stems_dir=stems_dir,
        clip_id="clip_001",
        cq_or_crf=18,
        prefer_nvenc=True,
    )

    assert timings == {
        "source_cut_start_sec": 2.5,
        "source_cut_end_sec": 6.5,
        "clip_duration_sec": 4.0,
        "handle_pre_sec": 0.5,
        "handle_post_sec": 0.5,
        "in_clip_action_start_sec": 0.5,
        "in_clip_peak_sec": 2.0,
        "in_clip_action_end_sec": 3.5,
    }
    assert out_mid.exists() and out_mid.stat().st_size > 0

    cut_probe = probe_video(out_mid)
    assert cut_probe.duration_sec == pytest.approx(4.0, abs=0.2)
    assert len(cut_probe.audio_streams) == 2

    assert len(stems) == 2
    for k, stem in enumerate(stems):
        assert stem.track_order == k
        assert stem.codec == "aac"
        assert stem.channels == 2
        assert stem.stem_relpath == f"clips/stems/clip_001_track{k}.m4a"
        stem_file = stems_dir / f"clip_001_track{k}.m4a"
        assert stem_file.exists() and stem_file.stat().st_size > 0

    # 2) Start boundary clamping (action_start=0.2, handle_pre=0.5 -> cut_start=0.0, handle_pre=0.2)
    out_start = clips_dir / "clip_002.mp4"
    t_start, _ = cut_master_clip(
        raw_path=raw,
        probe=probe,
        action_start_sec=0.2,
        peak_sec=1.5,
        action_end_sec=2.5,
        handle_pre_sec=0.5,
        handle_post_sec=0.5,
        out_mp4=out_start,
        stems_dir=None,
        clip_id="clip_002",
        prefer_nvenc=False,
    )
    assert t_start["source_cut_start_sec"] == 0.0
    assert t_start["handle_pre_sec"] == 0.2
    assert t_start["in_clip_action_start_sec"] == 0.2
    assert t_start["in_clip_peak_sec"] == 1.5
    assert t_start["in_clip_action_end_sec"] == 2.5
    assert t_start["handle_post_sec"] == 0.5

    # 3) End boundary clamping
    dur = probe.duration_sec
    out_end = clips_dir / "clip_003.mp4"
    t_end, _ = cut_master_clip(
        raw_path=raw,
        probe=probe,
        action_start_sec=dur - 2.5,
        peak_sec=dur - 1.0,
        action_end_sec=dur - 0.2,
        handle_pre_sec=0.5,
        handle_post_sec=0.5,
        out_mp4=out_end,
        stems_dir=None,
        clip_id="clip_003",
        prefer_nvenc=False,
    )
    assert t_end["source_cut_end_sec"] == round(dur, 3)
    assert t_end["handle_post_sec"] == pytest.approx(0.2, abs=0.005)
    assert t_end["handle_pre_sec"] == 0.5


def test_cut_master_clip_zero_and_single_audio_tracks(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    stems_dir = clips_dir / "stems"

    # 0 audio tracks
    raw_0 = create_synthetic_gaming_vod(
        tmp_path / "zero_audio.mp4",
        duration_sec=5.0,
        width=640,
        height=360,
        fps=30,
        audio_tracks=0,
    )
    p0 = probe_video(raw_0)
    out_0 = clips_dir / "clip_0a.mp4"
    _, stems_0 = cut_master_clip(
        raw_path=raw_0,
        probe=p0,
        action_start_sec=1.0,
        peak_sec=2.0,
        action_end_sec=3.0,
        handle_pre_sec=0.5,
        handle_post_sec=0.5,
        out_mp4=out_0,
        stems_dir=stems_dir,
        clip_id="clip_0a",
        prefer_nvenc=False,
    )
    assert stems_0 == []
    assert probe_video(out_0).audio_streams == []

    # 1 audio track -> AudioStemExport created with stem_relpath=None, no .m4a extracted
    raw_1 = create_synthetic_gaming_vod(
        tmp_path / "one_audio.mp4",
        duration_sec=5.0,
        width=640,
        height=360,
        fps=30,
        audio_tracks=1,
    )
    p1 = probe_video(raw_1)
    out_1 = clips_dir / "clip_1a.mp4"
    _, stems_1 = cut_master_clip(
        raw_path=raw_1,
        probe=p1,
        action_start_sec=1.0,
        peak_sec=2.0,
        action_end_sec=3.0,
        handle_pre_sec=0.5,
        handle_post_sec=0.5,
        out_mp4=out_1,
        stems_dir=stems_dir,
        clip_id="clip_1a",
        prefer_nvenc=False,
    )
    assert len(stems_1) == 1
    assert stems_1[0].track_order == 0
    assert stems_1[0].stem_relpath is None
    assert not (stems_dir / "clip_1a_track0.m4a").exists()

    # Invalid cut range raises FFmpegError
    with pytest.raises(FFmpegError):
        cut_master_clip(
            raw_path=raw_1,
            probe=p1,
            action_start_sec=4.0,
            peak_sec=3.5,
            action_end_sec=2.0,
            handle_pre_sec=0.0,
            handle_post_sec=0.0,
            out_mp4=clips_dir / "bad.mp4",
            stems_dir=None,
            clip_id="bad",
            prefer_nvenc=False,
        )


def test_probe_video_leading_dash_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dash_vid = create_synthetic_gaming_vod(
        tmp_path / "-dash_clip.mp4",
        duration_sec=2.0,
        width=640,
        height=360,
        fps=30,
        audio_tracks=1,
    )
    assert dash_vid.name == "-dash_clip.mp4"

    # Probe using a relative path starting with '-' to verify ffprobe '-i' defense.
    monkeypatch.chdir(tmp_path)
    meta = probe_video(Path("-dash_clip.mp4"))
    assert meta.width == 640
    assert meta.height == 360
    assert meta.duration_sec == pytest.approx(2.0, abs=0.25)
    assert len(meta.audio_streams) == 1
