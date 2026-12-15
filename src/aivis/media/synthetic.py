"""Synthetic gaming VOD generator for real FFmpeg integration testing."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from aivis.media.ffmpeg import FFmpegError


def create_synthetic_gaming_vod(
    out_path: Path,
    duration_sec: float = 12.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 60,
    audio_tracks: int = 2,
) -> Path:
    """Generate a real H.264 MP4 test video using FFmpeg ``lavfi`` sources.

    Produces ``testsrc2`` video plus ``audio_tracks`` distinct sine-wave stereo AAC
    tracks (440 Hz, 880 Hz, 1320 Hz, ...).
    """
    if duration_sec <= 0.0:
        raise ValueError(f"duration_sec must be > 0, got {duration_sec}")
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be > 0, got {width}x{height}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if audio_tracks < 0:
        raise ValueError(f"audio_tracks must be >= 0, got {audio_tracks}")

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dest.with_suffix(".tmp.mp4")
    if tmp_out.exists():
        tmp_out.unlink()

    cmd: list[str] = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec:.3f}",
    ]

    for track_idx in range(audio_tracks):
        freq_hz = 440 * (track_idx + 1)
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration_sec:.3f}",
            ]
        )

    cmd.extend(["-map", "0:v:0"])
    for track_idx in range(audio_tracks):
        cmd.extend(["-map", f"{track_idx + 1}:a:0"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
        ]
    )

    if audio_tracks == 0:
        cmd.append("-an")
    else:
        cmd.extend(["-c:a", "aac", "-ac", "2", "-ar", "48000", "-b:a", "128k"])
        for track_idx in range(audio_tracks):
            if audio_tracks >= 2 and track_idx == 0:
                title = "GameAudio"
            elif audio_tracks >= 2 and track_idx == 1:
                title = "StreamerMic"
            else:
                title = f"Track{track_idx}"
            cmd.extend([f"-metadata:s:a:{track_idx}", f"title={title}"])

    cmd.extend(["-movflags", "+faststart", str(tmp_out)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            shell=False,
        )
    except OSError as exc:
        raise FFmpegError(f"Failed to launch ffmpeg for synthetic VOD: {exc}") from exc

    if proc.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size == 0:
        if tmp_out.exists():
            tmp_out.unlink()
        raise FFmpegError(
            f"Synthetic VOD creation failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    os.replace(tmp_out, dest)
    return dest
