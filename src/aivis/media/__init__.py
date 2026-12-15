"""FFmpeg / FFprobe media processing and synthetic test media utilities."""

from aivis.media.ffmpeg import (
    FFmpegError,
    cut_master_clip,
    detect_nvenc,
    ensure_analysis_proxy,
    extract_canary_frame_jpeg,
    ffmpeg_version,
    ffprobe_version,
    probe_video,
)
from aivis.media.synthetic import create_synthetic_gaming_vod

__all__ = [
    "FFmpegError",
    "create_synthetic_gaming_vod",
    "cut_master_clip",
    "detect_nvenc",
    "ensure_analysis_proxy",
    "extract_canary_frame_jpeg",
    "ffmpeg_version",
    "ffprobe_version",
    "probe_video",
]
