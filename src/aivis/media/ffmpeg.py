"""FFmpeg / FFprobe media inspection, analysis proxy, canary frame, and master clip utilities."""

from __future__ import annotations

import functools
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from aivis.models.catalog import AudioStemExport
from aivis.models.media import AudioStreamMeta, VideoProbeMeta

PROXY_MAX_SIZE_BYTES = 80_000_000
PROXY_MAX_HEIGHT = 720
PROXY_MAX_FPS = 31.0
PROXY_TARGET_FPS = 30.0


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg or ffprobe command fails or produces invalid output."""


def _run_subprocess(
    cmd: list[str],
    *,
    text: bool = True,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[Any]:
    """Execute a subprocess safely without shell=True."""
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=text,
            check=False,
            shell=False,
            timeout=timeout,
        )
    except OSError as exc:
        raise FFmpegError(f"Failed to execute {cmd[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"Command timed out after {timeout}s: {' '.join(cmd)}") from exc


def _first_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _tool_version(binary: str) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [binary, "-version"],
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=15.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)

    line = _first_line(proc.stdout) or _first_line(proc.stderr)
    return proc.returncode == 0, line


def ffmpeg_version() -> tuple[bool, str]:
    """Return ``(ok, first_line)`` from ``ffmpeg -version``."""
    return _tool_version("ffmpeg")


def ffprobe_version() -> tuple[bool, str]:
    """Return ``(ok, first_line)`` from ``ffprobe -version``."""
    return _tool_version("ffprobe")


@functools.lru_cache(maxsize=1)
def detect_nvenc() -> bool:
    """Probe whether ``h264_nvenc`` hardware encoding works on this machine."""
    # Note: NVIDIA NVENC enforces a minimum frame dimension (typically 145x49 or 256x256
    # depending on driver/SDK), so 256x256 avoids false negatives on supported GPUs.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=20.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def _parse_rational_fps(raw: str | None) -> float:
    """Safely parse FFprobe rational frame rate strings like ``'60000/1001'`` or ``'0/0'``."""
    if not raw:
        return 0.0
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return 0.0
    if "/" in text:
        num_s, _, den_s = text.partition("/")
        try:
            num = float(num_s)
            den = float(den_s)
        except ValueError:
            return 0.0
        if den <= 0.0 or num <= 0.0:
            return 0.0
        return num / den
    try:
        val = float(text)
    except ValueError:
        return 0.0
    return val if val > 0.0 else 0.0


def _parse_nonneg_float(raw: Any, default: float = 0.0) -> float:
    if raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return val if val >= 0.0 else default


def _parse_nonneg_int(raw: Any, default: int = 0) -> int:
    if raw is None:
        return default
    try:
        val = int(float(raw))
    except (TypeError, ValueError):
        return default
    return val if val >= 0 else default


def _extract_stream_tag(stream: dict[str, Any]) -> str | None:
    tags = stream.get("tags")
    if not isinstance(tags, dict):
        return None
    for key in ("title", "TITLE"):
        val = tags.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    handler = tags.get("handler_name")
    if isinstance(handler, str) and handler.strip() and handler.strip() != "SoundHandler":
        return handler.strip()
    lang = tags.get("language")
    if isinstance(lang, str) and lang.strip() and lang.strip().lower() != "und":
        return lang.strip()
    return None


def probe_video(path: Path) -> VideoProbeMeta:
    """Inspect a local video file with ``ffprobe`` and return structured ``VideoProbeMeta``."""
    video_path = Path(path)
    if not video_path.exists():
        raise FFmpegError(f"Video file does not exist: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-i",
        str(video_path),
    ]
    proc = _run_subprocess(cmd, text=True, timeout=120.0)
    if proc.returncode != 0:
        raise FFmpegError(
            f"ffprobe failed (exit {proc.returncode}) for {video_path}: {proc.stderr.strip()}"
        )

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"Failed to parse ffprobe JSON for {video_path}: {exc}") from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    primary_video: dict[str, Any] | None = None
    for s in video_streams:
        disposition = s.get("disposition") or {}
        if not disposition.get("attached_pic"):
            primary_video = s
            break
    if primary_video is None and video_streams:
        primary_video = video_streams[0]
    if primary_video is None:
        raise FFmpegError(f"No video stream found in {video_path}")

    fps = _parse_rational_fps(primary_video.get("avg_frame_rate"))
    if fps <= 0.0:
        fps = _parse_rational_fps(primary_video.get("r_frame_rate"))

    duration_sec = _parse_nonneg_float(fmt.get("duration"), default=-1.0)
    if duration_sec < 0.0:
        duration_sec = _parse_nonneg_float(primary_video.get("duration"), default=0.0)

    width = _parse_nonneg_int(primary_video.get("width"), default=0)
    height = _parse_nonneg_int(primary_video.get("height"), default=0)
    video_codec = str(primary_video.get("codec_name") or "unknown")

    fallback_size = video_path.stat().st_size if video_path.exists() else 0
    size_bytes = _parse_nonneg_int(fmt.get("size"), default=fallback_size)
    if size_bytes == 0 and fallback_size > 0:
        size_bytes = fallback_size

    bit_rate = _parse_nonneg_int(fmt.get("bit_rate"), default=0)
    if bit_rate == 0:
        bit_rate = _parse_nonneg_int(primary_video.get("bit_rate"), default=0)

    audio_streams: list[AudioStreamMeta] = []
    audio_order = 0
    for idx, s in enumerate(streams):
        if s.get("codec_type") != "audio":
            continue
        channels = _parse_nonneg_int(s.get("channels"), default=2)
        if channels == 0:
            channels = 2
        sample_rate = _parse_nonneg_int(s.get("sample_rate"), default=48000)
        if sample_rate == 0:
            sample_rate = 48000
        audio_streams.append(
            AudioStreamMeta(
                stream_index=_parse_nonneg_int(s.get("index"), default=idx),
                audio_track_order=audio_order,
                codec_name=str(s.get("codec_name") or "unknown"),
                channels=channels,
                sample_rate=sample_rate,
                title_or_tag=_extract_stream_tag(s),
            )
        )
        audio_order += 1

    return VideoProbeMeta(
        duration_sec=duration_sec,
        width=width,
        height=height,
        fps=fps,
        video_codec=video_codec,
        size_bytes=size_bytes,
        bit_rate=bit_rate,
        audio_streams=audio_streams,
    )


def _format_fps(fps: float) -> str:
    formatted = f"{fps:.3f}".rstrip("0").rstrip(".")
    return formatted or "30"


def _cleanup_file(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _run_encode_with_fallback(
    build_cmd: Any,
    tmp_out: Path,
    prefer_nvenc: bool,
    context_label: str,
) -> None:
    """Run an FFmpeg encode using NVENC when preferred & available, falling back to libx264."""
    use_nvenc = prefer_nvenc and detect_nvenc()
    codecs_to_try = [True, False] if use_nvenc else [False]

    last_error = ""
    for attempt_nvenc in codecs_to_try:
        _cleanup_file(tmp_out)
        cmd = build_cmd(attempt_nvenc)
        proc = _run_subprocess(cmd, text=True)
        if proc.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
            return
        last_error = proc.stderr.strip() or f"exit code {proc.returncode}"
        _cleanup_file(tmp_out)

    raise FFmpegError(f"FFmpeg {context_label} failed: {last_error}")


def ensure_analysis_proxy(
    raw_path: Path,
    probe: VideoProbeMeta,
    proxy_out: Path,
    prefer_nvenc: bool = True,
) -> Path:
    """Return a Gemini-ready analysis MP4 (<=720p, <=30fps, <=1 mixed audio track).

    Fast-paths directly to ``raw_path`` when it already satisfies size, resolution,
    frame rate, audio-track, and MP4 container constraints.
    """
    src_path = Path(raw_path)
    out_path = Path(proxy_out)

    if (
        probe.size_bytes <= PROXY_MAX_SIZE_BYTES
        and probe.height <= PROXY_MAX_HEIGHT
        and probe.fps <= PROXY_MAX_FPS
        and len(probe.audio_streams) <= 1
        and src_path.suffix.lower() == ".mp4"
    ):
        return src_path

    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    if not src_path.exists():
        raise FFmpegError(f"Source video does not exist: {src_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.mp4")

    target_fps = min(PROXY_TARGET_FPS, probe.fps if probe.fps > 0.0 else PROXY_TARGET_FPS)
    fps_str = _format_fps(target_fps)
    vf_expr = f"scale=-2:'min(720,ih)',fps={fps_str}"
    audio_count = len(probe.audio_streams)

    def build_cmd(use_nvenc: bool) -> list[str]:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src_path),
        ]
        if audio_count == 0:
            cmd.extend(["-vf", vf_expr, "-map", "0:v:0", "-an"])
        elif audio_count == 1:
            cmd.extend(
                [
                    "-vf",
                    vf_expr,
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "aac",
                    "-ac",
                    "2",
                    "-b:a",
                    "128k",
                ]
            )
        else:
            audio_inputs = "".join(f"[0:a:{i}]" for i in range(audio_count))
            filter_complex = (
                f"[0:v:0]{vf_expr}[vout];"
                f"{audio_inputs}amix=inputs={audio_count}:duration=longest:normalize=0[aout]"
            )
            cmd.extend(
                [
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[vout]",
                    "-map",
                    "[aout]",
                    "-c:a",
                    "aac",
                    "-ac",
                    "2",
                    "-b:a",
                    "128k",
                ]
            )

        if use_nvenc:
            cmd.extend(["-c:v", "h264_nvenc", "-cq", "26", "-preset", "p2"])
        else:
            cmd.extend(["-c:v", "libx264", "-crf", "26", "-preset", "veryfast"])

        cmd.extend(["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_out.resolve())])
        return cmd

    _run_encode_with_fallback(
        build_cmd=build_cmd,
        tmp_out=tmp_out,
        prefer_nvenc=prefer_nvenc,
        context_label=f"proxy transcode for {src_path.name}",
    )

    os.replace(tmp_out, out_path)
    return out_path


def extract_canary_frame_jpeg(
    video_path: Path,
    timestamp_sec: float,
    duration_sec: float | None = None,
) -> bytes:
    """Extract a single JPEG frame at ``timestamp_sec`` for blind anti-cheat verification."""
    src_path = Path(video_path)
    if not src_path.exists():
        raise FFmpegError(f"Video file does not exist: {src_path}")

    max_ts = max(0.0, duration_sec - 0.1) if duration_sec is not None else timestamp_sec
    clamped_ts = max(0.0, min(timestamp_sec, max_ts))

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{clamped_ts:.3f}",
        "-i",
        str(src_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-",
    ]
    proc = _run_subprocess(cmd, text=False, timeout=120.0)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip() if proc.stderr else ""
        raise FFmpegError(
            f"Canary frame extraction failed at {clamped_ts:.3f}s for {src_path}: {err}"
        )

    data: bytes = proc.stdout or b""
    if len(data) < 2 or data[:2] != b"\xff\xd8":
        raise FFmpegError(
            f"Canary frame extraction returned invalid/empty JPEG ({len(data)} bytes) "
            f"at {clamped_ts:.3f}s for {src_path}"
        )
    return data


def _infer_audio_role(stream: AudioStreamMeta, total_tracks: int) -> str:
    tag = (stream.title_or_tag or "").lower()
    if any(k in tag for k in ("mic", "voice", "commentary", "discord", "comms", "chat", "vocal")):
        return "voice_or_mic"
    if any(k in tag for k in ("game", "desktop", "sfx", "system", "gameplay")):
        return "game_audio"
    if any(k in tag for k in ("music", "bgm", "spotify")):
        return "music"
    if total_tracks <= 1:
        return "mixed_or_primary"
    return f"track_{stream.audio_track_order}"


def _compute_stem_relpath(out_mp4: Path, stems_dir: Path, stem_filename: str) -> str:
    if stems_dir.name == "stems":
        return f"clips/stems/{stem_filename}"
    try:
        return (
            (stems_dir / stem_filename)
            .resolve()
            .relative_to(out_mp4.parent.parent.resolve())
            .as_posix()
        )
    except ValueError:
        return f"{stems_dir.name}/{stem_filename}"


def cut_master_clip(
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
    """Frame-accurately cut a master clip with handles and optional multi-track audio stems."""
    src_path = Path(raw_path)
    out_path = Path(out_mp4)
    stems_root = Path(stems_dir) if stems_dir is not None else None

    if not src_path.exists():
        raise FFmpegError(f"Source video does not exist: {src_path}")

    cut_start = max(0.0, action_start_sec - handle_pre_sec)
    cut_end = min(probe.duration_sec, action_end_sec + handle_post_sec)
    if cut_end <= cut_start:
        raise FFmpegError(
            f"Invalid master cut range for {clip_id}: "
            f"cut_start={cut_start:.3f}s >= cut_end={cut_end:.3f}s "
            f"(duration={probe.duration_sec:.3f}s)"
        )

    clip_duration = cut_end - cut_start
    timings: dict[str, float] = {
        "source_cut_start_sec": round(cut_start, 3),
        "source_cut_end_sec": round(cut_end, 3),
        "clip_duration_sec": round(clip_duration, 3),
        "handle_pre_sec": round(max(0.0, action_start_sec - cut_start), 3),
        "handle_post_sec": round(max(0.0, cut_end - action_end_sec), 3),
        "in_clip_action_start_sec": round(max(0.0, action_start_sec - cut_start), 3),
        "in_clip_peak_sec": round(max(0.0, min(clip_duration, peak_sec - cut_start)), 3),
        "in_clip_action_end_sec": round(
            max(0.0, min(clip_duration, action_end_sec - cut_start)), 3
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_path.with_suffix(".tmp.mp4")

    def build_master_cmd(use_nvenc: bool) -> list[str]:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{cut_start:.3f}",
            "-i",
            str(src_path),
            "-t",
            f"{clip_duration:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
        ]
        if use_nvenc:
            cmd.extend(["-c:v", "h264_nvenc", "-cq", str(cq_or_crf), "-preset", "p5"])
        else:
            cmd.extend(["-c:v", "libx264", "-crf", str(cq_or_crf), "-preset", "fast"])

        cmd.extend(
            [
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-movflags",
                "+faststart",
                str(tmp_mp4.resolve()),
            ]
        )
        return cmd

    _run_encode_with_fallback(
        build_cmd=build_master_cmd,
        tmp_out=tmp_mp4,
        prefer_nvenc=prefer_nvenc,
        context_label=f"master clip cut for {clip_id}",
    )
    os.replace(tmp_mp4, out_path)

    total_tracks = len(probe.audio_streams)
    should_extract_stems = total_tracks > 1 and stems_root is not None
    if should_extract_stems and stems_root is not None:
        stems_root.mkdir(parents=True, exist_ok=True)

    stem_exports: list[AudioStemExport] = []
    for stream in probe.audio_streams:
        k = stream.audio_track_order
        stem_relpath: str | None = None

        if should_extract_stems and stems_root is not None:
            stem_filename = f"{clip_id}_track{k}.m4a"
            stem_out = stems_root / stem_filename
            tmp_stem = stem_out.with_suffix(".tmp.m4a")
            _cleanup_file(tmp_stem)

            stem_cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{cut_start:.3f}",
                "-i",
                str(src_path),
                "-t",
                f"{clip_duration:.3f}",
                "-vn",
                "-map",
                f"0:a:{k}",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-movflags",
                "+faststart",
                str(tmp_stem.resolve()),
            ]
            proc = _run_subprocess(stem_cmd, text=True)
            if proc.returncode != 0 or not tmp_stem.exists() or tmp_stem.stat().st_size == 0:
                _cleanup_file(tmp_stem)
                raise FFmpegError(
                    f"Failed extracting audio stem track {k} for {clip_id}: {proc.stderr.strip()}"
                )
            os.replace(tmp_stem, stem_out)
            stem_relpath = _compute_stem_relpath(out_path, stems_root, stem_filename)

        stem_exports.append(
            AudioStemExport(
                track_order=k,
                inferred_role=_infer_audio_role(stream, total_tracks),
                codec="aac",
                channels=stream.channels,
                stem_relpath=stem_relpath,
            )
        )

    return timings, stem_exports
