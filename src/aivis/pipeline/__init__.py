"""AIVIS Stage 1 watching and anti-cheat verification pipeline."""

from aivis.pipeline.verifier import (
    audit_window_coverage,
    select_canary_targets,
    watch_and_verify_video,
)
from aivis.pipeline.watcher import (
    build_watch_prompt,
    compute_watch_windows,
    stitch_window_beats,
    watch_window,
)

__all__ = [
    "audit_window_coverage",
    "build_watch_prompt",
    "compute_watch_windows",
    "select_canary_targets",
    "stitch_window_beats",
    "watch_and_verify_video",
    "watch_window",
]
