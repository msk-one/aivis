"""Layer 1 static-window video watching and seam stitching."""

from __future__ import annotations

from aivis.gemini.client import GeminiGatewayProtocol
from aivis.models.index import MicroBeat, WindowWatchResponse
from aivis.models.media import GeminiFileLease

_MIN_TAIL_SLIVER_SEC = 5.0


def _fmt_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def compute_watch_windows(
    duration_sec: float,
    window_sec: float = 240.0,
    overlap_sec: float = 15.0,
) -> list[tuple[float, float]]:
    """Split a video duration into overlapping static watch windows without tiny tail slivers."""
    if duration_sec <= 0.0:
        return []
    if window_sec <= 0.0:
        raise ValueError("window_sec must be positive.")
    if overlap_sec < 0.0 or overlap_sec >= window_sec:
        raise ValueError("overlap_sec must satisfy 0 <= overlap_sec < window_sec.")

    total = float(duration_sec)
    if total <= window_sec:
        return [(0.0, total)]

    step = window_sec - overlap_sec
    windows: list[tuple[float, float]] = []
    start = 0.0

    while start < total:
        end = min(start + window_sec, total)
        remaining = total - end
        if 0.0 < remaining < _MIN_TAIL_SLIVER_SEC:
            end = total
            windows.append((round(start, 3), round(end, 3)))
            break

        windows.append((round(start, 3), round(end, 3)))
        if end >= total:
            break
        start += step

    return windows


def build_watch_prompt(
    window_start: float,
    window_end: float,
    total_duration: float,
    deep_scan_scenario: str | None = None,
    is_escalation: bool = False,
) -> str:
    """Build an anti-cheat exhaustive micro-beat indexing prompt for a static video window."""
    escalation_block = ""
    if is_escalation:
        escalation_block = (
            "\nCRITICAL ESCALATION NOTICE:\n"
            "The previous pass failed coverage or blind frame verification. Recheck the "
            "absolute time of each action. Only claim details you can see at that instant.\n"
        )

    scenario_block = ""
    if deep_scan_scenario and deep_scan_scenario.strip():
        scenario_block = (
            "\nDEEP-SCAN SCENARIO FOCUS:\n"
            f"Pay special attention to subtle visual or audio moments relevant to: "
            f"{deep_scan_scenario.strip()}\n"
            "Cover the full window, including unrelated gameplay, traversal and quiet intervals.\n"
        )

    return (
        f"You are performing an exhaustive, frame-grounded gaming video audit.\n"
        f"This video clip covers ABSOLUTE source timestamps {window_start:.3f}s "
        f"({_fmt_mmss(window_start)}) to {window_end:.3f}s ({_fmt_mmss(window_end)}) "
        f"of a {total_duration:.3f}s ({_fmt_mmss(total_duration)}) total recording "
        f"(clip-relative 00:00 corresponds to absolute {window_start:.3f}s).\n"
        f"{escalation_block}"
        f"{scenario_block}\n"
        "STRICT REQUIREMENTS:\n"
        f"1. CONTIGUOUS COVERAGE: Partition the ENTIRE interval [{window_start:.3f}s, "
        f"{window_end:.3f}s] into contiguous 10-15 second MicroBeat entries covering EVERY "
        "SINGLE SECOND with ZERO gaps. Use shorter beats for brief actions and at the edges. "
        "The first start and last end must match those exact bounds. Never exceed 20s per beat.\n"
        f"2. ABSOLUTE TIMESTAMPS ONLY: Every beat's start_sec, end_sec, and proof_anchor."
        f"offset_sec MUST be expressed in ABSOLUTE video seconds inside [{window_start:.3f}, "
        f"{window_end:.3f}] (NOT relative 0-based seconds from the start of the slice).\n"
        "3. DO NOT SKIP QUIET SEGMENTS: Log quiet traversal, looting, menus, loading screens, "
        "and idle lobbies accurately (set is_active_gameplay=false for menus, loading screens, "
        "pause overlays, static idle shots, or black frames). Mark is_tool_interaction=true whenever the player "
        "uses a building or editing interface, including browsing pieces, switching filters, "
        "selecting, moving, rotating, placing or removing an object. Log the actual control, "
        "the visible change and the time of each brief action, even inside a menu. "
        "Distinguish a preview from a confirmed placement. A label showing a position or "
        "property does not prove that the player used a toggle. If the control is unclear, "
        "describe only the visible change. "
        "Leave this flag false for generic menus, paused or idle screens and loading. "
        "In all summaries omit catalog totals, item budgets and tiny HUD counters. "
        "Describe the selected category, the object and the visible result instead. "
        "If a small label or measurement is unclear, leave it out. Keep source times exact.\n"
        "4. FALSIFIABLE VISUAL PROOF ANCHORS: For EVERY beat, pick a concrete timestamp "
        "proof_anchor.offset_sec strictly inside [beat.start_sec, beat.end_sec] and record:\n"
        "   Choose a stable frame near the middle of the beat, away from transitions. "
        "Use at most 12 words per field. Describe changes in the beat summary. "
        "Each proof anchor describes only the single frame at offset_sec.\n"
        "   - hud_or_onscreen_text: one legible label or mode, or 'none legible'. "
        "Omit small counters and uncertain text.\n"
        "   - visible_entities_and_gear: one distinctive visible object and its position.\n"
        "   - environment_and_lighting: one specific feature of the setting and its lighting.\n"
        "   Never copy generic anchors across consecutive active beats.\n"
        "5. INDEPENDENT ANTI-CHEAT AUDIT WARNING: After you respond, an automated verifier will "
        "extract blind high-resolution JPEG frames with FFmpeg at random timestamps (including "
        "middle and quiet late segments) and grade whether each frame genuinely matches your "
        "VisualProofAnchor. Hallucinated, generic, transcript-guessed, or skipped segments will "
        "be detected and rejected.\n"
        "6. Identify detected_game_title (or 'Unknown Game' if genuinely unrecognizable) and "
        "provide a concise window_summary."
    )


def _clamp_beat_to_window(
    beat: MicroBeat,
    window_start: float,
    window_end: float,
) -> MicroBeat | None:
    """Clamp a beat's [start_sec, end_sec] to [window_start, window_end]; drop if empty."""
    orig_start = beat.start_sec
    orig_end = beat.end_sec
    if orig_end <= orig_start:
        return None

    clamped_start = max(window_start, min(window_end, orig_start))
    clamped_end = max(window_start, min(window_end, orig_end))
    if clamped_end <= clamped_start:
        return None

    anchor = beat.proof_anchor
    # Only adjust anchor offset if it was legitimately inside the original beat bounds
    # and the beat edge was trimmed at the window boundary.
    if (
        (clamped_start != orig_start or clamped_end != orig_end)
        and orig_start - 2.0 <= anchor.offset_sec <= orig_end + 2.0
    ):
        new_offset = max(clamped_start, min(clamped_end, anchor.offset_sec))
        anchor = anchor.model_copy(update={"offset_sec": new_offset})

    return beat.model_copy(
        update={
            "start_sec": clamped_start,
            "end_sec": clamped_end,
            "proof_anchor": anchor,
        }
    )


def watch_window(
    lease: GeminiFileLease,
    window_start: float,
    window_end: float,
    total_duration: float,
    fps: float,
    resolution: str,
    model: str,
    gateway: GeminiGatewayProtocol,
    deep_scan_scenario: str | None = None,
    is_escalation: bool = False,
) -> WindowWatchResponse:
    """Watch a single static video window through Gemini 4 and normalize beat bounds."""
    prompt = build_watch_prompt(
        window_start=window_start,
        window_end=window_end,
        total_duration=total_duration,
        deep_scan_scenario=deep_scan_scenario,
        is_escalation=is_escalation,
    )
    raw_response = gateway.analyze_video_window(
        file_uri=lease.file_uri,
        mime_type=lease.mime_type,
        start_sec=window_start,
        end_sec=window_end,
        fps=fps,
        resolution=resolution,
        model=model,
        prompt=prompt,
        schema_cls=WindowWatchResponse,
        thinking_level="high",
        use_background=True,
    )

    raw_beats = list(raw_response.beats)
    window_span = max(0.0, window_end - window_start)
    if (
        window_start >= 15.0
        and raw_beats
        and min(b.start_sec for b in raw_beats) < min(10.0, window_start * 0.25)
        and max(b.end_sec for b in raw_beats) <= window_span + 8.0
    ):
        shifted: list[MicroBeat] = []
        for beat in raw_beats:
            shifted_anchor = beat.proof_anchor.model_copy(
                update={"offset_sec": round(beat.proof_anchor.offset_sec + window_start, 3)}
            )
            shifted.append(
                beat.model_copy(
                    update={
                        "start_sec": round(beat.start_sec + window_start, 3),
                        "end_sec": round(beat.end_sec + window_start, 3),
                        "proof_anchor": shifted_anchor,
                    }
                )
            )
        raw_beats = shifted

    normalized: list[MicroBeat] = []
    for beat in raw_beats:
        clamped = _clamp_beat_to_window(beat, window_start, window_end)
        if clamped is not None:
            normalized.append(clamped)

    normalized.sort(key=lambda b: (b.start_sec, b.end_sec))
    return raw_response.model_copy(update={"beats": normalized})


def _beat_quality_score(beat: MicroBeat) -> float:
    """Score a beat by intensity and observational detail for overlap tie-breaking."""
    intensity = beat.action_intensity + beat.audio_reaction_intensity
    active_bonus = 20.0 if beat.is_active_gameplay or beat.is_tool_interaction else 0.0
    detail_chars = (
        len(beat.summary.strip())
        + len(beat.proof_anchor.hud_or_onscreen_text.strip())
        + len(beat.proof_anchor.visible_entities_and_gear.strip())
        + len(beat.proof_anchor.environment_and_lighting.strip())
        + len(beat.speech_or_sfx_note.strip())
    )
    tag_bonus = len(beat.event_tags) * 5.0
    return intensity * 10.0 + active_bonus + min(detail_chars, 400) * 0.25 + tag_bonus


def _rebound_beat(beat: MicroBeat, new_start: float, new_end: float) -> MicroBeat:
    """Return a copy of beat trimmed/extended to [new_start, new_end] with valid anchor offset."""
    anchor = beat.proof_anchor
    clamped_offset = max(new_start, min(new_end, anchor.offset_sec))
    if clamped_offset != anchor.offset_sec:
        anchor = anchor.model_copy(update={"offset_sec": clamped_offset})
    return beat.model_copy(
        update={
            "start_sec": new_start,
            "end_sec": new_end,
            "proof_anchor": anchor,
        }
    )


def stitch_window_beats(
    window_beats: list[list[MicroBeat]],
    duration_sec: float,
) -> list[MicroBeat]:
    """Merge overlapping window seam beats into a single monotonic non-overlapping timeline."""
    if duration_sec <= 0.0:
        return []

    flat: list[MicroBeat] = []
    for beats in window_beats:
        for beat in beats:
            clamped = _clamp_beat_to_window(beat, 0.0, duration_sec)
            if clamped is not None:
                flat.append(clamped)

    if not flat:
        return []

    flat.sort(key=lambda b: (b.start_sec, b.end_sec))
    merged: list[MicroBeat] = [flat[0]]

    for curr in flat[1:]:
        prev = merged[-1]
        if curr.start_sec >= prev.end_sec:
            merged.append(curr)
            continue

        prev_dur = prev.end_sec - prev.start_sec
        curr_dur = curr.end_sec - curr.start_sec
        overlap = min(prev.end_sec, curr.end_sec) - curr.start_sec
        min_dur = max(1e-6, min(prev_dur, curr_dur))

        curr_better = _beat_quality_score(curr) > _beat_quality_score(prev)
        heavy_overlap = overlap >= 0.5 * min_dur or curr.end_sec <= prev.end_sec

        if heavy_overlap:
            if curr_better:
                if curr.start_sec - prev.start_sec >= 1.0:
                    merged[-1] = _rebound_beat(prev, prev.start_sec, curr.start_sec)
                    new_end = max(prev.end_sec, curr.end_sec) if curr.end_sec < prev.end_sec else curr.end_sec
                    merged.append(_rebound_beat(curr, curr.start_sec, new_end))
                else:
                    new_start = min(prev.start_sec, curr.start_sec)
                    new_end = max(prev.end_sec, curr.end_sec)
                    merged[-1] = _rebound_beat(curr, new_start, new_end)
            else:
                if curr.end_sec - prev.end_sec >= 1.0:
                    merged.append(_rebound_beat(curr, prev.end_sec, curr.end_sec))
                elif curr.end_sec > prev.end_sec:
                    merged[-1] = _rebound_beat(prev, prev.start_sec, curr.end_sec)
        else:
            if curr_better:
                if curr.start_sec - prev.start_sec >= 0.5:
                    merged[-1] = _rebound_beat(prev, prev.start_sec, curr.start_sec)
                    merged.append(curr)
                else:
                    merged[-1] = _rebound_beat(curr, prev.start_sec, curr.end_sec)
            else:
                if curr.end_sec - prev.end_sec >= 0.5:
                    merged.append(_rebound_beat(curr, prev.end_sec, curr.end_sec))
                elif curr.end_sec > prev.end_sec:
                    merged[-1] = _rebound_beat(prev, prev.start_sec, curr.end_sec)

    return merged
