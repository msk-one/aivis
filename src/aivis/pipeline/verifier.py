"""Anti-cheat Gate A coverage audit, Gate B canary verification, and self-healing escalation."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from pydantic import TypeAdapter, ValidationError

from aivis.config import AivisSettings
from aivis.drive.cache import _atomic_write_text
from aivis.gemini.client import GeminiGatewayProtocol
from aivis.models.index import (
    BaseVideoIndex,
    CanaryCheckResult,
    MicroBeat,
    VisualProofAnchor,
    WatchIntegrityCertificate,
    WindowAuditRecord,
    WindowWatchResponse,
)
from aivis.models.media import CachedMediaEntry, GeminiFileLease
from aivis.pipeline.watcher import compute_watch_windows, stitch_window_beats, watch_window

_ANCHOR_OFFSET_TOLERANCE_SEC = 2.0
_MIN_SPLIT_WINDOW_SEC = 30.0
_WindowResult = tuple[
    list[WindowAuditRecord],
    list[WindowAuditRecord],
    list[WindowWatchResponse],
    list[list[MicroBeat]],
    int,
]
_WINDOW_RESULT = TypeAdapter(_WindowResult)
_TIME_EPSILON = 0.001  # Media window boundaries are stored to the nearest millisecond.


def _audited_spans(
    audits: list[WindowAuditRecord], duration: float, start: float = 0.0
) -> list[tuple[float, float]]:
    """Merge overlapping passing windows, including replacements for failed attempts."""
    spans: list[tuple[float, float]] = []
    for audit in sorted(audits, key=lambda a: a.window_start_sec):
        if not (audit.overall_passed and audit.gate_a_passed and audit.gate_b_passed):
            continue
        samples = audit.canary_results
        if (
            not start <= audit.window_start_sec < audit.window_end_sec <= duration + _TIME_EPSILON
            or not samples
            or any(
                not audit.window_start_sec - _TIME_EPSILON
                <= c.timestamp_sec
                <= audit.window_end_sec + _TIME_EPSILON
                for c in samples
            )
            or sum(not c.passed for c in samples) > (1 if len(samples) > 2 else 0)
        ):
            # A malformed passing record would invalidate the combined certificate.
            return []
        if spans and audit.window_start_sec <= spans[-1][1] + _TIME_EPSILON:
            left, right = spans[-1]
            spans[-1] = (left, max(right, audit.window_end_sec))
        else:
            spans.append((audit.window_start_sec, audit.window_end_sec))
    return spans


def _audited_duration(audits: list[WindowAuditRecord], duration: float, start: float = 0.0) -> bool:
    spans = _audited_spans(audits, duration, start)
    return (
        duration > start
        and len(spans) == 1
        and spans[0][0] <= start + _TIME_EPSILON
        and spans[0][1] >= duration - _TIME_EPSILON
    )


def _complete_timeline(beats: list[MicroBeat], duration: float) -> bool:
    """Validate persisted descriptions in playback order, including both ends."""
    cursor = 0.0
    for beat in beats:
        if (
            not beat.summary.strip()
            or not 0 <= beat.start_sec < beat.end_sec
            or abs(beat.start_sec - cursor) > _TIME_EPSILON
        ):
            return False
        cursor = beat.end_sec
    return bool(beats) and abs(cursor - duration) <= _TIME_EPSILON


def verified_index(index: BaseVideoIndex) -> bool:
    cert = index.certificate
    duration = index.probe.duration_sec
    return (
        cert.verified_complete
        and cert.file_id == index.asset.file_id
        and abs(cert.duration_sec - duration) <= _TIME_EPSILON
        and (1 - cert.covered_ratio) * duration <= _TIME_EPSILON
        and cert.max_internal_gap_sec <= _TIME_EPSILON
        and _complete_timeline(index.beats, duration)
        and _audited_duration(cert.window_audits, duration)
    )


def require_verified_indexes(indexes: list[BaseVideoIndex]) -> None:
    if not indexes or len({idx.asset.file_id for idx in indexes}) != len(indexes):
        raise ValueError("Expected a nonempty index with distinct source IDs.")
    failures = [idx.asset.relative_display_path for idx in indexes if not verified_index(idx)]
    if failures:
        raise ValueError(
            "Incomplete watch verification. Reindex before ranking: " + ", ".join(failures)
        )


def _normalize_anchor_text(anchor: VisualProofAnchor) -> str:
    """Normalize proof anchor fields into a canonical string for boilerplate comparison."""
    combined = (
        f"{anchor.hud_or_onscreen_text} | "
        f"{anchor.visible_entities_and_gear} | "
        f"{anchor.environment_and_lighting}"
    )
    return re.sub(r"\s+", " ", combined.strip().lower())


def audit_window_coverage(
    beats: list[MicroBeat],
    window_start: float,
    window_end: float,
    max_allowed_gap_sec: float = 5.0,
    max_beat_duration_sec: float = 20.0,
) -> tuple[bool, list[str], float]:
    """Gate A deterministic audit of beat continuity, bounds, anchor validity, and diversity."""
    window_span = max(0.0, window_end - window_start)
    if not beats:
        return (
            False,
            [f"No micro-beats returned for window [{window_start:.2f}s, {window_end:.2f}s]."],
            window_span,
        )

    issues: list[str] = []

    # Check individual beat validity & monotonic input order
    for idx, beat in enumerate(beats):
        if not beat.summary.strip():
            issues.append(f"Beat {idx} has no description.")
        if beat.start_sec >= beat.end_sec:
            issues.append(
                f"Beat {idx} has invalid bounds: start_sec={beat.start_sec:.2f}s >= "
                f"end_sec={beat.end_sec:.2f}s."
            )
        if idx > 0 and beat.start_sec < beats[idx - 1].start_sec - 1e-6:
            issues.append(
                f"Non-monotonic beat ordering at index {idx}: "
                f"{beat.start_sec:.2f}s < previous start {beats[idx - 1].start_sec:.2f}s."
            )

        duration = beat.end_sec - beat.start_sec
        if duration > max_beat_duration_sec + 1e-6:
            issues.append(
                f"Beat {idx} [{beat.start_sec:.2f}s-{beat.end_sec:.2f}s] duration "
                f"{duration:.2f}s exceeds max_beat_duration_sec ({max_beat_duration_sec:.2f}s)."
            )

        offset = beat.proof_anchor.offset_sec
        if (
            offset < beat.start_sec - _ANCHOR_OFFSET_TOLERANCE_SEC - 1e-6
            or offset > beat.end_sec + _ANCHOR_OFFSET_TOLERANCE_SEC + 1e-6
        ):
            issues.append(
                f"Beat {idx} proof_anchor.offset_sec ({offset:.2f}s) is outside beat bounds "
                f"[{beat.start_sec:.2f}s, {beat.end_sec:.2f}s] (+/- {_ANCHOR_OFFSET_TOLERANCE_SEC:.0f}s)."
            )

        if not (
            beat.proof_anchor.hud_or_onscreen_text.strip()
            or beat.proof_anchor.visible_entities_and_gear.strip()
            or beat.proof_anchor.environment_and_lighting.strip()
        ):
            issues.append(f"Beat {idx} has an empty VisualProofAnchor.")

    ordered = sorted(beats, key=lambda b: (b.start_sec, b.end_sec))

    # Gap checks across [window_start, window_end]
    max_gap_sec = 0.0
    leading_gap = max(0.0, ordered[0].start_sec - window_start)
    max_gap_sec = max(max_gap_sec, leading_gap)
    if leading_gap > max_allowed_gap_sec + 1e-6:
        issues.append(
            f"Leading gap of {leading_gap:.2f}s at window start "
            f"(expected <= {max_allowed_gap_sec:.2f}s)."
        )

    covered_until = ordered[0].end_sec
    for beat in ordered[1:]:
        internal_gap = max(0.0, beat.start_sec - covered_until)
        max_gap_sec = max(max_gap_sec, internal_gap)
        if internal_gap > max_allowed_gap_sec + 1e-6:
            issues.append(
                f"Internal gap of {internal_gap:.2f}s between {covered_until:.2f}s "
                f"and {beat.start_sec:.2f}s (expected <= {max_allowed_gap_sec:.2f}s)."
            )
        covered_until = max(covered_until, beat.end_sec)

    trailing_gap = max(0.0, window_end - covered_until)
    max_gap_sec = max(max_gap_sec, trailing_gap)
    if trailing_gap > max_allowed_gap_sec + 1e-6:
        issues.append(
            f"Trailing gap of {trailing_gap:.2f}s at window end "
            f"(expected <= {max_allowed_gap_sec:.2f}s)."
        )

    # Anti-boilerplate diversity check: flag >= 3 consecutive active-gameplay beats with identical anchor text
    run_text: str | None = None
    run_len = 0
    flagged_run = False
    for beat in ordered:
        if not beat.is_active_gameplay:
            run_text = None
            run_len = 0
            flagged_run = False
            continue
        norm = _normalize_anchor_text(beat.proof_anchor)
        if norm == run_text:
            run_len += 1
            if run_len >= 3 and not flagged_run:
                issues.append(
                    "Boilerplate proof anchors detected: >= 3 consecutive active-gameplay beats "
                    f"share identical visual proof anchor text ({norm[:80]!r})."
                )
                flagged_run = True
        else:
            run_text = norm
            run_len = 1
            flagged_run = False

    return len(issues) == 0, issues, max_gap_sec


def select_canary_targets(
    beats: list[MicroBeat],
    window_start: float,
    window_end: float,
    count: int = 3,
) -> list[tuple[str, MicroBeat]]:
    """Gate B stratified sampling across early_mid, deep_middle, and late_quiet strata."""
    if not beats or count <= 0:
        return []

    span = max(0.0, window_end - window_start)
    strata_defs: list[tuple[str, float, float]] = [
        ("early_mid", window_start + 0.15 * span, window_start + 0.35 * span),
        ("deep_middle", window_start + 0.45 * span, window_start + 0.65 * span),
        ("late_quiet", window_start + 0.65 * span, window_start + 0.95 * span),
    ]

    indexed_beats = list(enumerate(beats))
    used_indices: set[int] = set()
    selected: list[tuple[str, MicroBeat]] = []

    def _beat_mid(beat: MicroBeat) -> float:
        return (beat.start_sec + beat.end_sec) / 2.0

    def _in_stratum(beat: MicroBeat, lo: float, hi: float) -> bool:
        mid = _beat_mid(beat)
        return (lo <= mid <= hi) or (beat.start_sec <= hi and beat.end_sec >= lo)

    def _pick_from_pool(
        pool: list[tuple[int, MicroBeat]],
        stratum_name: str,
        lo: float,
        hi: float,
    ) -> tuple[int, MicroBeat]:
        center = (lo + hi) / 2.0
        if stratum_name == "late_quiet":
            # Prefer active gameplay beats with lowest audio_reaction_intensity to catch
            # transcript-only skimmers who guess quiet visual-only segments.
            return min(
                pool,
                key=lambda item: (
                    0 if item[1].is_active_gameplay else 1,
                    item[1].audio_reaction_intensity,
                    0 if lo <= _beat_mid(item[1]) <= hi else 1,
                    abs(_beat_mid(item[1]) - center),
                ),
            )
        return min(
            pool,
            key=lambda item: (
                0 if item[1].is_active_gameplay else 1,
                0 if lo <= _beat_mid(item[1]) <= hi else 1,
                abs(_beat_mid(item[1]) - center),
            ),
        )

    for stratum_name, lo, hi in strata_defs[:count]:
        unused = [(i, b) for i, b in indexed_beats if i not in used_indices]
        if not unused:
            break
        in_range = [(i, b) for i, b in unused if _in_stratum(b, lo, hi)]
        pool = in_range if in_range else unused
        chosen_idx, chosen_beat = _pick_from_pool(pool, stratum_name, lo, hi)
        used_indices.add(chosen_idx)
        selected.append((stratum_name, chosen_beat))

    # If count > 3 and unused beats remain, fill with furthest-apart unused beats.
    while len(selected) < count and len(used_indices) < len(indexed_beats):
        unused = [(i, b) for i, b in indexed_beats if i not in used_indices]
        chosen_mids = [_beat_mid(b) for _, b in selected]
        chosen_idx, chosen_beat = max(
            unused,
            key=lambda item: (
                1 if item[1].is_active_gameplay else 0,
                min((abs(_beat_mid(item[1]) - m) for m in chosen_mids), default=0.0),
            ),
        )
        rel = (_beat_mid(chosen_beat) - window_start) / span if span > 0 else 0.5
        if rel < 0.40:
            stratum_label = "early_mid"
        elif rel < 0.65:
            stratum_label = "deep_middle"
        else:
            stratum_label = "late_quiet"
        used_indices.add(chosen_idx)
        selected.append((stratum_label, chosen_beat))

    return selected


def _check_frames(
    response: WindowWatchResponse,
    start: float,
    end: float,
    duration: float,
    count: int,
    gateway: GeminiGatewayProtocol,
    extractor: Callable[[Path, float, float | None], bytes],
    source: Path,
    threshold: float,
) -> list[CanaryCheckResult]:
    targets = select_canary_targets(response.beats, start, end, count)
    if not targets:
        return []
    frames = []
    for _, beat in targets:
        ts = max(0.0, min(duration, beat.proof_anchor.offset_sec))
        frames.append((extractor(source, ts, duration), ts, beat.proof_anchor))
    batch = getattr(gateway, "verify_canary_frames", None)
    if callable(batch) and len(frames) > 1:
        verdicts = batch(frames, response.detected_game_title)
    else:
        verdicts = [
            gateway.verify_canary_frame(
                jpeg_bytes=jpeg,
                timestamp_sec=ts,
                anchor=anchor,
                detected_game=response.detected_game_title,
            )
            for jpeg, ts, anchor in frames
        ]
    return [
        CanaryCheckResult(
            timestamp_sec=ts,
            stratum=stratum,
            claimed_anchor=anchor,
            match_probability=probability,
            confidence=confidence,
            passed=probability >= threshold,
        )
        for (stratum, _), (_, ts, anchor), (probability, confidence) in zip(
            targets, frames, verdicts, strict=True
        )
    ]


def _evaluate_gate_b(
    canary_results: list[CanaryCheckResult],
    settings: AivisSettings,
) -> bool:
    """Apply Gate B canary probability thresholds."""
    if not canary_results:
        return False
    if any(c.match_probability < settings.canary_hard_fail_prob for c in canary_results):
        return False
    below_min = sum(
        1 for c in canary_results if c.match_probability < settings.canary_min_pass_prob
    )
    if len(canary_results) <= 2:
        return below_min == 0
    return below_min <= 1


def _compute_timeline_max_gap(beats: list[MicroBeat], duration_sec: float) -> float:
    """Compute maximum uncovered gap (leading, internal, or trailing) across [0, duration_sec]."""
    if duration_sec <= 0.0:
        return 0.0
    if not beats:
        return duration_sec

    ordered = sorted(beats, key=lambda b: (b.start_sec, b.end_sec))
    max_gap = max(0.0, ordered[0].start_sec)
    covered_until = ordered[0].end_sec
    for beat in ordered[1:]:
        max_gap = max(max_gap, max(0.0, beat.start_sec - covered_until))
        covered_until = max(covered_until, beat.end_sec)
    max_gap = max(max_gap, max(0.0, duration_sec - covered_until))
    return max_gap


def _resolve_detected_game_title(responses: list[WindowWatchResponse]) -> str:
    """Choose the dominant non-unknown game title across verified window responses."""
    titles = [
        r.detected_game_title.strip()
        for r in responses
        if r.detected_game_title and r.detected_game_title.strip().lower() != "unknown game"
    ]
    if not titles:
        return "Unknown Game"
    return Counter(titles).most_common(1)[0][0]


def _watch_windows(
    windows: list[tuple[float, float]],
    media_entry: CachedMediaEntry,
    lease: GeminiFileLease,
    gateway: GeminiGatewayProtocol,
    settings: AivisSettings,
    deep_scan_scenario: str | None = None,
    frame_extractor: Callable[[Path, float, float | None], bytes] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> list[_WindowResult]:
    """Analyze the given intervals. Only a full recording can receive a certificate."""
    if frame_extractor is None:
        from aivis.media.ffmpeg import extract_canary_frame_jpeg

        extractor: Callable[[Path, float, float | None], bytes] = extract_canary_frame_jpeg
    else:
        extractor = frame_extractor

    frame_source_path = (
        media_entry.proxy_local_path
        if media_entry.proxy_local_path.exists()
        else media_entry.raw_local_path
    )
    duration_sec = media_entry.probe.duration_sec

    pass1_fps = 2.0 if duration_sec <= settings.short_video_threshold_sec else 1.0
    pass1_resolution = "high"

    progress_lock = Lock()

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            with progress_lock:
                progress_cb(msg)

    def _run_attempt(
        w_start: float,
        w_end: float,
        attempt: int,
        model: str,
        fps: float,
        resolution: str,
        is_escalation: bool,
    ) -> tuple[WindowWatchResponse, WindowAuditRecord]:
        _emit(
            f"Watching {media_entry.asset.relative_display_path} "
            f"[{w_start:.1f}s-{w_end:.1f}s] attempt={attempt} model={model} "
            f"fps={fps:.1f} res={resolution}"
        )
        resp = watch_window(
            lease=lease,
            window_start=w_start,
            window_end=w_end,
            total_duration=duration_sec,
            fps=fps,
            resolution=resolution,
            model=model,
            gateway=gateway,
            deep_scan_scenario=deep_scan_scenario,
            is_escalation=is_escalation,
        )
        gate_a_passed, gate_a_issues, _ = audit_window_coverage(
            beats=resp.beats,
            window_start=w_start,
            window_end=w_end,
            max_allowed_gap_sec=settings.max_allowed_gap_sec,
            max_beat_duration_sec=settings.max_beat_duration_sec,
        )

        _emit(
            f"Observed {len(resp.beats)} beats [{w_start:.1f}, {w_end:.1f}] "
            f"coverage={'pass' if gate_a_passed else gate_a_issues}"
        )
        canary_results = _check_frames(
            resp,
            w_start,
            w_end,
            duration_sec,
            settings.canaries_per_window,
            gateway,
            extractor,
            frame_source_path,
            settings.canary_min_pass_prob,
        )
        gate_b_passed = _evaluate_gate_b(canary_results, settings)
        overall_passed = gate_a_passed and gate_b_passed
        record = WindowAuditRecord(
            window_start_sec=w_start,
            window_end_sec=w_end,
            attempt=attempt,
            model_used=model,
            fps_used=fps,
            resolution_used=resolution,
            gate_a_passed=gate_a_passed,
            gate_a_issues=gate_a_issues,
            canary_results=canary_results,
            gate_b_passed=gate_b_passed,
            overall_passed=overall_passed,
        )
        _emit(
            f"Checked [{w_start:.1f}, {w_end:.1f}] "
            f"frame matches={[round(c.match_probability, 2) for c in canary_results]}"
        )
        return resp, record

    def _process_single_window(bounds: tuple[float, float]) -> _WindowResult:
        # A long video may outlast one subscription session. Keep only successful
        # windows so a transient failure never discards hours of verified work.
        if settings.gemini_backend != "antigravity" or len(windows) < 2:
            return _inspect_window(bounds)
        key = hashlib.sha256(
            repr(
                (
                    "window-v1",
                    media_entry.asset.fingerprint,
                    bounds,
                    duration_sec,
                    deep_scan_scenario,
                    settings.watch_model,
                    settings.escalation_model,
                    settings.director_model,
                    pass1_fps,
                    settings.max_allowed_gap_sec,
                    settings.max_beat_duration_sec,
                    settings.canaries_per_window,
                    settings.canary_min_pass_prob,
                    settings.canary_hard_fail_prob,
                )
            ).encode()
        ).hexdigest()
        checkpoint = settings.cache_dir / "windows" / f"{key}.json"
        if settings.force_rewatch:
            checkpoint.unlink(missing_ok=True)
        elif checkpoint.is_file():
            try:
                stored = _WINDOW_RESULT.validate_json(checkpoint.read_bytes())
                if (
                    _audited_duration(stored[1], bounds[1], start=bounds[0])
                    and all(a.overall_passed for a in stored[1])
                    and stored[3] == [response.beats for response in stored[2]]
                ):
                    _emit(f"Resuming verified window {bounds}")
                    return stored
            except (OSError, ValidationError):
                pass
        result = _inspect_window(bounds)
        if result[1] and all(a.overall_passed for a in result[1]):
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(checkpoint, _WINDOW_RESULT.dump_json(result).decode())
        return result

    def _inspect_window(bounds: tuple[float, float]) -> _WindowResult:
        w_start, w_end = bounds
        local_all_audits: list[WindowAuditRecord] = []
        local_final_audits: list[WindowAuditRecord] = []
        local_responses: list[WindowWatchResponse] = []
        local_beats: list[list[MicroBeat]] = []
        local_escalated = 0

        resp_0, audit_0 = _run_attempt(
            w_start=w_start,
            w_end=w_end,
            attempt=0,
            model=settings.watch_model,
            fps=pass1_fps,
            resolution=pass1_resolution,
            is_escalation=False,
        )
        local_all_audits.append(audit_0)
        if audit_0.overall_passed or settings.max_escalation_attempts < 1:
            local_final_audits.append(audit_0)
            local_responses.append(resp_0)
            local_beats.append(resp_0.beats)
            return local_all_audits, local_final_audits, local_responses, local_beats, local_escalated

        # Escalation Attempt 1: split failed window into two halves if > 30s, re-watch with escalation_model
        local_escalated = 1
        if (w_end - w_start) > _MIN_SPLIT_WINDOW_SEC:
            mid = round((w_start + w_end) / 2.0, 3)
            sub_windows = [(w_start, mid), (mid, w_end)]
        else:
            sub_windows = [(w_start, w_end)]

        for sub_start, sub_end in sub_windows:
            resp_1, audit_1 = _run_attempt(
                w_start=sub_start,
                w_end=sub_end,
                attempt=1,
                model=settings.escalation_model,
                fps=2.0,
                resolution="high",
                is_escalation=True,
            )
            local_all_audits.append(audit_1)
            if audit_1.overall_passed or settings.max_escalation_attempts < 2:
                local_final_audits.append(audit_1)
                local_responses.append(resp_1)
                local_beats.append(resp_1.beats)
                continue

            # Escalation Attempt 2: re-watch still-failing sub-window with director_model
            resp_2, audit_2 = _run_attempt(
                w_start=sub_start,
                w_end=sub_end,
                attempt=2,
                model=settings.director_model,
                fps=2.0,
                resolution="high",
                is_escalation=True,
            )
            local_all_audits.append(audit_2)
            local_final_audits.append(audit_2)
            local_responses.append(resp_2)
            local_beats.append(resp_2.beats)

        return local_all_audits, local_final_audits, local_responses, local_beats, local_escalated

    max_workers = min(len(windows), max(1, settings.max_concurrency))
    if max_workers <= 1:
        return [_process_single_window(w) for w in windows]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_process_single_window, windows))


def watch_and_verify_video(
    media_entry: CachedMediaEntry,
    lease: GeminiFileLease,
    gateway: GeminiGatewayProtocol,
    settings: AivisSettings,
    deep_scan_scenario: str | None = None,
    frame_extractor: Callable[[Path, float, float | None], bytes] | None = None,
    progress_cb: Callable[[str], None] | None = None,
    *,
    window_plan: list[tuple[float, float]] | None = None,
) -> BaseVideoIndex:
    """Run exhaustive Pass 1 video watch with Gate A + Gate B anti-cheat and self-healing escalation."""
    duration_sec = media_entry.probe.duration_sec
    if window_plan is None:
        windows = compute_watch_windows(
            duration_sec=duration_sec,
            window_sec=settings.window_sec,
            overlap_sec=settings.window_overlap_sec,
        )
    else:
        # A caller can subdivide only the fast or timed-out portions of a recording.
        # Require a full plan up front and verify the resulting evidence again below.
        windows = sorted(window_plan)
        cursor = 0.0
        for start, end in windows:
            if (
                not 0 <= start < end <= duration_sec + _TIME_EPSILON
                or start > cursor + _TIME_EPSILON
                or end <= cursor
            ):
                raise ValueError("Invalid watch plan. Supply contiguous source intervals.")
            cursor = end
        if not windows or cursor < duration_sec - _TIME_EPSILON:
            raise ValueError("Watch plan must cover the entire recording.")

    window_results = _watch_windows(
        windows,
        media_entry,
        lease,
        gateway,
        settings,
        deep_scan_scenario,
        frame_extractor,
        progress_cb,
    )
    all_window_audits: list[WindowAuditRecord] = []
    final_audits: list[WindowAuditRecord] = []
    accepted_responses: list[WindowWatchResponse] = []
    accepted_window_beats: list[list[MicroBeat]] = []
    escalated_windows_count = 0

    for loc_all, loc_final, loc_resp, loc_beats, loc_esc in window_results:
        all_window_audits.extend(loc_all)
        final_audits.extend(loc_final)
        accepted_responses.extend(loc_resp)
        accepted_window_beats.extend(loc_beats)
        escalated_windows_count += loc_esc

    stitched_beats = stitch_window_beats(accepted_window_beats, duration_sec=duration_sec)
    covered_sec = sum(b.end_sec - b.start_sec for b in stitched_beats)
    covered_ratio = (
        min(1.0, max(0.0, covered_sec / duration_sec)) if duration_sec > 0.0 else 1.0
    )
    max_internal_gap_sec = _compute_timeline_max_gap(stitched_beats, duration_sec)

    all_canaries = [c for audit in all_window_audits for c in audit.canary_results]
    final_canaries = [c for audit in final_audits for c in audit.canary_results]
    mean_canary_prob = (
        sum(c.match_probability for c in final_canaries) / len(final_canaries)
        if final_canaries
        else 0.0
    )
    verified_complete = (
        bool(final_audits)
        and all(a.overall_passed for a in final_audits)
        and _complete_timeline(stitched_beats, duration_sec)
        and max_internal_gap_sec <= _TIME_EPSILON
        and duration_sec - covered_sec <= _TIME_EPSILON
        and _audited_duration(final_audits, duration_sec)
    )

    certificate = WatchIntegrityCertificate(
        file_id=media_entry.asset.file_id,
        relative_display_path=media_entry.asset.relative_display_path,
        duration_sec=duration_sec,
        covered_ratio=covered_ratio,
        max_internal_gap_sec=max_internal_gap_sec,
        total_windows_audited=len(all_window_audits),
        escalated_windows_count=escalated_windows_count,
        total_canaries_checked=len(all_canaries),
        canaries_passed=sum(1 for c in all_canaries if c.passed),
        mean_canary_match_prob=max(0.0, min(1.0, mean_canary_prob)),
        verified_complete=verified_complete,
        window_audits=all_window_audits,
    )

    scenario_hash = (
        hashlib.sha256(deep_scan_scenario.strip().encode("utf-8")).hexdigest()[:12]
        if deep_scan_scenario and deep_scan_scenario.strip()
        else None
    )
    summaries = [r.window_summary.strip() for r in accepted_responses if r.window_summary.strip()]

    return BaseVideoIndex(
        deep_scan_scenario_hash=scenario_hash,
        asset=media_entry.asset,
        probe=media_entry.probe,
        detected_game_title=_resolve_detected_game_title(accepted_responses),
        overall_summary=" ".join(summaries),
        beats=stitched_beats,
        certificate=certificate,
    )


def find_uncovered_gaps(
    beats: list[MicroBeat],
    duration_sec: float,
    min_gap_sec: float,
) -> list[tuple[float, float]]:
    """Return all uncovered [start, end] timeline gaps > min_gap_sec across [0, duration_sec]."""
    if duration_sec <= 0.0:
        return []
    if not beats:
        return [(0.0, round(duration_sec, 3))]

    ordered = sorted(beats, key=lambda b: (b.start_sec, b.end_sec))
    gaps: list[tuple[float, float]] = []

    if ordered[0].start_sec > min_gap_sec + 1e-6:
        gaps.append((0.0, round(ordered[0].start_sec, 3)))

    covered_until = ordered[0].end_sec
    for beat in ordered[1:]:
        if beat.start_sec - covered_until > min_gap_sec + 1e-6:
            gaps.append((round(covered_until, 3), round(beat.start_sec, 3)))
        covered_until = max(covered_until, beat.end_sec)

    if duration_sec - covered_until > min_gap_sec + 1e-6:
        gaps.append((round(covered_until, 3), round(duration_sec, 3)))

    return gaps


def repair_incomplete_video_index(
    existing_index: BaseVideoIndex,
    media_entry: CachedMediaEntry,
    lease: GeminiFileLease,
    gateway: GeminiGatewayProtocol,
    settings: AivisSettings,
    deep_scan_scenario: str | None = None,
    frame_extractor: Callable[[Path, float, float | None], bytes] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> BaseVideoIndex:
    """Rewatch gaps in either the cached descriptions or their supporting audits."""
    duration_sec = media_entry.probe.duration_sec
    existing_cert = existing_index.certificate
    spans = _audited_spans(existing_cert.window_audits, duration_sec)
    # Unverified beats can hide gaps during planning and displace fresh observations
    # when stitching. Keep only beats fully covered by passing audits.
    cached_beats = [
        beat
        for beat in existing_index.beats
        if any(
            left - _TIME_EPSILON <= beat.start_sec < beat.end_sec <= right + _TIME_EPSILON
            for left, right in spans
        )
    ]
    gaps = find_uncovered_gaps(
        cached_beats,
        duration_sec=duration_sec,
        min_gap_sec=_TIME_EPSILON,
    )

    # A high historical mean cannot overrule failed or missing frame checks.
    if not gaps or not cached_beats:
        return watch_and_verify_video(
            media_entry=media_entry,
            lease=lease,
            gateway=gateway,
            settings=settings,
            deep_scan_scenario=deep_scan_scenario,
            frame_extractor=frame_extractor,
            progress_cb=progress_cb,
        )

    if frame_extractor is None:
        from aivis.media.ffmpeg import extract_canary_frame_jpeg

        extractor: Callable[[Path, float, float | None], bytes] = extract_canary_frame_jpeg
    else:
        extractor = frame_extractor

    frame_source_path = (
        media_entry.proxy_local_path
        if media_entry.proxy_local_path.exists()
        else media_entry.raw_local_path
    )

    # Pad the gaps for context and split them to fit the configured window size.
    repair_windows: list[tuple[float, float]] = []
    for gap_start, gap_end in gaps:
        padded_start = max(0.0, round(gap_start - 2.0, 3))
        padded_end = min(duration_sec, round(gap_end + 2.0, 3))
        if padded_end - padded_start <= settings.window_sec:
            repair_windows.append((padded_start, padded_end))
        else:
            cursor = padded_start
            while cursor < padded_end:
                seg_end = min(padded_end, round(cursor + settings.window_sec, 3))
                repair_windows.append((cursor, seg_end))
                if seg_end >= padded_end:
                    break
                cursor = seg_end

    new_audits: list[WindowAuditRecord] = []
    repaired_window_beats: list[list[MicroBeat]] = []
    repaired_responses: list[WindowWatchResponse] = []

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    for w_start, w_end in repair_windows:
        _emit(
            f"Repairing gap [{w_start:.1f}s-{w_end:.1f}s] in "
            f"{media_entry.asset.relative_display_path} via {settings.escalation_model}"
        )
        chosen_resp: WindowWatchResponse | None = None
        for attempt_idx, model_name in (
            (1, settings.escalation_model),
            (2, settings.director_model),
        ):
            resp = watch_window(
                lease=lease,
                window_start=w_start,
                window_end=w_end,
                total_duration=duration_sec,
                fps=2.0,
                resolution="high",
                model=model_name,
                gateway=gateway,
                deep_scan_scenario=deep_scan_scenario,
                is_escalation=True,
            )
            gate_a_passed, gate_a_issues, _ = audit_window_coverage(
                beats=resp.beats,
                window_start=w_start,
                window_end=w_end,
                max_allowed_gap_sec=settings.max_allowed_gap_sec,
                max_beat_duration_sec=settings.max_beat_duration_sec,
            )
            canary_results = _check_frames(
                resp,
                w_start,
                w_end,
                duration_sec,
                settings.canaries_per_window,
                gateway,
                extractor,
                frame_source_path,
                settings.canary_min_pass_prob,
            )
            gate_b_passed = _evaluate_gate_b(canary_results, settings)
            overall_passed = gate_a_passed and gate_b_passed
            audit_rec = WindowAuditRecord(
                window_start_sec=w_start,
                window_end_sec=w_end,
                attempt=attempt_idx,
                model_used=model_name,
                fps_used=2.0,
                resolution_used="high",
                gate_a_passed=gate_a_passed,
                gate_a_issues=gate_a_issues,
                canary_results=canary_results,
                gate_b_passed=gate_b_passed,
                overall_passed=overall_passed,
            )
            new_audits.append(audit_rec)
            chosen_resp = resp
            if overall_passed or settings.max_escalation_attempts < 2:
                break

        if chosen_resp is not None and chosen_resp.beats and new_audits[-1].overall_passed:
            repaired_responses.append(chosen_resp)
            repaired_window_beats.append(chosen_resp.beats)

    stitched_beats = stitch_window_beats(
        [cached_beats, *repaired_window_beats],
        duration_sec=duration_sec,
    )
    covered_sec = sum(b.end_sec - b.start_sec for b in stitched_beats)
    covered_ratio = (
        min(1.0, max(0.0, covered_sec / duration_sec)) if duration_sec > 0.0 else 1.0
    )
    max_internal_gap_sec = _compute_timeline_max_gap(stitched_beats, duration_sec)

    combined_audits = [*existing_cert.window_audits, *new_audits]
    all_canaries = [c for a in combined_audits for c in a.canary_results]
    new_canaries = [c for a in new_audits for c in a.canary_results]
    if new_canaries and existing_cert.mean_canary_match_prob > 0.0:
        new_mean = sum(c.match_probability for c in new_canaries) / len(new_canaries)
        updated_mean_prob = max(
            0.0,
            min(1.0, (existing_cert.mean_canary_match_prob * 0.8 + new_mean * 0.2)),
        )
    elif new_canaries:
        updated_mean_prob = sum(c.match_probability for c in new_canaries) / len(new_canaries)
    else:
        updated_mean_prob = existing_cert.mean_canary_match_prob

    verified_complete = (
        _complete_timeline(stitched_beats, duration_sec)
        and max_internal_gap_sec <= _TIME_EPSILON
        and duration_sec - covered_sec <= _TIME_EPSILON
        and _audited_duration(combined_audits, duration_sec)
        and len(repaired_responses) == len(repair_windows)
    )

    updated_cert = existing_cert.model_copy(
        update={
            "covered_ratio": covered_ratio,
            "max_internal_gap_sec": max_internal_gap_sec,
            "total_windows_audited": len(combined_audits),
            "escalated_windows_count": existing_cert.escalated_windows_count + len(repair_windows),
            "total_canaries_checked": len(all_canaries),
            "canaries_passed": sum(1 for c in all_canaries if c.passed),
            "mean_canary_match_prob": updated_mean_prob,
            "verified_complete": verified_complete,
            "window_audits": combined_audits,
        }
    )

    game_title = existing_index.detected_game_title
    if game_title == "Unknown Game" and repaired_responses:
        game_title = _resolve_detected_game_title(repaired_responses)

    return existing_index.model_copy(
        update={
            "detected_game_title": game_title,
            "beats": stitched_beats,
            "certificate": updated_cert,
        }
    )
