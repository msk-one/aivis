"""Layer 2 scenario selection, 6-FPS precision refinement, calibrated scoring & deduplication."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import TYPE_CHECKING

from pydantic import BaseModel

from aivis.config import AivisSettings
from aivis.models.catalog import (
    CalibratedClipScores,
    CandidateShortlistResponse,
    RefinedClipAnalysis,
    ShortlistedCandidate,
)
from aivis.models.index import BaseVideoIndex
from aivis.models.media import CachedMediaEntry, GeminiFileLease
from aivis.pipeline.verifier import require_verified_indexes

if TYPE_CHECKING:
    from aivis.gemini import GeminiGatewayProtocol


class SelectedClipPlan(BaseModel):
    """Internal plan pairing a verified source index, media paths, refined trim, and scores."""

    source_index: BaseVideoIndex
    media_entry: CachedMediaEntry
    refined: RefinedClipAnalysis
    scores: CalibratedClipScores


def _build_shortlist_prompt(
    video_indexes: list[BaseVideoIndex],
    scenario_prompt: str,
    settings: AivisSettings,
    target_candidates: int | None = None,
) -> str:
    """Build a compact multi-file summary prompt for Pass 2A candidate shortlisting."""
    target_candidates = target_candidates or max(settings.max_clips * 2, 10)
    lines: list[str] = [
        "You are an expert viral gaming video director selecting the strongest candidate clips.",
        "",
        "## Target Scenario / Creative Brief",
        scenario_prompt.strip(),
        "",
        "## Selection Rules",
        f"- Propose up to {target_candidates} high-potential candidate intervals across ALL videos below.",
        "- Put the strongest first. Return an empty list if no moment fits the brief. "
        "Do not fill unused slots with unrelated activity.",
        "- Select active gameplay and relevant player interactions with in-game tools. "
        "For building and tutorial briefs include selection menus, filters, placement controls "
        "and the visible result. Skip unrelated menus, loading screens and dead air.",
        "- Judge actions by their visible results. Ignore catalog totals and small HUD counters "
        "in the indexed descriptions. Do not copy them into the rationale.",
        f"- Prefer moments that can cleanly resolve into {settings.min_clip_sec:.1f}s–{settings.max_clip_sec:.1f}s clips.",
        "- Use exact `file_id` values from the catalog below and absolute timestamps in seconds.",
        "- Ensure `0 <= approx_start_sec < approx_end_sec <= video_duration_sec`.",
        "",
        "## Indexed Source Videos",
    ]

    for idx in video_indexes:
        active_beats = [b for b in idx.beats if b.is_active_gameplay or b.is_tool_interaction]
        lines.append(
            f"### Video file_id={idx.asset.file_id} | path={idx.asset.relative_display_path} "
            f"| game={idx.detected_game_title} | duration={idx.probe.duration_sec:.2f}s"
        )
        if not active_beats:
            lines.append("  (no active gameplay beats)")
            continue
        for beat in active_beats:
            tags_str = ",".join(beat.event_tags) if beat.event_tags else "none"
            speech_part = f" | speech/sfx: {beat.speech_or_sfx_note}" if beat.speech_or_sfx_note else ""
            lines.append(
                f"  - [{beat.start_sec:.2f}s..{beat.end_sec:.2f}s] "
                f"tool_action={beat.is_tool_interaction} intensity={beat.action_intensity}/10 "
                f"audio={beat.audio_reaction_intensity}/10 "
                f"tags=[{tags_str}] {beat.summary}{speech_part}"
            )

    return "\n".join(lines)


def _build_refine_prompt(
    candidate: ShortlistedCandidate,
    video_index: BaseVideoIndex,
    inspect_start: float,
    inspect_end: float,
    scenario_prompt: str,
    settings: AivisSettings,
) -> str:
    """Build the Pass 2B 6-FPS high-resolution precision trim prompt."""
    tags_str = ", ".join(candidate.expected_hook_tags) if candidate.expected_hook_tags else "none"
    return "\n".join(
        [
            "You are a frame-accurate gaming video editor performing high-FPS precision clip trimming.",
            "",
            "## Target Scenario / Creative Brief",
            scenario_prompt.strip(),
            "",
            "## Candidate Context",
            f"- Source file: {video_index.asset.relative_display_path} (file_id={video_index.asset.file_id})",
            f"- Detected game: {video_index.detected_game_title}",
            f"- Full source duration: {video_index.probe.duration_sec:.2f}s",
            f"- Inspected high-FPS window: {inspect_start:.2f}s..{inspect_end:.2f}s",
            f"- Proposed interval: {candidate.approx_start_sec:.2f}s..{candidate.approx_end_sec:.2f}s",
            f"- Initial rationale: {candidate.initial_rationale}",
            f"- Expected hook tags: {tags_str}",
            "",
            "## Precision Trim Instructions",
            f"- Acceptable trimmed duration (`action_end_sec - action_start_sec`): "
            f"{settings.min_clip_sec:.1f}s to {settings.max_clip_sec:.1f}s.",
            "- Report `action_start_sec`, `peak_sec`, and `action_end_sec` as ABSOLUTE timestamps "
            f"from the start of the full source video (0.0 to {video_index.probe.duration_sec:.2f}s), "
            "with `action_start_sec <= peak_sec <= action_end_sec`.",
            "- Set `reject_clip=true` (and explain `rejection_reason`) if high-FPS inspection reveals "
            "idle pause menus, loading screens, glitches, severe frame drops, or no payoff. "
            "A relevant tool selection in a menu is a valid action. Preserve legible controls "
            "through placement and the visible result when the brief calls for them.",
            "- Verify the proposed description against the video. Distinguish previews from "
            "confirmed placements. If a control is unclear, describe only what visibly changes. "
            "Do not infer a key press, toggle or feature from the initial rationale.",
            "- Omit catalog totals, item budgets and small HUD counters from all fields. "
            "Use the object and visible change in the headline. Only include a measurement "
            "if it is legible and important to the action.",
            "- Provide a concise `headline`, accurate `visual_description`, `scenario_fit_rationale`, "
            "`editorial_hook_tags`, `pacing_curve`, timestamped `transcript` (timed relative to clip start), "
            "`notable_sound_cues`, continuity metadata (`game_title`, `map_or_zone`, "
            "`loadout_or_character`, `visual_tone`), and 9:16 vertical reframing coordinates "
            "(`focal_region_9x16`).",
        ]
    )


def shortlist_candidates(
    video_indexes: list[BaseVideoIndex],
    scenario_prompt: str,
    gateway: GeminiGatewayProtocol,
    settings: AivisSettings,
    *,
    per_source: bool = False,
    limit: int | None = None,
) -> list[ShortlistedCandidate]:
    """Pass 2A: Ask Gemini 4 Carbon to propose scenario-matched candidates across all videos."""
    if not video_indexes or (limit is not None and limit <= 0):
        return []

    if per_source:
        # A long first recording can consume every proposal in a single large prompt.
        # Reserve a look at each eligible source before allocating extra proposals.
        counts = {
            idx.asset.file_id: sum(b.is_active_gameplay or b.is_tool_interaction for b in idx.beats)
            for idx in video_indexes
        }
        sources = [idx for idx in video_indexes if counts[idx.asset.file_id]]
        if not sources:
            return []
        budget = limit or max(settings.max_clips * 2, 10)
        # Keep the number of calls bounded even for folders with many tiny recordings.
        groups: list[list[BaseVideoIndex]] = [[] for _ in range(min(budget, len(sources)))]
        for i, idx in enumerate(sources):
            groups[i % len(groups)].append(idx)
        weights = [sum(counts[idx.asset.file_id] for idx in group) for group in groups]
        slots = [1] * len(groups)
        for _ in range(min(budget, sum(weights)) - len(groups)):
            largest = max(range(len(groups)), key=lambda n: weights[n] / slots[n])
            slots[largest] += 1

        def propose(n: int) -> list[ShortlistedCandidate]:
            return shortlist_candidates(
                groups[n], scenario_prompt, gateway, settings, limit=slots[n]
            )

        workers = max(1, min(settings.max_concurrency, len(groups)))
        if workers == 1:
            return [item for n in range(len(groups)) for item in propose(n)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return [item for batch in pool.map(propose, range(len(groups))) for item in batch]

    prompt = _build_shortlist_prompt(video_indexes, scenario_prompt, settings, limit)
    response: CandidateShortlistResponse = gateway.generate_structured_text(
        model=settings.director_model,
        prompt=prompt,
        schema_cls=CandidateShortlistResponse,
        thinking_level="high",
    )

    index_by_file_id = {idx.asset.file_id: idx for idx in video_indexes}
    valid_candidates: list[ShortlistedCandidate] = []

    for cand in response.candidates:
        source_index = index_by_file_id.get(cand.file_id)
        if source_index is None:
            continue

        duration = source_index.probe.duration_sec
        if duration <= 0.0:
            continue
        if cand.approx_start_sec < 0.0 or cand.approx_start_sec >= duration:
            continue
        if cand.approx_end_sec <= cand.approx_start_sec:
            continue

        clamped_end = min(cand.approx_end_sec, duration)
        if clamped_end <= cand.approx_start_sec:
            continue

        if clamped_end != cand.approx_end_sec:
            valid_candidates.append(cand.model_copy(update={"approx_end_sec": clamped_end}))
        else:
            valid_candidates.append(cand)

    return valid_candidates[:limit]


def refine_candidate_high_fps(
    candidate: ShortlistedCandidate,
    video_index: BaseVideoIndex,
    lease: GeminiFileLease,
    scenario_prompt: str,
    gateway: GeminiGatewayProtocol,
    settings: AivisSettings,
) -> RefinedClipAnalysis | None:
    """Pass 2B: Inspect a padded candidate window at high FPS & resolution for exact boundaries."""
    duration = video_index.probe.duration_sec
    if duration <= 0.0:
        return None

    inspect_start = max(0.0, candidate.approx_start_sec - settings.trim_inspect_pad_sec)
    inspect_end = min(duration, candidate.approx_end_sec + settings.trim_inspect_pad_sec)
    if inspect_end <= inspect_start:
        return None

    prompt = _build_refine_prompt(
        candidate=candidate,
        video_index=video_index,
        inspect_start=inspect_start,
        inspect_end=inspect_end,
        scenario_prompt=scenario_prompt,
        settings=settings,
    )

    refined: RefinedClipAnalysis = gateway.analyze_video_window(
        file_uri=lease.file_uri,
        mime_type=lease.mime_type,
        start_sec=inspect_start,
        end_sec=inspect_end,
        fps=settings.trim_fps,
        resolution="high",
        model=settings.director_model,
        prompt=prompt,
        schema_cls=RefinedClipAnalysis,
        thinking_level="high",
    )

    if refined.reject_clip:
        return None

    raw_start = refined.action_start_sec
    raw_peak = refined.peak_sec
    raw_end = refined.action_end_sec
    inspect_span = inspect_end - inspect_start
    if (
        inspect_start >= 10.0
        and 0.0 <= raw_start < min(inspect_span, inspect_start * 0.5)
        and raw_end <= inspect_span + 2.0
    ):
        raw_start += inspect_start
        raw_peak += inspect_start
        raw_end += inspect_start

    action_start = min(max(raw_start, 0.0), duration)
    action_end = min(max(raw_end, 0.0), duration)
    if action_end <= action_start:
        return None

    peak = min(max(raw_peak, action_start), action_end)
    clip_duration = action_end - action_start
    if clip_duration < settings.min_clip_sec or clip_duration > settings.max_clip_sec:
        return None

    resolved_game_title = refined.game_title
    if (not resolved_game_title or resolved_game_title == "Unknown Game") and video_index.detected_game_title:
        resolved_game_title = video_index.detected_game_title

    return refined.model_copy(
        update={
            "action_start_sec": round(action_start, 3),
            "peak_sec": round(peak, 3),
            "action_end_sec": round(action_end, 3),
            "game_title": resolved_game_title,
        }
    )


def deduplicate_and_rank_plans(
    plans: list[SelectedClipPlan],
    min_composite_score: float,
    max_clips: int,
) -> list[SelectedClipPlan]:
    """Filter by composite threshold, sort descending, deduplicate >40% same-file overlaps, and cap."""
    if max_clips <= 0 or not plans:
        return []

    eligible = [p for p in plans if p.scores.composite_score >= min_composite_score]
    eligible.sort(
        key=lambda p: (
            p.scores.composite_score,
            p.scores.scenario_relevance,
            p.scores.virality_potential,
        ),
        reverse=True,
    )

    kept: list[SelectedClipPlan] = []
    for plan in eligible:
        file_id = plan.source_index.asset.file_id
        start_a = plan.refined.action_start_sec
        end_a = plan.refined.action_end_sec
        dur_a = end_a - start_a

        overlaps_higher = False
        for existing in kept:
            if existing.source_index.asset.file_id != file_id:
                continue
            start_b = existing.refined.action_start_sec
            end_b = existing.refined.action_end_sec
            dur_b = end_b - start_b

            overlap_sec = max(0.0, min(end_a, end_b) - max(start_a, start_b))
            min_dur = min(dur_a, dur_b)
            if min_dur > 0.0 and (overlap_sec / min_dur) > 0.40:
                overlaps_higher = True
                break

        if not overlaps_higher:
            kept.append(plan)
            if len(kept) >= max_clips:
                break

    return kept


def select_and_score_clips(
    video_indexes: list[BaseVideoIndex],
    media_by_file_id: dict[str, CachedMediaEntry],
    leases_by_file_id: dict[str, GeminiFileLease],
    scenario_prompt: str,
    gateway: GeminiGatewayProtocol,
    settings: AivisSettings,
    progress_cb: Callable[[str], None] | None = None,
    *,
    per_source: bool = False,
    shortlist_limit: int | None = None,
) -> list[SelectedClipPlan]:
    """Orchestrate Pass 2A shortlist -> Pass 2B high-FPS trim -> calibrated scoring -> rank & dedup."""

    require_verified_indexes(video_indexes)
    source_ids = {idx.asset.file_id for idx in video_indexes}
    if source_ids != media_by_file_id.keys() or source_ids != leases_by_file_id.keys():
        raise ValueError("A verified index and media handle are required for every source.")
    progress_lock = Lock()

    def _notify(msg: str) -> None:
        if progress_cb is not None:
            with progress_lock:
                progress_cb(msg)

    _notify(f"Shortlisting candidates across {len(video_indexes)} indexed video(s)...")
    candidates = shortlist_candidates(
        video_indexes=video_indexes,
        scenario_prompt=scenario_prompt,
        gateway=gateway,
        settings=settings,
        per_source=per_source,
        limit=shortlist_limit,
    )
    _notify(f"Shortlisted {len(candidates)} valid candidate interval(s).")

    index_by_file_id = {idx.asset.file_id: idx for idx in video_indexes}

    def _evaluate_candidate(item: tuple[int, ShortlistedCandidate]) -> SelectedClipPlan | None:
        i, candidate = item
        video_index = index_by_file_id.get(candidate.file_id)
        media_entry = media_by_file_id.get(candidate.file_id)
        lease = leases_by_file_id.get(candidate.file_id)
        if video_index is None or media_entry is None or lease is None:
            return None

        _notify(
            f"Refining candidate {i}/{len(candidates)}: "
            f"{video_index.asset.relative_display_path} "
            f"[{candidate.approx_start_sec:.1f}s..{candidate.approx_end_sec:.1f}s] at {settings.trim_fps:.0f} FPS"
        )
        refined = refine_candidate_high_fps(
            candidate=candidate,
            video_index=video_index,
            lease=lease,
            scenario_prompt=scenario_prompt,
            gateway=gateway,
            settings=settings,
        )
        if refined is None:
            return None

        judge = (
            settings.escalation_model
            if settings.gemini_backend == "antigravity"
            else settings.decision_model
        )
        _notify(f"Scoring refined clip '{refined.headline}' with {judge}...")
        clip_summary = (
            f"Headline: {refined.headline}\n"
            f"Visual Description: {refined.visual_description}\n"
            f"Scenario Fit Rationale: {refined.scenario_fit_rationale}\n"
            f"Hook Tags: {', '.join(refined.editorial_hook_tags) or 'none'}\n"
            f"Pacing Curve: {refined.pacing_curve}"
        )
        scores = gateway.score_candidate_clip(
            file_uri=lease.file_uri,
            mime_type=lease.mime_type,
            start_sec=refined.action_start_sec,
            end_sec=refined.action_end_sec,
            scenario_prompt=scenario_prompt,
            clip_summary=clip_summary,
        )
        return SelectedClipPlan(
            source_index=video_index,
            media_entry=media_entry,
            refined=refined,
            scores=scores,
        )

    indexed_candidates = list(enumerate(candidates, start=1))
    max_workers = min(max(1, len(indexed_candidates)), max(1, settings.max_concurrency))
    if max_workers <= 1 or len(indexed_candidates) <= 1:
        raw_plans = [_evaluate_candidate(item) for item in indexed_candidates]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            raw_plans = list(executor.map(_evaluate_candidate, indexed_candidates))
    scored_plans = [p for p in raw_plans if p is not None]

    ranked = deduplicate_and_rank_plans(
        plans=scored_plans,
        min_composite_score=settings.min_composite_score,
        max_clips=settings.max_clips,
    )
    _notify(f"Selected {len(ranked)} final ranked clip(s) (threshold >= {settings.min_composite_score:.1f}).")
    return ranked
