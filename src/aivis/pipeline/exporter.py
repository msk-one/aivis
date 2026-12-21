"""Clip master cutting, manifest/audit serialization, and GPT Astra 6.3 / Fable 5.2 Markdown catalog exporter."""

from __future__ import annotations

import inspect
import json
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aivis.config import AivisSettings
from aivis.models.catalog import (
    AudioStemExport,
    CatalogClip,
    ClipCatalogManifest,
    TranscriptSegment,
)
from aivis.models.index import BaseVideoIndex
from aivis.models.media import VideoProbeMeta
from aivis.pipeline.selector import SelectedClipPlan
from aivis.pipeline.verifier import require_verified_indexes


def slugify(text: str, max_len: int = 36) -> str:
    """Convert a headline into a filesystem-safe lowercase ASCII slug."""
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", normalized.lower()).strip("_")
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_")
    return cleaned or "clip"


def _md_escape(text: str) -> str:
    """Escape pipes and newlines for Markdown table cells."""
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def _format_duration(seconds: float) -> str:
    """Format seconds into a compact human-readable duration string."""
    if seconds >= 60.0:
        mins = int(seconds // 60)
        rem = seconds - (mins * 60)
        return f"{mins}m {rem:05.2f}s"
    return f"{seconds:.2f}s"


def render_index_markdown(
    manifest: ClipCatalogManifest,
    game_titles_by_file_id: dict[str, str] | None = None,
) -> str:
    """Render an LLM-optimized Markdown clip catalog tailored for GPT Astra 6.3 and Fable 5.2."""
    game_lookup: dict[str, str] = {}
    if game_titles_by_file_id:
        game_lookup.update(game_titles_by_file_id)
    for clip in manifest.clips:
        game_lookup.setdefault(clip.source_file_id, clip.detected_game_title)

    verify_status = (
        "PASSED — 100% Verified Complete"
        if manifest.all_videos_verified_100_percent
        else "WARNING — Incomplete Watch Verification"
    )

    lines: list[str] = [
        "# AIVIS Stage 1 — Viral Gaming Clip Catalog (GPT Astra 6.3 / Fable 5.2 Handoff)",
        "",
        "## Run Metadata",
        f"- **Run ID:** `{manifest.run_id}`",
        f"- **Created UTC:** `{manifest.created_at_utc.isoformat()}`",
        f"- **Drive Root Folder:** `{manifest.drive_root_folder_id}`",
        f"- **Scenario Prompt:** {manifest.scenario_prompt.strip()}",
        f"- **Deep Scan Used:** `{'Yes' if manifest.deep_scan_used else 'No'}`",
        f"- **Total Source Videos:** `{manifest.total_source_videos}`",
        f"- **100% Watch Verification:** **{verify_status}**",
        f"- **Selected Master Clips:** `{len(manifest.clips)}`",
        "",
        "## Source Watch Integrity Table",
        "",
        "| Subfolder / File | Game | Duration | Coverage % | Max Gap | Canaries Passed | Mean Canary Match % | Escalations | Verified |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    if not manifest.source_certificates:
        lines.append("| _(none)_ | — | — | — | — | — | — | — | — |")
    else:
        for cert in manifest.source_certificates:
            game_name = _md_escape(game_lookup.get(cert.file_id, "Unknown Game"))
            coverage_pct = f"{cert.covered_ratio * 100:.1f}%"
            max_gap = f"{cert.max_internal_gap_sec:.2f}s"
            canaries_str = f"{cert.canaries_passed}/{cert.total_canaries_checked}"
            mean_match_pct = f"{cert.mean_canary_match_prob * 100:.1f}%"
            verified_badge = "YES" if cert.verified_complete else "NO"
            lines.append(
                f"| `{_md_escape(cert.relative_display_path)}` | {game_name} | "
                f"{_format_duration(cert.duration_sec)} | {coverage_pct} | {max_gap} | "
                f"{canaries_str} | {mean_match_pct} | {cert.escalated_windows_count} | {verified_badge} |"
            )

    lines.extend(
        [
            "",
            "## Ranked Flat Clip Catalog Quick-Reference",
            "",
            "| Rank | Clip ID | Subfolder / Source | Game | Duration | Composite | Scenario Fit | Virality | Hook 2s | Headline |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    if not manifest.clips:
        lines.append("| — | — | _(no clips selected)_ | — | — | — | — | — | — | — |")
    else:
        for clip in manifest.clips:
            lines.append(
                f"| #{clip.rank} | `{clip.clip_id}` | `{_md_escape(clip.source_relative_path)}` | "
                f"{_md_escape(clip.detected_game_title)} | {clip.clip_duration_sec:.2f}s | "
                f"{clip.scores.composite_score:.1f} | {clip.scores.scenario_relevance:.1f} | "
                f"{clip.scores.virality_potential:.1f} | {clip.scores.hook_strength_first_2s:.1f} | "
                f"{_md_escape(clip.headline)} |"
            )

    lines.extend(["", "## Detailed Per-Clip Cards", ""])

    if not manifest.clips:
        lines.append("_No clips met the calibrated quality and scenario relevance thresholds for this run._")
        lines.append("")
        return "\n".join(lines)

    for clip in manifest.clips:
        lines.append(f"### #{clip.rank} — {clip.clip_id}: {clip.headline}")
        lines.append("")
        lines.append(f"- **File Path:** `{clip.clip_relpath}`")
        lines.append(
            f"- **Source Asset:** `{clip.source_relative_path}` "
            f"(file_id=`{clip.source_file_id}`, verified_100%=`{clip.source_verified_complete}`)"
        )

        # Audio stems list
        if clip.audio_tracks:
            stems_formatted: list[str] = []
            for track in clip.audio_tracks:
                stem_suffix = f", stem=`{track.stem_relpath}`" if track.stem_relpath else ""
                stems_formatted.append(
                    f"Track {track.track_order} ({track.inferred_role}, {track.codec}, {track.channels}ch{stem_suffix})"
                )
            lines.append(f"- **Audio Stems:** {'; '.join(stems_formatted)}")
        else:
            lines.append("- **Audio Stems:** _None detected_")

        # Exact Source & Clip-Local Timing Breakdown
        lines.append(
            f"- **Source Timing:** Cut `{clip.source_cut_start_sec:.2f}s..{clip.source_cut_end_sec:.2f}s` "
            f"| Action Start `{clip.source_action_start_sec:.2f}s` "
            f"| Peak Impact `{clip.source_peak_sec:.2f}s` "
            f"| Action End `{clip.source_action_end_sec:.2f}s`"
        )
        lines.append(
            f"- **Clip-Local Timing (Duration `{clip.clip_duration_sec:.2f}s`):** "
            f"Handle Pre: `0.00s..{clip.handle_pre_sec:.2f}s` "
            f"| Action Start: `{clip.in_clip_action_start_sec:.2f}s` "
            f"| Peak Impact: `{clip.in_clip_peak_sec:.2f}s` "
            f"| Action End: `{clip.in_clip_action_end_sec:.2f}s` "
            f"| Handle Post: `{clip.in_clip_action_end_sec:.2f}s..{clip.clip_duration_sec:.2f}s`"
        )

        # Calibrated Scores & Confidence
        s = clip.scores
        lines.append(
            f"- **Calibrated Scores:** Composite `{s.composite_score:.1f}/100` "
            f"| Scenario Fit `{s.scenario_relevance:.1f}` "
            f"| Virality `{s.virality_potential:.1f}` "
            f"| Hook 2s `{s.hook_strength_first_2s:.1f}` "
            f"| Visual Clarity `{s.visual_clarity:.1f}` "
            f"| Audio Energy `{s.audio_reaction_energy:.1f}` "
            f"| Confidence `{s.mean_confidence * 100:.1f}%`"
        )

        # Rationale & Visual Description
        lines.append(f"- **Scenario Fit Rationale:** {clip.scenario_fit_rationale}")
        lines.append(f"- **Visual Description:** {clip.visual_description}")

        # Editorial metadata & continuity
        tags_str = ", ".join(f"`{t}`" for t in clip.editorial_hook_tags) if clip.editorial_hook_tags else "_none_"
        lines.append(f"- **Editorial Hook Tags:** {tags_str} | **Pacing Curve:** `{clip.pacing_curve}`")

        game_title = clip.continuity_tags.get("game_title", clip.detected_game_title)
        map_or_zone = clip.continuity_tags.get("map_or_zone", "unknown")
        loadout_or_char = clip.continuity_tags.get("loadout_or_character", "unknown")
        visual_tone = clip.continuity_tags.get("visual_tone", "dynamic")
        lines.append(
            f"- **Continuity Tags:** `game_title={game_title}`, `map_or_zone={map_or_zone}`, "
            f"`loadout_or_character={loadout_or_char}`, `visual_tone={visual_tone}`"
        )

        # 9:16 Vertical Reframing Coordinates
        focal = clip.focal_region_9x16
        facecam_str = (
            f"facecam_box=`{[round(v, 3) for v in focal.facecam_box_norm]}`"
            if focal.has_facecam and focal.facecam_box_norm
            else ("has_facecam=`True` (box unspecified)" if focal.has_facecam else "has_facecam=`False`")
        )
        lines.append(
            f"- **9:16 Vertical Reframing:** `center_x={focal.center_x_norm:.3f}`, "
            f"`center_y={focal.center_y_norm:.3f}`, "
            f"`crop_width={focal.recommended_crop_width_norm:.4f}`, {facecam_str}"
        )
        if focal.critical_hud_notes or focal.reframing_advice:
            hud_part = f"HUD Notes: {focal.critical_hud_notes}" if focal.critical_hud_notes else ""
            advice_part = f"Reframing Advice: {focal.reframing_advice}" if focal.reframing_advice else ""
            sep = " | " if hud_part and advice_part else ""
            lines.append(f"  - {hud_part}{sep}{advice_part}")

        # Transcript & Notable Sound Cues
        if clip.transcript:
            lines.append("- **Timestamped Transcript:**")
            for seg in clip.transcript:
                lines.append(
                    f"  - `[{seg.start_in_clip_sec:.2f}s..{seg.end_in_clip_sec:.2f}s]` "
                    f"**{seg.speaker_or_source}** ({seg.tone_or_emotion}): \"{seg.text}\""
                )
        else:
            lines.append("- **Timestamped Transcript:** _No spoken dialogue_")

        if clip.notable_sound_cues:
            cues_str = "; ".join(clip.notable_sound_cues)
            lines.append(f"- **Notable Sound Cues:** {cues_str}")
        else:
            lines.append("- **Notable Sound Cues:** _None noted_")

        lines.append("")

    return "\n".join(lines)


def _default_audio_tracks_from_probe(probe: VideoProbeMeta) -> list[AudioStemExport]:
    """Build fallback AudioStemExport entries from FFprobe audio stream metadata."""
    tracks: list[AudioStemExport] = []
    for stream in probe.audio_streams:
        role = stream.title_or_tag or (
            "mixed_or_primary" if stream.audio_track_order == 0 else f"audio_track_{stream.audio_track_order}"
        )
        tracks.append(
            AudioStemExport(
                track_order=stream.audio_track_order,
                inferred_role=role,
                codec=stream.codec_name,
                channels=stream.channels,
                stem_relpath=None,
            )
        )
    return tracks


def _normalize_transcript_for_clip(
    segments: list[TranscriptSegment],
    handle_pre_sec: float,
    clip_duration_sec: float,
) -> list[TranscriptSegment]:
    """Clamp transcript timestamps within [0.0, clip_duration_sec] preserving valid ranges."""
    normalized: list[TranscriptSegment] = []
    for seg in segments:
        start = min(max(seg.start_in_clip_sec, 0.0), clip_duration_sec)
        end = min(max(seg.end_in_clip_sec, start), clip_duration_sec)
        normalized.append(
            seg.model_copy(
                update={
                    "start_in_clip_sec": round(start, 3),
                    "end_in_clip_sec": round(end, 3),
                }
            )
        )
    return normalized


def _resolve_default_cutter() -> Callable[..., Any]:
    """Lazily import `cut_master_clip` from `aivis.media.ffmpeg`."""
    from aivis.media.ffmpeg import cut_master_clip

    return cut_master_clip


def _compute_fallback_timings(
    duration_sec: float,
    action_start_sec: float,
    peak_sec: float,
    action_end_sec: float,
    handle_pre_sec: float,
    handle_post_sec: float,
) -> dict[str, float]:
    cut_start = max(0.0, action_start_sec - handle_pre_sec)
    cut_end = min(duration_sec, action_end_sec + handle_post_sec)
    clip_duration = max(0.0, cut_end - cut_start)
    actual_pre = max(0.0, action_start_sec - cut_start)
    actual_post = max(0.0, cut_end - action_end_sec)
    in_clip_action_start = actual_pre
    in_clip_peak = max(in_clip_action_start, min(clip_duration, peak_sec - cut_start))
    in_clip_action_end = max(in_clip_peak, min(clip_duration, action_end_sec - cut_start))
    return {
        "source_cut_start_sec": round(cut_start, 3),
        "source_cut_end_sec": round(cut_end, 3),
        "clip_duration_sec": round(clip_duration, 3),
        "handle_pre_sec": round(actual_pre, 3),
        "handle_post_sec": round(actual_post, 3),
        "in_clip_action_start_sec": round(in_clip_action_start, 3),
        "in_clip_peak_sec": round(in_clip_peak, 3),
        "in_clip_action_end_sec": round(in_clip_action_end, 3),
    }


def _invoke_cutter(
    cutter_fn: Callable[..., Any],
    *,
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
    settings: AivisSettings,
) -> tuple[dict[str, float], list[AudioStemExport]]:
    """Invoke `cut_master_clip` (or a mock cutter) and normalize `(timings, audio_tracks)`."""
    fallback_timings = _compute_fallback_timings(
        duration_sec=probe.duration_sec,
        action_start_sec=action_start_sec,
        peak_sec=peak_sec,
        action_end_sec=action_end_sec,
        handle_pre_sec=handle_pre_sec,
        handle_post_sec=handle_post_sec,
    )

    sig = inspect.signature(cutter_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    canonical_kwargs: dict[str, Any] = {
        "raw_path": raw_path,
        "probe": probe,
        "action_start_sec": action_start_sec,
        "peak_sec": peak_sec,
        "action_end_sec": action_end_sec,
        "handle_pre_sec": handle_pre_sec,
        "handle_post_sec": handle_post_sec,
        "out_mp4": out_mp4,
        "stems_dir": stems_dir,
        "clip_id": clip_id,
        "cq_or_crf": settings.video_cq_or_crf,
        "prefer_nvenc": settings.prefer_nvenc,
    }
    alias_kwargs: dict[str, Any] = {
        **canonical_kwargs,
        "output_path": out_mp4,
        "start_sec": fallback_timings["source_cut_start_sec"],
        "end_sec": fallback_timings["source_cut_end_sec"],
        "settings": settings,
    }

    if has_var_kw:
        call_kwargs = canonical_kwargs
    else:
        call_kwargs = {name: alias_kwargs[name] for name in params if name in alias_kwargs}

    result = cutter_fn(**call_kwargs)

    timings = dict(fallback_timings)
    raw_tracks: Any = None
    if isinstance(result, tuple) and len(result) == 2:
        returned_timings, raw_tracks = result
        if isinstance(returned_timings, dict):
            timings.update(returned_timings)
    elif isinstance(result, list):
        raw_tracks = result

    if isinstance(raw_tracks, list):
        parsed_tracks: list[AudioStemExport] = []
        for item in raw_tracks:
            if isinstance(item, AudioStemExport):
                parsed_tracks.append(item)
            elif isinstance(item, dict):
                parsed_tracks.append(AudioStemExport.model_validate(item))
        return timings, parsed_tracks

    return timings, _default_audio_tracks_from_probe(probe)


def export_run_bundle(
    run_dir: Path,
    run_id: str,
    drive_root_folder_id: str,
    scenario_prompt: str,
    deep_scan_used: bool,
    video_indexes: list[BaseVideoIndex],
    ranked_plans: list[SelectedClipPlan],
    settings: AivisSettings,
    cutter_fn: Callable[..., Any] | None = None,
) -> ClipCatalogManifest:
    """Cut ranked master clips and emit manifest.json, watch_audit.json, and index.md."""
    require_verified_indexes(video_indexes)
    by_id = {idx.asset.file_id: idx for idx in video_indexes}
    if any(by_id.get(plan.media_entry.asset.file_id) != plan.source_index for plan in ranked_plans):
        raise ValueError("Every export must match a verified recording.")
    run_dir = Path(run_dir)
    clips_dir = run_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    has_multitrack = any(len(plan.media_entry.probe.audio_streams) > 1 for plan in ranked_plans)
    stems_dir: Path | None = None
    if has_multitrack:
        stems_dir = clips_dir / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)

    active_cutter = cutter_fn if cutter_fn is not None else _resolve_default_cutter()
    catalog_clips: list[CatalogClip] = []

    clips_dir_resolved = clips_dir.resolve()
    for rank, plan in enumerate(ranked_plans, start=1):
        clip_id = f"clip_{rank:03d}"
        slug = slugify(plan.refined.headline)
        clip_filename = f"{clip_id}_{slug}.mp4"
        clip_relpath = f"clips/{clip_filename}"
        out_clip_path = clips_dir / clip_filename
        if not out_clip_path.resolve().is_relative_to(clips_dir_resolved):
            raise ValueError(
                f"Output clip path escapes clips directory ({clips_dir_resolved}): {out_clip_path}"
            )

        action_start = plan.refined.action_start_sec
        peak_sec = plan.refined.peak_sec
        action_end = plan.refined.action_end_sec

        clip_stems_dir = stems_dir if len(plan.media_entry.probe.audio_streams) > 1 else None
        timings, audio_tracks = _invoke_cutter(
            active_cutter,
            raw_path=plan.media_entry.raw_local_path,
            probe=plan.media_entry.probe,
            action_start_sec=action_start,
            peak_sec=peak_sec,
            action_end_sec=action_end,
            handle_pre_sec=settings.handle_pre_sec,
            handle_post_sec=settings.handle_post_sec,
            out_mp4=out_clip_path,
            stems_dir=clip_stems_dir,
            clip_id=clip_id,
            settings=settings,
        )

        cut_start = float(timings["source_cut_start_sec"])
        cut_end = float(timings["source_cut_end_sec"])
        clip_duration = float(timings["clip_duration_sec"])
        actual_handle_pre = float(timings["handle_pre_sec"])
        actual_handle_post = float(timings["handle_post_sec"])
        in_clip_action_start = float(timings["in_clip_action_start_sec"])
        in_clip_peak = float(timings["in_clip_peak_sec"])
        in_clip_action_end = float(timings["in_clip_action_end_sec"])

        # Normalize relative stem paths to forward slashes relative to run_dir
        normalized_tracks: list[AudioStemExport] = []
        for track in audio_tracks:
            stem_rel = track.stem_relpath
            if stem_rel:
                stem_path = Path(stem_rel)
                if stem_path.is_absolute():
                    try:
                        stem_rel = stem_path.relative_to(run_dir).as_posix()
                    except ValueError:
                        stem_rel = stem_path.as_posix()
                else:
                    stem_rel = stem_rel.replace("\\", "/")
            normalized_tracks.append(track.model_copy(update={"stem_relpath": stem_rel}))

        game_title = (
            plan.refined.game_title
            if plan.refined.game_title and plan.refined.game_title != "Unknown Game"
            else plan.source_index.detected_game_title
        )
        continuity_tags = {
            "game_title": game_title,
            "map_or_zone": plan.refined.map_or_zone,
            "loadout_or_character": plan.refined.loadout_or_character,
            "visual_tone": plan.refined.visual_tone,
        }

        transcript = _normalize_transcript_for_clip(
            plan.refined.transcript,
            handle_pre_sec=actual_handle_pre,
            clip_duration_sec=clip_duration,
        )

        catalog_clips.append(
            CatalogClip(
                clip_id=clip_id,
                rank=rank,
                source_file_id=plan.source_index.asset.file_id,
                source_filename=plan.source_index.asset.name,
                source_subfolder=plan.source_index.asset.relative_folder_path,
                source_relative_path=plan.source_index.asset.relative_display_path,
                detected_game_title=game_title,
                clip_relpath=clip_relpath,
                source_cut_start_sec=cut_start,
                source_action_start_sec=action_start,
                source_peak_sec=peak_sec,
                source_action_end_sec=action_end,
                source_cut_end_sec=cut_end,
                clip_duration_sec=clip_duration,
                handle_pre_sec=actual_handle_pre,
                handle_post_sec=actual_handle_post,
                in_clip_action_start_sec=in_clip_action_start,
                in_clip_peak_sec=in_clip_peak,
                in_clip_action_end_sec=in_clip_action_end,
                headline=plan.refined.headline,
                visual_description=plan.refined.visual_description,
                scenario_fit_rationale=plan.refined.scenario_fit_rationale,
                editorial_hook_tags=list(plan.refined.editorial_hook_tags),
                pacing_curve=plan.refined.pacing_curve,
                transcript=transcript,
                notable_sound_cues=list(plan.refined.notable_sound_cues),
                continuity_tags=continuity_tags,
                focal_region_9x16=plan.refined.focal_region_9x16,
                audio_tracks=normalized_tracks,
                scores=plan.scores,
                source_verified_complete=plan.source_index.certificate.verified_complete,
            )
        )

    source_certificates = [idx.certificate for idx in video_indexes]
    all_verified = bool(video_indexes) and all(cert.verified_complete for cert in source_certificates)

    manifest = ClipCatalogManifest(
        run_id=run_id,
        drive_root_folder_id=drive_root_folder_id,
        scenario_prompt=scenario_prompt,
        deep_scan_used=deep_scan_used,
        total_source_videos=len(video_indexes),
        all_videos_verified_100_percent=all_verified,
        source_certificates=source_certificates,
        clips=catalog_clips,
    )

    game_titles_by_file_id = {idx.asset.file_id: idx.detected_game_title for idx in video_indexes}

    # Write manifest.json
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    # Write watch_audit.json
    audit_payload = {
        "schema_version": manifest.schema_version,
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc.isoformat(),
        "drive_root_folder_id": manifest.drive_root_folder_id,
        "total_source_videos": manifest.total_source_videos,
        "all_videos_verified_100_percent": manifest.all_videos_verified_100_percent,
        "certificates": [cert.model_dump(mode="json") for cert in source_certificates],
    }
    audit_path = run_dir / "watch_audit.json"
    audit_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    # Write index.md
    index_md_path = run_dir / "index.md"
    index_md_path.write_text(
        render_index_markdown(manifest, game_titles_by_file_id=game_titles_by_file_id),
        encoding="utf-8",
    )

    return manifest
