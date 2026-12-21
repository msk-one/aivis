"""End-to-end orchestration for AIVIS Stage 1 indexing and viral clip generation pipelines."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console

from aivis.config import AivisSettings
from aivis.drive import (
    CacheManager,
    DriveAccessError,
    GDriveClient,
    discover_local_videos,
    parse_drive_id,
)
from aivis.media import ensure_analysis_proxy, probe_video
from aivis.models.catalog import ClipCatalogManifest
from aivis.models.index import BaseVideoIndex
from aivis.models.media import CachedMediaEntry, GeminiFileLease
from aivis.pipeline.exporter import export_run_bundle
from aivis.pipeline.selector import SelectedClipPlan, select_and_score_clips
from aivis.pipeline.verifier import require_verified_indexes, verified_index

if TYPE_CHECKING:
    from aivis.gemini import GeminiGatewayProtocol


class MissingApiKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY (or GOOGLE_API_KEY) is required but not configured."""


def resolve_scenario_text(scenario_arg: str) -> str:
    """Resolve a scenario CLI argument: read UTF-8 file contents if it points to a file, else strip text."""
    stripped = scenario_arg.strip()
    if not stripped:
        return ""
    try:
        candidate_path = Path(stripped)
        if candidate_path.is_file():
            return candidate_path.read_text(encoding="utf-8").strip()
    except OSError:
        # Strings with invalid Windows path characters or excessive length are literal prompts.
        pass
    return stripped


def _ensure_gateway(
    settings: AivisSettings,
    gateway: GeminiGatewayProtocol | None,
) -> GeminiGatewayProtocol:
    """Return the injected gateway or construct a production `GeminiGateway` after checking API key."""
    if gateway is not None:
        return gateway
    if settings.gemini_backend == "antigravity":
        from aivis.gemini.antigravity import AntigravityGateway

        return AntigravityGateway(settings)
    if not settings.gemini_api_key or not settings.gemini_api_key.strip():
        raise MissingApiKeyError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
            "Export GEMINI_API_KEY in your shell or add it to a .env file."
        )
    from aivis.gemini import GeminiGateway

    return GeminiGateway(settings)


def _watch_and_verify(
    *,
    media_entry: CachedMediaEntry,
    lease: GeminiFileLease,
    gateway: GeminiGatewayProtocol,
    settings: AivisSettings,
    deep_scan_scenario: str | None,
    progress_cb: Any = None,
) -> BaseVideoIndex:
    """Lazily invoke `aivis.pipeline.verifier.watch_and_verify_video`."""
    from aivis.pipeline.verifier import watch_and_verify_video

    return watch_and_verify_video(
        media_entry=media_entry,
        lease=lease,
        gateway=gateway,
        settings=settings,
        deep_scan_scenario=deep_scan_scenario,
        progress_cb=progress_cb,
    )


def _repair_incomplete_index(
    *,
    existing_index: BaseVideoIndex,
    media_entry: CachedMediaEntry,
    lease: GeminiFileLease,
    gateway: GeminiGatewayProtocol,
    settings: AivisSettings,
    deep_scan_scenario: str | None,
    progress_cb: Any = None,
) -> BaseVideoIndex:
    """Lazily invoke `aivis.pipeline.verifier.repair_incomplete_video_index`."""
    from aivis.pipeline.verifier import repair_incomplete_video_index

    return repair_incomplete_video_index(
        existing_index=existing_index,
        media_entry=media_entry,
        lease=lease,
        gateway=gateway,
        settings=settings,
        deep_scan_scenario=deep_scan_scenario,
        progress_cb=progress_cb,
    )


def run_prefetch_pipeline(
    settings: AivisSettings,
    drive_folder: str,
    recursive: bool = True,
    drive_client: Any = None,
    console: Console | None = None,
) -> tuple[str, list[CachedMediaEntry]]:
    """Discover Drive videos, cache folder manifest, download raw masters, and build NVENC proxies."""
    out_console = console or Console()
    cache = CacheManager(settings.cache_dir)
    client = (
        drive_client
        if drive_client is not None
        else GDriveClient(agy_account=settings.agy_account, synced_folder=settings.synced_drive_folder)
    )

    out_console.print(f"[cyan]Prefetching Google Drive folder:[/cyan] {drive_folder}")
    root_folder_id, assets = client.discover_videos(drive_folder, recursive=recursive)
    cache.save_folder_discovery(root_folder_id, assets)
    if not assets:
        out_console.print("[yellow]No video files discovered.[/yellow]")
        return root_folder_id, []

    total_mb = sum(a.size_bytes for a in assets) / 1_000_000.0
    out_console.print(
        f"[green]Discovered {len(assets)} video(s) ({total_mb:.1f} MB total).[/green]"
    )

    ordered_assets = sorted(assets, key=lambda a: (a.size_bytes, a.relative_display_path))
    entries: list[CachedMediaEntry] = []
    for idx_num, asset in enumerate(ordered_assets, start=1):
        size_mb = asset.size_bytes / 1_000_000.0
        cached_raw = cache.raw_path_for(asset)
        was_cached = cached_raw.exists() and cached_raw.stat().st_size > 0
        action_verb = "Cache hit" if was_cached else "Downloading"
        out_console.print(
            f"[bold][{idx_num}/{len(ordered_assets)}][/bold] {action_verb} "
            f"`{asset.relative_display_path}` ({size_mb:.1f} MB)..."
        )
        raw_path = cache.ensure_raw_downloaded(asset, drive=client)
        probe = probe_video(raw_path)
        proxy_target = cache.proxy_path_for(asset)
        proxy_path = ensure_analysis_proxy(
            raw_path=raw_path,
            probe=probe,
            proxy_out=proxy_target,
            prefer_nvenc=settings.prefer_nvenc,
        )
        proxy_mb = proxy_path.stat().st_size / 1_000_000.0
        out_console.print(
            f"  [green]Ready[/green] — {probe.width}x{probe.height}@{probe.fps:.1f}fps, "
            f"{probe.duration_sec:.1f}s, {len(probe.audio_streams)} audio track(s), "
            f"proxy={proxy_mb:.1f} MB"
        )
        entries.append(
            CachedMediaEntry(
                asset=asset,
                raw_local_path=raw_path,
                proxy_local_path=proxy_path,
                probe=probe,
            )
        )

    entries.sort(key=lambda e: e.asset.relative_display_path)
    return root_folder_id, entries


def run_index_pipeline(
    settings: AivisSettings,
    drive_folder: str | None = None,
    local_dir: Path | None = None,
    recursive: bool = True,
    deep_scan_scenario: str | None = None,
    force_rewatch: bool = False,
    gateway: GeminiGatewayProtocol | None = None,
    drive_client: Any = None,
    console: Console | None = None,
) -> tuple[str, list[BaseVideoIndex], dict[str, CachedMediaEntry], dict[str, GeminiFileLease]]:
    """Discover videos, prepare proxies & Gemini leases, and build/load verified Layer 1 indexes."""
    if drive_folder and local_dir:
        raise ValueError("Specify either `drive_folder` or `local_dir`, not both.")
    if not drive_folder and not local_dir:
        raise ValueError("Must specify either `drive_folder` or `local_dir`.")

    out_console = console or Console()
    cache = CacheManager(settings.cache_dir)

    force_rewatch = force_rewatch or settings.force_rewatch
    if force_rewatch:
        settings = settings.model_copy(update={"force_rewatch": True})
    client: GDriveClient | Any = None
    if local_dir is not None:
        resolved_local = Path(local_dir).resolve()
        root_folder_id = f"local:{resolved_local.as_posix()}"
        out_console.print(f"[cyan]Scanning local directory:[/cyan] {resolved_local}")
        assets = discover_local_videos(resolved_local, recursive=recursive)
    else:
        assert drive_folder is not None
        client = (
            drive_client
            if drive_client is not None
            else GDriveClient(agy_account=settings.agy_account, synced_folder=settings.synced_drive_folder)
        )
        out_console.print(f"[cyan]Discovering Google Drive videos:[/cyan] {drive_folder}")
        parsed_root_id = parse_drive_id(drive_folder)
        try:
            root_folder_id, assets = client.discover_videos(drive_folder, recursive=recursive)
            cache.save_folder_discovery(root_folder_id, assets)
        except DriveAccessError as exc:
            cached_assets = cache.load_folder_discovery(parsed_root_id)
            if cached_assets is not None and all(
                cache.raw_path_for(a).exists() and cache.raw_path_for(a).stat().st_size > 0
                for a in cached_assets
            ):
                out_console.print(
                    "[yellow]Using prefetched Drive folder manifest & local cache "
                    f"({len(cached_assets)} video(s)) after gdrive error: {exc}[/yellow]"
                )
                root_folder_id = parsed_root_id
                assets = cached_assets
            else:
                raise

    if not assets:
        out_console.print("[yellow]No video files discovered.[/yellow]")
        return root_folder_id, [], {}, {}

    out_console.print(f"[green]Discovered {len(assets)} video asset(s).[/green]")

    resolved_deep_scan = (
        resolve_scenario_text(deep_scan_scenario) if deep_scan_scenario else None
    )
    if resolved_deep_scan == "":
        resolved_deep_scan = None
    # Invalidate pre-tool-interaction results and keep subscription/API evidence separate.
    scenario_hash = CacheManager.scenario_hash(
        f"v2:{settings.gemini_backend}:{resolved_deep_scan or ''}"
    )

    active_gateway: GeminiGatewayProtocol | None = gateway
    video_indexes: list[BaseVideoIndex] = []
    media_by_file_id: dict[str, CachedMediaEntry] = {}
    leases_by_file_id: dict[str, GeminiFileLease] = {}

    # Process smallest files first so short/medium clips checkpoint early, then re-sort deterministically.
    ordered_assets = sorted(assets, key=lambda a: (a.size_bytes, a.relative_display_path))
    for idx_num, asset in enumerate(ordered_assets, start=1):
        out_console.print(
            f"[bold][{idx_num}/{len(ordered_assets)}][/bold] Preparing `{asset.relative_display_path}` "
            f"({asset.size_bytes / 1_000_000.0:.1f} MB)..."
        )
        raw_path = cache.ensure_raw_downloaded(asset, drive=client)
        probe = probe_video(raw_path)
        proxy_target = cache.proxy_path_for(asset)
        proxy_path = ensure_analysis_proxy(
            raw_path=raw_path,
            probe=probe,
            proxy_out=proxy_target,
            prefer_nvenc=settings.prefer_nvenc,
        )

        media_entry = CachedMediaEntry(
            asset=asset,
            raw_local_path=raw_path,
            proxy_local_path=proxy_path,
            probe=probe,
        )
        media_by_file_id[asset.file_id] = media_entry

        active_gateway = _ensure_gateway(settings, active_gateway)
        lease = active_gateway.ensure_file_uploaded(
            media_path=proxy_path,
            fingerprint=asset.fingerprint,
            cache=cache,
        )
        leases_by_file_id[asset.file_id] = lease

        cached_index = (
            None
            if force_rewatch
            else cache.load_video_index(asset.fingerprint, scenario_hash=scenario_hash)
        )
        if cached_index is not None and verified_index(cached_index):
            out_console.print(
                f"  [green]Cache hit (100% verified):[/green] "
                f"{cached_index.detected_game_title} ({len(cached_index.beats)} beats)"
            )
            video_indexes.append(cached_index)
            continue

        if cached_index is not None:
            out_console.print(
                f"  [yellow]Partial cache hit[/yellow] "
                f"({cached_index.certificate.covered_ratio * 100:.1f}% cov, "
                f"max_gap={cached_index.certificate.max_internal_gap_sec:.1f}s) — "
                "running surgical gap repair..."
            )
            repaired_index = _repair_incomplete_index(
                existing_index=cached_index,
                media_entry=media_entry,
                lease=lease,
                gateway=active_gateway,
                settings=settings,
                deep_scan_scenario=resolved_deep_scan,
                progress_cb=lambda msg: out_console.print(f"    [dim]{msg}[/dim]"),
            )
            if repaired_index.deep_scan_scenario_hash != scenario_hash:
                repaired_index = repaired_index.model_copy(
                    update={"deep_scan_scenario_hash": scenario_hash}
                )
            cache.save_video_index(repaired_index)
            status_label = (
                "[green]REPAIRED & VERIFIED 100%[/green]"
                if verified_index(repaired_index)
                else "[yellow]PARTIAL[/yellow]"
            )
            out_console.print(
                f"  {status_label} — {repaired_index.detected_game_title} "
                f"({len(repaired_index.beats)} beats, "
                f"cov={repaired_index.certificate.covered_ratio * 100:.1f}%, "
                f"mean_canary={repaired_index.certificate.mean_canary_match_prob:.2f})"
            )
            video_indexes.append(repaired_index)
            continue

        out_console.print(
            f"  [cyan]Watching & anti-cheat verifying[/cyan] `{asset.relative_display_path}` "
            f"({probe.duration_sec:.1f}s)..."
        )
        video_index = _watch_and_verify(
            media_entry=media_entry,
            lease=lease,
            gateway=active_gateway,
            settings=settings,
            deep_scan_scenario=resolved_deep_scan,
            progress_cb=lambda msg: out_console.print(f"    [dim]{msg}[/dim]"),
        )
        if video_index.deep_scan_scenario_hash != scenario_hash:
            video_index = video_index.model_copy(
                update={"deep_scan_scenario_hash": scenario_hash}
            )
        cache.save_video_index(video_index)
        status_label = (
            "[green]VERIFIED 100%[/green]"
            if verified_index(video_index)
            else "[yellow]INCOMPLETE[/yellow]"
        )
        out_console.print(
            f"  {status_label} — {video_index.detected_game_title} "
            f"({len(video_index.beats)} beats, "
            f"canaries {video_index.certificate.canaries_passed}/{video_index.certificate.total_canaries_checked})"
        )
        video_indexes.append(video_index)

    video_indexes.sort(key=lambda idx: idx.asset.relative_display_path)
    return root_folder_id, video_indexes, media_by_file_id, leases_by_file_id


def _rank_sources(
    settings: AivisSettings,
    scenario_arg: str,
    drive_folder: str | None = None,
    local_dir: Path | None = None,
    out_dir: Path | None = None,
    recursive: bool = True,
    deep_scan: bool = False,
    force_rewatch: bool = False,
    gateway: GeminiGatewayProtocol | None = None,
    drive_client: Any = None,
    console: Console | None = None,
    *,
    save_observations: bool = False,
) -> tuple[Path, str, str, str, list[BaseVideoIndex], list[SelectedClipPlan]]:
    """Index and rank moments without writing master clips."""
    out_console = console or Console()
    scenario_prompt = resolve_scenario_text(scenario_arg)
    if not scenario_prompt:
        raise ValueError("Scenario prompt cannot be empty.")

    active_gateway = _ensure_gateway(settings, gateway)
    deep_scan_scenario = scenario_prompt if deep_scan else None

    root_folder_id, video_indexes, media_by_file_id, leases_by_file_id = run_index_pipeline(
        settings=settings,
        drive_folder=drive_folder,
        local_dir=local_dir,
        recursive=recursive,
        deep_scan_scenario=deep_scan_scenario,
        force_rewatch=force_rewatch,
        gateway=active_gateway,
        drive_client=drive_client,
        console=out_console,
    )

    run_id = f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(out_dir) if out_dir is not None else (settings.runs_dir / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    if save_observations:
        observations = run_dir / "indexes"
        observations.mkdir()
        for i, index in enumerate(video_indexes):
            (observations / f"{i:03}.json").write_text(
                index.model_dump_json(
                    indent=2,
                    exclude={"asset": {"local_source_path", "parent_folder_id"}}
                    if index.asset.local_source_path
                    else {"asset": {"local_source_path"}},
                ),
                encoding="utf-8",
            )
    audit = {
        "run_id": run_id,
        "total_source_videos": len(video_indexes),
        "all_videos_verified_100_percent": bool(video_indexes)
        and all(verified_index(idx) for idx in video_indexes),
        "certificates": [idx.certificate.model_dump(mode="json") for idx in video_indexes],
    }
    (run_dir / "watch_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    require_verified_indexes(video_indexes)
    ranked_plans = select_and_score_clips(
        video_indexes=video_indexes,
        media_by_file_id=media_by_file_id,
        leases_by_file_id=leases_by_file_id,
        scenario_prompt=scenario_prompt,
        gateway=active_gateway,
        settings=settings,
        per_source=settings.gemini_backend == "antigravity",
        progress_cb=lambda msg: out_console.print(f"[cyan]{msg}[/cyan]"),
    )

    return run_dir, run_id, root_folder_id, scenario_prompt, video_indexes, ranked_plans


def review_sources(
    settings: AivisSettings,
    scenario_arg: str,
    out_dir: Path,
    drive_folder: str | None = None,
    local_dir: Path | None = None,
    deep_scan: bool = False,
    gateway: GeminiGatewayProtocol | None = None,
) -> Path:
    """Save the complete descriptions and ranked source intervals without cutting media."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("Choose an empty review directory to avoid mixing runs.")
    root, run_id, _, prompt, _, plans = _rank_sources(
        settings,
        scenario_arg,
        drive_folder,
        local_dir,
        out_dir,
        deep_scan=deep_scan,
        gateway=gateway,
        save_observations=True,
    )
    payload = {
        "run_id": run_id,
        "scenario": prompt,
        "backend": settings.gemini_backend,
        "scoring_model": settings.escalation_model
        if settings.gemini_backend == "antigravity"
        else settings.decision_model,
        "moments": [
            {
                "rank": rank,
                "source_file_id": plan.source_index.asset.file_id,
                "source": plan.source_index.asset.relative_display_path,
                "analysis": plan.refined.model_dump(mode="json"),
                "scores": plan.scores.model_dump(mode="json"),
            }
            for rank, plan in enumerate(plans, start=1)
        ],
    }
    result = root / "ranked.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_full_pipeline(
    settings: AivisSettings,
    scenario_arg: str,
    drive_folder: str | None = None,
    local_dir: Path | None = None,
    out_dir: Path | None = None,
    recursive: bool = True,
    deep_scan: bool = False,
    force_rewatch: bool = False,
    upload_drive_folder: str | None = None,
    gateway: GeminiGatewayProtocol | None = None,
    drive_client: Any = None,
    console: Console | None = None,
) -> tuple[Path, ClipCatalogManifest]:
    """Execute Stage 1 end-to-end: index/verify -> shortlist/trim/score -> cut/export -> optional upload."""
    out_console = console or Console()
    run_dir, run_id, root_folder_id, scenario_prompt, video_indexes, ranked_plans = _rank_sources(
        settings,
        scenario_arg,
        drive_folder,
        local_dir,
        out_dir,
        recursive,
        deep_scan,
        force_rewatch,
        gateway,
        drive_client,
        out_console,
    )
    out_console.print(
        f"[cyan]Exporting {len(ranked_plans)} master clip(s) and handoff bundle to[/cyan] {run_dir}"
    )
    manifest = export_run_bundle(
        run_dir=run_dir,
        run_id=run_id,
        drive_root_folder_id=root_folder_id,
        scenario_prompt=scenario_prompt,
        deep_scan_used=deep_scan,
        video_indexes=video_indexes,
        ranked_plans=ranked_plans,
        settings=settings,
    )

    if upload_drive_folder:
        uploader = (
            drive_client
            if drive_client is not None
            else GDriveClient(agy_account=settings.agy_account)
        )
        out_console.print(
            f"[cyan]Uploading run bundle to Google Drive folder:[/cyan] {upload_drive_folder}"
        )
        uploaded_map = uploader.upload_run_bundle(run_dir, upload_drive_folder)
        out_console.print(
            f"[green]Uploaded {len(uploaded_map)} artifact(s) to Google Drive.[/green]"
        )

    out_console.print(
        f"[bold green]Run complete![/bold green] Catalog: {run_dir / 'index.md'} | "
        f"Manifest: {run_dir / 'manifest.json'} | Clips: {len(manifest.clips)}"
    )
    return run_dir, manifest
