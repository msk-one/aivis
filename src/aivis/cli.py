"""Typer CLI entry point for AIVIS Stage 1 (`doctor`, `index`, `run`)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aivis.config import AivisSettings
from aivis.drive import DriveAccessError, GDriveClient
from aivis.gemini import GeminiGateway
from aivis.media import detect_nvenc, ffmpeg_version, ffprobe_version
from aivis.pipeline.orchestrator import (
    MissingApiKeyError,
    review_sources,
    run_full_pipeline,
    run_index_pipeline,
    run_prefetch_pipeline,
)
from aivis.pipeline.verifier import require_verified_indexes, verified_index
from aivis.security import redact_secrets

app = typer.Typer(
    name="aivis",
    help="AIVIS Stage 1: Viral Gaming Video Indexing, Anti-Cheat Watch & Precision Clip Pipeline",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)


def _render_error_panel(
    console: Console,
    title: str,
    message: str,
    *,
    extra_secrets: tuple[str | None, ...] = (),
) -> None:
    safe_message = redact_secrets(message, extra_secrets=extra_secrets)
    console.print(Panel(safe_message, title=title, border_style="red", expand=False))


def _load_settings(**overrides: object) -> AivisSettings:
    base = AivisSettings()
    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    if not clean_overrides:
        return base
    return base.model_copy(update=clean_overrides)


@app.command()
def doctor(
    ping_gemini: Annotated[
        bool,
        typer.Option(
            "--ping-gemini",
            help="Send a test request to the selected Gemini backend.",
        ),
    ] = False,
) -> None:
    """Check Python, FFmpeg/FFprobe, NVENC, gdrive CLI auth, and Gemini access."""
    console = Console()
    settings = _load_settings()

    table = Table(title="AIVIS Stage 1 — Environment Diagnostics", show_lines=True)
    table.add_column("Component", style="bold cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Details")

    # Python version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 12)
    table.add_row(
        "Python",
        "[green]OK[/green]" if py_ok else "[red]FAIL[/red]",
        f"Python {py_ver} (requires >=3.12)",
    )

    # FFmpeg
    ff_ok, ff_info = ffmpeg_version()
    table.add_row(
        "FFmpeg",
        "[green]OK[/green]" if ff_ok else "[red]FAIL[/red]",
        ff_info or "ffmpeg not found",
    )

    # FFprobe
    fp_ok, fp_info = ffprobe_version()
    table.add_row(
        "FFprobe",
        "[green]OK[/green]" if fp_ok else "[red]FAIL[/red]",
        fp_info or "ffprobe not found",
    )

    # NVENC GPU support
    nvenc_ok = detect_nvenc() if ff_ok else False
    table.add_row(
        "NVENC GPU",
        "[green]AVAILABLE[/green]" if nvenc_ok else "[yellow]CPU FALLBACK[/yellow]",
        "h264_nvenc hardware encoder ready"
        if nvenc_ok
        else "h264_nvenc unavailable; will fall back to libx264",
    )

    # gdrive CLI version & auth status
    gdrive = GDriveClient(agy_account=settings.agy_account)
    cli_ok, cli_info = gdrive.check_cli()
    table.add_row(
        "gdrive CLI",
        "[green]OK[/green]" if cli_ok else "[yellow]MISSING[/yellow]",
        cli_info,
    )

    if cli_ok:
        auth_ok, auth_info = gdrive.check_auth()
        table.add_row(
            "gdrive Auth",
            "[green]OK[/green]" if auth_ok else "[yellow]NEEDS AUTH[/yellow]",
            auth_info,
        )
    else:
        table.add_row(
            "gdrive Auth",
            "[yellow]SKIPPED[/yellow]",
            "Install/configure gdrive CLI to enable Google Drive access",
        )

    subscription = settings.gemini_backend == "antigravity"
    if subscription:
        ready = bool(shutil.which(settings.agy_bin))
        table.add_row(
            "Antigravity CLI",
            "FOUND" if ready else "MISSING",
            "Uses agy subscription. No API key fallback.",
        )
    else:
        ready = bool(settings.gemini_api_key and settings.gemini_api_key.strip())
        table.add_row(
            "GEMINI_API_KEY",
            "[green]SET[/green]" if ready else "[red]MISSING[/red]",
            "API key detected" if ready else "Set GEMINI_API_KEY or GOOGLE_API_KEY",
        )

    ping_failed = False
    if ping_gemini:
        ping_ok = False
        ping_msg = (
            "Install agy and sign in"
            if subscription
            else "Cannot ping Gemini API without GEMINI_API_KEY"
        )
        if ready:
            from aivis.gemini.antigravity import AntigravityGateway

            try:
                gateway = AntigravityGateway(settings) if subscription else GeminiGateway(settings)
                ping_ok, ping_msg = gateway.ping()
            except (OSError, ValueError) as exc:
                ping_msg = str(exc)
        ping_failed = not ping_ok
        table.add_row(
            "Gemini Live Ping", "[green]OK[/green]" if ping_ok else "[red]FAIL[/red]", ping_msg
        )

    console.print(table)
    if ping_failed:
        raise typer.Exit(code=1)


@app.command()
def prefetch(
    drive_folder_arg: Annotated[
        str | None,
        typer.Argument(
            help="Optional positional Google Drive folder URL or ID.",
        ),
    ] = None,
    drive_folder: Annotated[
        str | None,
        typer.Option(
            "--drive-folder",
            "-d",
            help="Google Drive folder URL or ID to prefetch and proxy locally.",
        ),
    ] = None,
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="Recursively traverse nested subfolders.",
        ),
    ] = True,
) -> None:
    """Download raw Google Drive videos into cache and build 720p30 NVENC analysis proxies."""
    console = Console()
    settings = _load_settings()
    resolved_drive_folder = drive_folder or drive_folder_arg
    if not resolved_drive_folder:
        _render_error_panel(
            console,
            "Invalid Input",
            "Provide a Google Drive folder URL or ID.",
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1)

    try:
        root_id, entries = run_prefetch_pipeline(
            settings=settings,
            drive_folder=resolved_drive_folder,
            recursive=recursive,
            console=console,
        )
    except DriveAccessError as exc:
        _render_error_panel(
            console,
            "Google Drive Access Error",
            str(exc),
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1) from exc
    except (ValueError, FileNotFoundError) as exc:
        _render_error_panel(
            console,
            "Invalid Input",
            str(exc),
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Prefetched Media Cache ({root_id})", show_lines=False)
    table.add_column("Video", style="cyan")
    table.add_column("Resolution", justify="right")
    table.add_column("Duration", justify="right")
    table.add_column("Audio Tracks", justify="right")
    table.add_column("Proxy MB", justify="right")

    for entry in entries:
        proxy_mb = entry.proxy_local_path.stat().st_size / 1_000_000.0
        table.add_row(
            entry.asset.relative_display_path,
            f"{entry.probe.width}x{entry.probe.height}@{entry.probe.fps:.0f}",
            f"{entry.probe.duration_sec:.1f}s",
            str(len(entry.probe.audio_streams)),
            f"{proxy_mb:.1f}",
        )
    console.print(table)


@app.command()
def index(
    drive_folder_arg: Annotated[
        str | None,
        typer.Argument(
            help="Optional positional Google Drive folder URL or ID.",
        ),
    ] = None,
    drive_folder: Annotated[
        str | None,
        typer.Option(
            "--drive-folder",
            "-d",
            help="Google Drive folder URL or ID containing raw gaming videos.",
        ),
    ] = None,
    local_dir: Annotated[
        Path | None,
        typer.Option(
            "--local-dir",
            "-l",
            help="Local directory containing raw gaming videos (offline/local mode).",
        ),
    ] = None,
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="Recursively traverse nested subfolders.",
        ),
    ] = True,
    deep_scan_scenario: Annotated[
        str | None,
        typer.Option(
            "--deep-scan-scenario",
            help="Optional scenario prompt text or file path for scenario-aware Layer 1 deep scan.",
        ),
    ] = None,
    force_rewatch: Annotated[
        bool,
        typer.Option(
            "--force-rewatch",
            help="Ignore cached Layer 1 indexes and re-run full watch + anti-cheat verification.",
        ),
    ] = False,
) -> None:
    """Layer 1: Discover, proxy, watch, and anti-cheat verify 100% of source videos."""
    console = Console()
    settings = _load_settings()
    resolved_drive_folder = drive_folder or drive_folder_arg

    try:
        root_id, video_indexes, _, _ = run_index_pipeline(
            settings=settings,
            drive_folder=resolved_drive_folder,
            local_dir=local_dir,
            recursive=recursive,
            deep_scan_scenario=deep_scan_scenario,
            force_rewatch=force_rewatch,
            console=console,
        )
    except MissingApiKeyError as exc:
        _render_error_panel(
            console,
            "Missing Gemini API Key",
            str(exc),
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1) from exc
    except DriveAccessError as exc:
        _render_error_panel(
            console,
            "Google Drive Access Error",
            str(exc),
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1) from exc
    except (ValueError, FileNotFoundError) as exc:
        _render_error_panel(
            console,
            "Invalid Input",
            str(exc),
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1) from exc

    summary = Table(title=f"Layer 1 Verified Index Summary ({root_id})", show_lines=False)
    summary.add_column("Video", style="cyan")
    summary.add_column("Game")
    summary.add_column("Duration", justify="right")
    summary.add_column("Beats", justify="right")
    summary.add_column("Canaries", justify="right")
    summary.add_column("Verified", justify="center")

    for idx in video_indexes:
        cert = idx.certificate
        summary.add_row(
            idx.asset.relative_display_path,
            idx.detected_game_title,
            f"{cert.duration_sec:.1f}s",
            str(len(idx.beats)),
            f"{cert.canaries_passed}/{cert.total_canaries_checked}",
            "[green]YES[/green]" if verified_index(idx) else "[red]NO[/red]",
        )

    console.print(summary)
    try:
        require_verified_indexes(video_indexes)
    except ValueError as exc:
        _render_error_panel(console, "Incomplete watch", str(exc))
        raise typer.Exit(code=1) from exc


@app.command()
def review(
    scenario: Annotated[str, typer.Option("--scenario", "-s")],
    out: Annotated[Path, typer.Option("--out", "-o")],
    local_dir: Annotated[Path | None, typer.Option("--local-dir", "-l")] = None,
    drive_folder: Annotated[str | None, typer.Option("--drive-folder", "-d")] = None,
    max_clips: Annotated[int, typer.Option("--max-clips", min=1)] = 12,
    min_score: Annotated[float, typer.Option("--min-score", min=0, max=100)] = 55.0,
    deep_scan: Annotated[bool, typer.Option("--deep-scan")] = False,
) -> None:
    """Verify every recording and rank moments for review without cutting or uploading masters."""
    settings = _load_settings(max_clips=max_clips, min_composite_score=min_score)
    try:
        result = review_sources(settings, scenario, out, drive_folder, local_dir, deep_scan)
    except (ValueError, FileNotFoundError, MissingApiKeyError, DriveAccessError) as exc:
        _render_error_panel(
            Console(), "Review failed", str(exc), extra_secrets=(settings.gemini_api_key,)
        )
        raise typer.Exit(code=1) from exc
    typer.echo(f"Ranked moments saved to {result}")


@app.command()
def run(
    drive_folder_arg: Annotated[
        str | None,
        typer.Argument(
            help="Optional positional Google Drive folder URL or ID.",
        ),
    ] = None,
    scenario: Annotated[
        str,
        typer.Option(
            "--scenario",
            "-s",
            help="Creative scenario prompt string OR path to a UTF-8 prompt file.",
        ),
    ] = "",
    drive_folder: Annotated[
        str | None,
        typer.Option(
            "--drive-folder",
            "-d",
            help="Google Drive folder URL or ID containing source videos.",
        ),
    ] = None,
    local_dir: Annotated[
        Path | None,
        typer.Option(
            "--local-dir",
            "-l",
            help="Local directory containing source videos (alternative to --drive-folder).",
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Explicit output directory for the run bundle (defaults to runs/<run_id>).",
        ),
    ] = None,
    handles: Annotated[
        float,
        typer.Option(
            "--handles",
            min=0.0,
            help="Pre- and post-action handle padding in seconds for master clips.",
        ),
    ] = 0.5,
    max_clips: Annotated[
        int,
        typer.Option(
            "--max-clips",
            min=1,
            help="Maximum number of ranked clips to export.",
        ),
    ] = 30,
    min_score: Annotated[
        float,
        typer.Option(
            "--min-score",
            min=0.0,
            max=100.0,
            help="Minimum calibrated composite score (0-100) to keep a clip.",
        ),
    ] = 55.0,
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="Recursively traverse nested subfolders.",
        ),
    ] = True,
    deep_scan: Annotated[
        bool,
        typer.Option(
            "--deep-scan",
            help="Run scenario-aware deep scan during Layer 1 indexing.",
        ),
    ] = False,
    force_rewatch: Annotated[
        bool,
        typer.Option(
            "--force-rewatch",
            help="Bypass Layer 1 index cache and force full re-watch verification.",
        ),
    ] = False,
    upload_drive: Annotated[
        str | None,
        typer.Option(
            "--upload-drive",
            help="Optional Google Drive destination folder URL or ID to upload the finished bundle.",
        ),
    ] = None,
) -> None:
    """Run full Stage 1 pipeline: watch/verify -> shortlist -> 6-FPS trim -> score -> export bundle."""
    console = Console()
    settings = _load_settings(
        handle_pre_sec=handles,
        handle_post_sec=handles,
        max_clips=max_clips,
        min_composite_score=min_score,
    )
    resolved_drive_folder = drive_folder or drive_folder_arg

    try:
        run_dir, manifest = run_full_pipeline(
            settings=settings,
            scenario_arg=scenario,
            drive_folder=resolved_drive_folder,
            local_dir=local_dir,
            out_dir=out,
            recursive=recursive,
            deep_scan=deep_scan,
            force_rewatch=force_rewatch,
            upload_drive_folder=upload_drive,
            console=console,
        )
    except MissingApiKeyError as exc:
        _render_error_panel(
            console,
            "Missing Gemini API Key",
            str(exc),
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1) from exc
    except DriveAccessError as exc:
        _render_error_panel(
            console,
            "Google Drive Access Error",
            str(exc),
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1) from exc
    except (ValueError, FileNotFoundError) as exc:
        _render_error_panel(
            console,
            "Invalid Input",
            str(exc),
            extra_secrets=(settings.gemini_api_key,),
        )
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Exported Viral Clips — {manifest.run_id}", show_lines=False)
    table.add_column("Rank", justify="right", style="bold")
    table.add_column("Clip ID", style="cyan")
    table.add_column("Score", justify="right", style="green")
    table.add_column("Duration", justify="right")
    table.add_column("Headline")

    for clip in manifest.clips:
        table.add_row(
            f"#{clip.rank}",
            clip.clip_id,
            f"{clip.scores.composite_score:.1f}",
            f"{clip.clip_duration_sec:.2f}s",
            clip.headline,
        )

    console.print(table)
    console.print(f"[bold]Bundle Directory:[/bold] {run_dir}")


if __name__ == "__main__":
    app()
