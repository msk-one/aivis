"""Unit tests for Google Drive CLI wrapper, local discovery, and CacheManager."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from aivis.drive import (
    VIDEO_EXTENSIONS,
    CacheManager,
    DriveAccessError,
    GDriveClient,
    discover_local_videos,
    parse_drive_id,
)
from aivis.models.index import (
    BaseVideoIndex,
    MicroBeat,
    VisualProofAnchor,
    WatchIntegrityCertificate,
)
from aivis.models.media import DriveVideoAsset, GeminiFileLease, VideoProbeMeta


def _make_proc(
    args: list[str],
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=args,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _sample_asset(
    *,
    file_id: str = "file_123",
    name: str = "clutch_match.mp4",
    local_source_path: str | None = None,
) -> DriveVideoAsset:
    return DriveVideoAsset(
        file_id=file_id,
        name=name,
        mime_type="video/mp4",
        size_bytes=4096,
        md5_checksum="abc123def456",
        modified_time="2026-12-01T10:00:00Z",
        parent_folder_id="root_folder",
        relative_folder_path="Session1",
        local_source_path=local_source_path,
    )


def _sample_index(
    asset: DriveVideoAsset,
    *,
    scenario_hash: str | None = None,
) -> BaseVideoIndex:
    beat = MicroBeat(
        start_sec=0.0,
        end_sec=10.0,
        is_active_gameplay=True,
        summary="Player lands a double headshot.",
        event_tags=["multi_kill"],
        action_intensity=8,
        audio_reaction_intensity=7,
        speech_or_sfx_note="Let's go!",
        proof_anchor=VisualProofAnchor(
            offset_sec=5.0,
            hud_or_onscreen_text="HP 100 | 24/30",
            visible_entities_and_gear="Vandal rifle and two opponents",
            environment_and_lighting="Bright courtyard stone walls",
        ),
    )
    cert = WatchIntegrityCertificate(
        file_id=asset.file_id,
        relative_display_path=asset.relative_display_path,
        duration_sec=10.0,
        covered_ratio=1.0,
        max_internal_gap_sec=0.0,
        total_windows_audited=1,
        escalated_windows_count=0,
        total_canaries_checked=3,
        canaries_passed=3,
        mean_canary_match_prob=0.95,
        verified_complete=True,
    )
    return BaseVideoIndex(
        deep_scan_scenario_hash=scenario_hash,
        asset=asset,
        probe=VideoProbeMeta(
            duration_sec=10.0,
            width=1920,
            height=1080,
            fps=60.0,
            video_codec="h264",
            size_bytes=4096,
        ),
        detected_game_title="Valorant",
        overall_summary="Quick clutch round.",
        beats=[beat],
        certificate=cert,
    )


class TestParseDriveId:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (
                "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz",
                "1AbCdEfGhIjKlMnOpQrStUvWxYz",
            ),
            (
                "https://drive.google.com/drive/u/1/folders/1AbC_dEf-123456?usp=sharing",
                "1AbC_dEf-123456",
            ),
            (
                "https://drive.google.com/file/d/9XyZ-123_abc/view?usp=drive_link",
                "9XyZ-123_abc",
            ),
            (
                "https://drive.google.com/open?id=0B1234567890abcdef",
                "0B1234567890abcdef",
            ),
            (
                "https://drive.google.com/uc?export=download&id=FileID_99-aa",
                "FileID_99-aa",
            ),
            (
                "  1BareDriveId_with-Dash  ",
                "1BareDriveId_with-Dash",
            ),
        ],
    )
    def test_valid_inputs(self, raw: str, expected: str) -> None:
        assert parse_drive_id(raw) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "   ",
            "https://drive.google.com/drive/my-drive",
            "https://drive.google.com/open?foo=bar",
            "https://drive.google.com/drive/folders/-badflag",
            "https://drive.google.com/open?id=--help",
            "-flag",
            "--help",
            "-o",
            "not a valid id!",
        ],
    )
    def test_invalid_inputs_raise(self, bad: str) -> None:
        with pytest.raises(ValueError):
            parse_drive_id(bad)


class TestGDriveClient:
    def test_agy_account_passed_in_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            captured["cmd"] = cmd
            captured["env"] = kwargs["env"]
            captured["shell"] = kwargs.get("shell", False)
            return _make_proc(cmd, returncode=0, stdout="gdrive v1.2.3\n")

        monkeypatch.setattr(subprocess, "run", fake_run)
        client = GDriveClient(agy_account="work@example.com")
        ok, msg = client.check_cli()

        assert ok is True
        assert "v1.2.3" in msg
        assert captured["cmd"] == ["gdrive", "--version"]
        assert captured["env"]["AGY_ACCOUNT"] == "work@example.com"
        assert captured["shell"] is False

    def test_check_cli_missing_binary(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError("not found")

        monkeypatch.setattr(subprocess, "run", fake_run)
        client = GDriveClient(gdrive_bin="missing-gdrive")
        ok, msg = client.check_cli()

        assert ok is False
        assert "missing-gdrive" in msg

    def test_check_auth_success_and_needs_auth(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            assert cmd == ["gdrive", "readonly", "ls", "--max", "1", "--json"]
            return _make_proc(cmd, returncode=0, stdout="[]")

        monkeypatch.setattr(subprocess, "run", fake_ok)
        ok, summary = GDriveClient().check_auth()
        assert ok is True
        assert "authenticated" in summary.lower()

        auth_msg = "gdrive plugin needs authentication: please sign in via the card"

        def fake_unauth(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return _make_proc(cmd, returncode=1, stderr=auth_msg)

        monkeypatch.setattr(subprocess, "run", fake_unauth)
        ok2, err_msg = GDriveClient().check_auth()
        assert ok2 is False
        assert err_msg == auth_msg

    def test_transient_rate_limit_retries_and_check_auth_distinguishes_quota(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        attempts = {"count": 0}

        def fake_flaky(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            attempts["count"] += 1
            if attempts["count"] < 2:
                return _make_proc(
                    cmd,
                    returncode=1,
                    stderr="googleapi: Error 403: Quota exceeded, rateLimitExceeded",
                )
            return _make_proc(cmd, returncode=0, stdout=json.dumps({"id": "ok_1", "name": "ok"}))

        monkeypatch.setattr(subprocess, "run", fake_flaky)
        client = GDriveClient(max_retries=2, retry_backoff_sec=0.0)
        info = client.get_info("ok_1")
        assert info["id"] == "ok_1"
        assert attempts["count"] == 2

        def fake_always_limited(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return _make_proc(
                cmd,
                returncode=1,
                stderr="googleapi: Error 403: Quota exceeded, RATE_LIMIT_EXCEEDED",
            )

        monkeypatch.setattr(subprocess, "run", fake_always_limited)
        ok, msg = GDriveClient(max_retries=1, retry_backoff_sec=0.0).check_auth()
        assert ok is True
        assert "rate limit" in msg.lower()

    def test_get_info_404_raises_actionable_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return _make_proc(
                cmd,
                returncode=1,
                stderr="googleapi: Error 404: File not found: folder_missing, notFound",
            )

        monkeypatch.setattr(subprocess, "run", fake_run)
        client = GDriveClient(agy_account="personal@example.com")
        with pytest.raises(DriveAccessError) as exc_info:
            client.get_info("folder_missing")

        message = str(exc_info.value)
        assert "folder_missing" in message
        assert "AGY_ACCOUNT" in message
        assert "share" in message.lower()

    def test_get_info_needs_authentication_preserves_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exact_auth_msg = "Tool needs authentication: click Sign in on Google Drive plugin card."

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return _make_proc(cmd, returncode=1, stderr=exact_auth_msg)

        monkeypatch.setattr(subprocess, "run", fake_run)
        with pytest.raises(DriveAccessError) as exc_info:
            GDriveClient().get_info("any_id")
        assert str(exc_info.value) == exact_auth_msg

    def test_discover_videos_recursive_enrichment_and_shortcuts_no_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        info_calls: list[str] = []

        info_db: dict[str, dict[str, Any]] = {
            "root_1": {
                "id": "root_1",
                "name": "GamingRoot",
                "mimeType": "application/vnd.google-apps.folder",
            },
            "vid_needs_enrich": {
                "id": "vid_needs_enrich",
                "name": "z_clip.mkv",
                "mimeType": "video/x-matroska",
                "size": "987654",
                "md5Checksum": "md5_enriched",
                "modifiedTime": "2026-12-02T00:00:00Z",
            },
            "vid_shortcut_target": {
                "id": "vid_shortcut_target",
                "name": "target_ace.mov",
                "mimeType": "video/quicktime",
                "size": "55555",
                "md5Checksum": "md5_shortcut",
                "modifiedTime": "2026-12-03T00:00:00Z",
            },
        }

        # Mix list [...] and wrapped {"files": [...]} JSON shapes defensively.
        ls_db: dict[str, Any] = {
            "root_1": {
                "files": [
                    {
                        "id": "sub_1",
                        "name": "Session1",
                        "mimeType": "application/vnd.google-apps.folder",
                    },
                    {
                        "id": "vid_needs_enrich",
                        "name": "z_clip.mkv",
                        "mimeType": "video/x-matroska",
                    },
                    {
                        "id": "doc_1",
                        "name": "notes.txt",
                        "mimeType": "text/plain",
                    },
                    {
                        "id": "sc_loop",
                        "name": "LoopBackToRoot",
                        "mimeType": "application/vnd.google-apps.shortcut",
                        "shortcutDetails": {
                            "targetId": "root_1",
                            "targetMimeType": "application/vnd.google-apps.folder",
                        },
                    },
                ]
            },
            "sub_1": [
                {
                    "id": "sub_2",
                    "name": "Clutches",
                    "mimeType": "application/vnd.google-apps.folder",
                },
                {
                    "id": "vid_full",
                    "name": "a_full.mp4",
                    "mimeType": "video/mp4",
                    "size": 12345,
                    "md5Checksum": "md5_full",
                    "modifiedTime": "2026-12-01T12:00:00Z",
                },
            ],
            "sub_2": [
                {
                    "id": "sc_vid",
                    "name": "shortcut_ace.mov",
                    "mimeType": "application/vnd.google-apps.shortcut",
                    "shortcutDetails": {
                        "targetId": "vid_shortcut_target",
                        "targetMimeType": "video/quicktime",
                    },
                },
                {
                    "id": "sc_sub_loop",
                    "name": "BackToSession1",
                    "mimeType": "application/vnd.google-apps.shortcut",
                    "shortcutDetails": {
                        "targetId": "sub_1",
                        "targetMimeType": "application/vnd.google-apps.folder",
                    },
                },
            ],
        }

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            assert cmd[0] == "gdrive"
            assert cmd[1] == "readonly"
            if cmd[2] == "info":
                fid = cmd[3]
                info_calls.append(fid)
                return _make_proc(cmd, returncode=0, stdout=json.dumps(info_db[fid]))
            if cmd[2] == "ls":
                fid = cmd[3]
                return _make_proc(cmd, returncode=0, stdout=json.dumps(ls_db[fid]))
            raise AssertionError(f"Unexpected command: {cmd}")

        monkeypatch.setattr(subprocess, "run", fake_run)
        root_id, assets = GDriveClient().discover_videos(
            "https://drive.google.com/drive/folders/root_1?usp=sharing",
            recursive=True,
        )

        assert root_id == "root_1"
        assert [a.relative_display_path for a in assets] == [
            "Session1/Clutches/shortcut_ace.mov",
            "Session1/a_full.mp4",
            "z_clip.mkv",
        ]

        # Enriched asset should have pulled size + md5 from info; already-complete asset shouldn't.
        assert "vid_needs_enrich" in info_calls
        assert "vid_full" not in info_calls
        assert "root_1" in info_calls

        by_name = {a.name: a for a in assets}
        assert by_name["z_clip.mkv"].size_bytes == 987654
        assert by_name["z_clip.mkv"].md5_checksum == "md5_enriched"
        assert by_name["shortcut_ace.mov"].file_id == "vid_shortcut_target"
        assert by_name["shortcut_ace.mov"].relative_folder_path == "Session1/Clutches"
        assert by_name["a_full.mp4"].relative_folder_path == "Session1"

    def test_discover_videos_non_recursive(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if cmd[2] == "info":
                return _make_proc(
                    cmd,
                    stdout=json.dumps(
                        {"id": "root_1", "mimeType": "application/vnd.google-apps.folder"}
                    ),
                )
            if cmd[2] == "ls":
                assert cmd[3] == "root_1"
                return _make_proc(
                    cmd,
                    stdout=json.dumps(
                        [
                            {
                                "id": "sub_1",
                                "name": "Nested",
                                "mimeType": "application/vnd.google-apps.folder",
                            },
                            {
                                "id": "vid_top",
                                "name": "top.mp4",
                                "mimeType": "video/mp4",
                                "size": "100",
                                "md5Checksum": "abc",
                            },
                        ]
                    ),
                )
            raise AssertionError(cmd)

        monkeypatch.setattr(subprocess, "run", fake_run)
        root_id, assets = GDriveClient().discover_videos("root_1", recursive=False)
        assert root_id == "root_1"
        assert [a.name for a in assets] == ["top.mp4"]

    def test_discover_videos_surfaces_root_404(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            assert cmd == ["gdrive", "readonly", "info", "missing_root", "--json"]
            return _make_proc(cmd, returncode=1, stderr="Error 404: notFound")

        monkeypatch.setattr(subprocess, "run", fake_run)
        with pytest.raises(DriveAccessError, match="missing_root"):
            GDriveClient().discover_videos("missing_root")

    def test_download_file_atomic_replace_and_cleanup(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        dest = tmp_path / "raw" / "clip.mp4"

        def fake_download_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            assert cmd[:4] == ["gdrive", "readonly", "download", "vid_1"]
            assert cmd[4] == "--out"
            out_path = Path(cmd[5])
            assert out_path != dest
            assert out_path.parent == dest.parent
            out_path.write_bytes(b"fake-mp4-data")
            return _make_proc(cmd, returncode=0)

        monkeypatch.setattr(subprocess, "run", fake_download_ok)
        result = GDriveClient().download_file("vid_1", dest)
        assert result == dest
        assert dest.read_bytes() == b"fake-mp4-data"
        # No leftover .part files
        assert list(dest.parent.glob("*.part")) == []

        # Failure cleans up partial file
        dest_fail = tmp_path / "raw" / "bad.mp4"

        def fake_download_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            out_path = Path(cmd[5])
            out_path.write_bytes(b"partial")
            return _make_proc(cmd, returncode=1, stderr="network error")

        monkeypatch.setattr(subprocess, "run", fake_download_fail)
        with pytest.raises(DriveAccessError):
            GDriveClient().download_file("vid_2", dest_fail)
        assert not dest_fail.exists()
        assert list(dest_fail.parent.glob("*.part")) == []

    def test_upload_run_bundle(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        run_dir = tmp_path / "run_20261215"
        (run_dir / "clips").mkdir(parents=True)
        (run_dir / "stems").mkdir(parents=True)
        (run_dir / "manifest.json").write_text('{"ok": true}', encoding="utf-8")
        (run_dir / "clips" / "clip_001.mp4").write_bytes(b"clipdata")
        (run_dir / "stems" / "clip_001_mic.wav").write_bytes(b"wavdata")

        calls: list[list[str]] = []
        counter = {"id": 0}

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            counter["id"] += 1
            if cmd[1:3] == ["mutate", "mkdir"]:
                name = cmd[3]
                return _make_proc(cmd, stdout=json.dumps({"id": f"dir_{name}_{counter['id']}"}))
            if cmd[1:3] == ["mutate", "upload"]:
                fname = Path(cmd[3]).name
                return _make_proc(cmd, stdout=json.dumps({"id": f"up_{fname}_{counter['id']}"}))
            raise AssertionError(cmd)

        monkeypatch.setattr(subprocess, "run", fake_run)
        uploaded = GDriveClient().upload_run_bundle(run_dir, "parent_xyz")

        assert set(uploaded.keys()) == {
            "manifest.json",
            "clips/clip_001.mp4",
            "stems/clip_001_mic.wav",
        }

        mkdir_calls = [c for c in calls if c[1:3] == ["mutate", "mkdir"]]
        assert mkdir_calls[0] == [
            "gdrive",
            "mutate",
            "mkdir",
            "run_20261215",
            "--parent",
            "parent_xyz",
            "--json",
        ]
        created_subfolders = {c[3] for c in mkdir_calls[1:]}
        assert created_subfolders == {"clips", "stems"}

    @pytest.mark.parametrize("bad_id", ["-flag", "--help", "-o", "bad id!"])
    def test_rejects_flag_like_drive_ids_before_subprocess(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_id: str
    ) -> None:
        def should_not_run(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("subprocess.run must not be called for invalid Drive IDs")

        monkeypatch.setattr(subprocess, "run", should_not_run)
        client = GDriveClient()

        with pytest.raises(ValueError):
            client.get_info(bad_id)
        with pytest.raises(ValueError):
            client._list_folder(bad_id)
        with pytest.raises(ValueError):
            client.download_file(bad_id, tmp_path / "out.mp4")
        with pytest.raises(ValueError):
            client._mkdir("safe_dir", bad_id)
        with pytest.raises(ValueError):
            client._upload_file(tmp_path / "file.txt", bad_id)

    def test_subprocess_timeout_raises_drive_access_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        seen_timeouts: list[float | None] = []

        def fake_timeout(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen_timeouts.append(kwargs.get("timeout"))
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1.0))

        monkeypatch.setattr(subprocess, "run", fake_timeout)
        client = GDriveClient(metadata_timeout_sec=12.5, transfer_timeout_sec=99.0)

        with pytest.raises(DriveAccessError, match="timed out"):
            client.get_info("valid_id_1")
        with pytest.raises(DriveAccessError, match="timed out"):
            client.download_file("valid_id_1", tmp_path / "clip.mp4")

        assert seen_timeouts == [12.5, 99.0]

    def test_discover_videos_sanitizes_malicious_folder_names_and_caps_depth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Build a chain deeper than MAX_FOLDER_DEPTH (16) plus traversal/flag folder names.
        ls_db: dict[str, list[dict[str, Any]]] = {
            "root_1": [
                {
                    "id": "evil_dotdot",
                    "name": "..",
                    "mimeType": "application/vnd.google-apps.folder",
                },
                {
                    "id": "evil_flag",
                    "name": "--injected/sub\\dir\x00name",
                    "mimeType": "application/vnd.google-apps.folder",
                },
                {
                    "id": "depth_01",
                    "name": "d1",
                    "mimeType": "application/vnd.google-apps.folder",
                },
            ],
            "evil_dotdot": [
                {
                    "id": "vid_dotdot",
                    "name": "safe1.mp4",
                    "mimeType": "video/mp4",
                    "size": 100,
                    "md5Checksum": "m1",
                }
            ],
            "evil_flag": [
                {
                    "id": "vid_flag",
                    "name": "safe2.mp4",
                    "mimeType": "video/mp4",
                    "size": 100,
                    "md5Checksum": "m2",
                }
            ],
        }
        for i in range(1, 22):
            cur = f"depth_{i:02d}"
            nxt = f"depth_{i + 1:02d}"
            ls_db[cur] = [
                {
                    "id": nxt,
                    "name": f"d{i + 1}",
                    "mimeType": "application/vnd.google-apps.folder",
                },
                {
                    "id": f"vid_d{i:02d}",
                    "name": f"v{i:02d}.mp4",
                    "mimeType": "video/mp4",
                    "size": 100,
                    "md5Checksum": f"md{i:02d}",
                },
            ]
        ls_db["depth_22"] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if cmd[2] == "info":
                return _make_proc(
                    cmd,
                    stdout=json.dumps(
                        {"id": "root_1", "mimeType": "application/vnd.google-apps.folder"}
                    ),
                )
            if cmd[2] == "ls":
                return _make_proc(cmd, stdout=json.dumps(ls_db[cmd[3]]))
            raise AssertionError(cmd)

        monkeypatch.setattr(subprocess, "run", fake_run)
        _, assets = GDriveClient().discover_videos("root_1", recursive=True)

        by_id = {a.file_id: a for a in assets}
        assert by_id["vid_dotdot"].relative_folder_path == "folder"
        assert by_id["vid_flag"].relative_folder_path == "injected_sub_dirname"
        assert ".." not in by_id["vid_dotdot"].relative_folder_path
        assert not by_id["vid_flag"].relative_folder_path.startswith("-")
        assert "vid_d16" in by_id
        assert "vid_d17" not in by_id

    def test_upload_run_bundle_skips_symlinks_and_sanitizes_mkdir_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run_dir = tmp_path / "--evil_run"
        run_dir.mkdir(parents=True)
        real_file = run_dir / "manifest.json"
        real_file.write_text('{"ok": true}', encoding="utf-8")
        fake_symlink = run_dir / "secret_link.txt"
        fake_symlink.write_text("exfil", encoding="utf-8")

        orig_is_symlink = Path.is_symlink

        def fake_is_symlink(self: Path) -> bool:
            if self.name == "secret_link.txt":
                return True
            return orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            if cmd[1:3] == ["mutate", "mkdir"]:
                return _make_proc(cmd, stdout=json.dumps({"id": "dir_1"}))
            if cmd[1:3] == ["mutate", "upload"]:
                assert Path(cmd[3]).is_absolute()
                return _make_proc(cmd, stdout=json.dumps({"id": "file_1"}))
            raise AssertionError(cmd)

        monkeypatch.setattr(subprocess, "run", fake_run)
        uploaded = GDriveClient().upload_run_bundle(run_dir, "parent_123")

        assert list(uploaded.keys()) == ["manifest.json"]
        assert "secret_link.txt" not in uploaded
        mkdir_cmd = next(c for c in calls if c[1:3] == ["mutate", "mkdir"])
        assert mkdir_cmd[3] == "evil_run"


class TestDiscoverLocalVideos:
    def test_recursive_and_non_recursive_local_scan(self, tmp_path: Path) -> None:
        (tmp_path / "SessionA" / "Highlights").mkdir(parents=True)
        vid1 = tmp_path / "root_game.MP4"
        vid2 = tmp_path / "SessionA" / "Highlights" / "clutch.mkv"
        ignored = tmp_path / "SessionA" / "readme.md"

        vid1.write_bytes(b"12345")
        vid2.write_bytes(b"1234567890")
        ignored.write_text("not a video", encoding="utf-8")

        assets = discover_local_videos(tmp_path, recursive=True)
        assert [a.relative_display_path for a in assets] == [
            "SessionA/Highlights/clutch.mkv",
            "root_game.MP4",
        ]
        assert assets[0].file_id.startswith("local_")
        assert assets[0].local_source_path == str(vid2.resolve())
        assert assets[0].relative_folder_path == "SessionA/Highlights"
        assert assets[0].size_bytes == 10
        assert assets[0].modified_time is not None

        top_only = discover_local_videos(tmp_path, recursive=False)
        assert [a.name for a in top_only] == ["root_game.MP4"]

    def test_video_extensions_constant(self) -> None:
        expected = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".ts", ".m4v"}
        assert expected == VIDEO_EXTENSIONS

    def test_discover_local_videos_skips_symlinks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        legit = tmp_path / "legit.mp4"
        legit.write_bytes(b"real-video")
        sym_candidate = tmp_path / "exfil_symlink.mp4"
        sym_candidate.write_bytes(b"linked-secret")

        orig_is_symlink = Path.is_symlink

        def fake_is_symlink(self: Path) -> bool:
            if self.name == "exfil_symlink.mp4":
                return True
            return orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

        assets = discover_local_videos(tmp_path, recursive=True)
        assert [a.name for a in assets] == ["legit.mp4"]


class TestCacheManager:
    def test_directories_and_paths(self, tmp_path: Path) -> None:
        cache = CacheManager(tmp_path / ".aivis_cache")
        for sub in ("raw", "proxies", "leases", "indexes"):
            assert (tmp_path / ".aivis_cache" / sub).is_dir()

        asset = _sample_asset(name='bad:name*with?chars/clip.mp4')
        raw_path = cache.raw_path_for(asset)
        proxy_path = cache.proxy_path_for(asset)

        assert raw_path.parent == tmp_path / ".aivis_cache" / "raw" / asset.fingerprint
        assert raw_path.name == "clip.mp4"
        assert proxy_path == tmp_path / ".aivis_cache" / "proxies" / f"{asset.fingerprint}_720p30.mp4"

        unsafe_leaf = _sample_asset(name='win:illegal<file>name?.mp4')
        safe_raw = cache.raw_path_for(unsafe_leaf)
        assert ":" not in safe_raw.name
        assert "<" not in safe_raw.name
        assert "?" not in safe_raw.name
        assert safe_raw.name.endswith(".mp4")

    def test_scenario_hash(self) -> None:
        assert CacheManager.scenario_hash(None) is None
        assert CacheManager.scenario_hash("") is None
        assert CacheManager.scenario_hash("   \t\n  ") is None

        h1 = CacheManager.scenario_hash("insane clutches")
        h2 = CacheManager.scenario_hash("  insane clutches  ")
        h3 = CacheManager.scenario_hash("funny fails")

        assert h1 is not None
        assert len(h1) == 12
        assert h1 == h2
        assert h1 != h3

    def test_ensure_raw_downloaded_local_cache_hit_and_download(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache = CacheManager(tmp_path / "cache")

        # 1) Local source path short-circuits download
        local_vid = tmp_path / "local.mp4"
        local_vid.write_bytes(b"local-bytes")
        local_asset = _sample_asset(local_source_path=str(local_vid))
        assert cache.ensure_raw_downloaded(local_asset, drive=None) == local_vid

        # 2) Cache miss triggers Drive download
        remote_asset = _sample_asset(file_id="remote_vid_1", name="match.mp4")
        download_calls: list[tuple[str, Path]] = []

        client = GDriveClient()

        def fake_download(file_id: str, dest_path: Path) -> Path:
            download_calls.append((file_id, dest_path))
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"downloaded-video-bytes")
            return dest_path

        monkeypatch.setattr(client, "download_file", fake_download)
        downloaded = cache.ensure_raw_downloaded(remote_asset, drive=client)
        assert downloaded == cache.raw_path_for(remote_asset)
        assert downloaded.read_bytes() == b"downloaded-video-bytes"
        assert len(download_calls) == 1

        # 3) Subsequent call hits cache without calling download_file again
        cached = cache.ensure_raw_downloaded(remote_asset, drive=client)
        assert cached == downloaded
        assert len(download_calls) == 1

        # 4) Cache miss with drive=None raises DriveAccessError
        missing_asset = _sample_asset(file_id="uncached_vid", name="uncached.mp4")
        with pytest.raises(DriveAccessError):
            cache.ensure_raw_downloaded(missing_asset, drive=None)

    def test_file_lease_valid_and_expired(self, tmp_path: Path) -> None:
        cache = CacheManager(tmp_path / "cache")
        valid_lease = GeminiFileLease(
            fingerprint="fp_valid",
            file_name="files/abc123",
            file_uri="https://generativelanguage.googleapis.com/v1beta/files/abc123",
            expires_at_utc=datetime.now(UTC) + timedelta(hours=12),
        )
        saved_path = cache.save_file_lease(valid_lease)
        assert saved_path.exists()

        loaded = cache.load_file_lease("fp_valid")
        assert loaded is not None
        assert loaded.file_name == "files/abc123"

        expired_lease = GeminiFileLease(
            fingerprint="fp_expired",
            file_name="files/old999",
            file_uri="https://generativelanguage.googleapis.com/v1beta/files/old999",
            expires_at_utc=datetime.now(UTC) - timedelta(minutes=5),
        )
        cache.save_file_lease(expired_lease)
        assert cache.load_file_lease("fp_expired") is None
        assert cache.load_file_lease("fp_does_not_exist") is None

    def test_video_index_base_and_scenario_keys(self, tmp_path: Path) -> None:
        cache = CacheManager(tmp_path / "cache")
        asset = _sample_asset()

        base_idx = _sample_index(asset, scenario_hash=None)
        scenario_h = cache.scenario_hash("epic sniper montage")
        deep_idx = _sample_index(asset, scenario_hash=scenario_h)
        deep_idx.overall_summary = "Deep-scanned sniper montage summary."

        base_path = cache.save_video_index(base_idx)
        deep_path = cache.save_video_index(deep_idx)

        assert base_path != deep_path
        assert "base" in base_path.name
        assert scenario_h is not None and scenario_h in deep_path.name

        loaded_base = cache.load_video_index(asset.fingerprint)
        loaded_deep = cache.load_video_index(asset.fingerprint, scenario_hash=scenario_h)

        assert loaded_base is not None
        assert loaded_base.deep_scan_scenario_hash is None
        assert loaded_base.overall_summary == "Quick clutch round."

        assert loaded_deep is not None
        assert loaded_deep.deep_scan_scenario_hash == scenario_h
        assert loaded_deep.overall_summary == "Deep-scanned sniper montage summary."
        assert cache.load_video_index(asset.fingerprint, scenario_hash="other1234567") is None

    def test_reserved_windows_filenames_and_long_names_are_neutralized(
        self, tmp_path: Path
    ) -> None:
        cache = CacheManager(tmp_path / "cache")

        for raw_name, expected_name in [
            ("CON.mp4", "_CON.mp4"),
            ("NUL", "_NUL"),
            ("aux.mkv", "_aux.mkv"),
            ("Com1.mov", "_Com1.mov"),
            ("lpt9.avi", "_lpt9.avi"),
        ]:
            path = cache.raw_path_for(_sample_asset(name=raw_name))
            assert path.name == expected_name
            assert path.resolve().is_relative_to(cache.cache_dir.resolve())

        long_name = ("a" * 250) + ".mp4"
        long_path = cache.raw_path_for(_sample_asset(name=long_name))
        assert len(long_path.name) <= 180
        assert long_path.name.endswith(".mp4")
        assert long_path.resolve().is_relative_to(cache.cache_dir.resolve())

    def test_assert_within_cache_rejects_escape(self, tmp_path: Path) -> None:
        cache = CacheManager(tmp_path / "cache")
        outside = tmp_path / "outside.json"
        with pytest.raises(ValueError, match="escapes cache directory"):
            cache._assert_within_cache(outside)


def test_synced_drive_mapping_requires_matching_item_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "Folder with spaces"
    (root / "nested").mkdir(parents=True)
    (root / "nested" / "take.mp4").write_bytes(b"recording")
    client = GDriveClient(synced_folder=root)

    def xattr(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        assert cmd == ["/usr/bin/xattr", "-p", "com.google.drivefs.item-id#S", str(root.resolve())]
        return subprocess.CompletedProcess(cmd, 0, stdout=b"linked_folder_123\n")

    def remote(file_id: str) -> None:
        raise DriveAccessError(f"Remote lookup of {file_id}")

    monkeypatch.setattr(subprocess, "run", xattr)
    monkeypatch.setattr(client, "get_info", remote)
    url = "https://drive.google.com/drive/folders/linked_folder_123"
    root_id, assets = client.discover_videos(url)
    assert root_id == "linked_folder_123"
    assert assets == discover_local_videos(root)
    assert len(assets) == 1
    assert client.discover_videos(url, recursive=False)[1] == []
    with pytest.raises(DriveAccessError, match="Remote lookup of different_folder"):
        client.discover_videos("different_folder")
