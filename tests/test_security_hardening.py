"""Security hardening tests for secret redaction, input validation, and safe paths."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from aivis.cli import _render_error_panel, app
from aivis.config import AivisSettings
from aivis.gemini.client import GeminiGateway
from aivis.models.media import GeminiFileLease
from aivis.security import (
    ensure_within_directory,
    redact_secrets,
    sanitize_filename_safe,
    sanitize_rel_path_segment,
    validate_drive_id_token,
)


def test_settings_never_leak_api_key_in_repr_str_or_safe_dump() -> None:
    raw_key = "AIzaSySuperSecretKeyValue1234567890"
    settings = AivisSettings(gemini_api_key=raw_key)

    assert raw_key not in repr(settings)
    assert raw_key not in str(settings)
    assert "gemini_api_key" not in repr(settings)

    dumped = settings.safe_dump()
    assert dumped["gemini_api_key"] == "***7890"
    assert raw_key not in str(dumped)


def test_settings_masked_api_key_variants() -> None:
    assert AivisSettings(gemini_api_key=None).masked_api_key() == "[UNSET]"
    assert AivisSettings(gemini_api_key="   ").masked_api_key() == "[UNSET]"
    assert AivisSettings(gemini_api_key="short1234").masked_api_key() == "[SET]"
    assert AivisSettings(gemini_api_key="1234567890ab").masked_api_key() == "***90ab"


def test_cli_app_disables_pretty_exception_locals() -> None:
    assert app.pretty_exceptions_show_locals is False


def test_cli_render_error_panel_redacts_secrets() -> None:
    console = Console(record=True, width=200)
    custom_secret = "custom-tenant-secret-token-999"
    _render_error_panel(
        console,
        "Error",
        f"Failed calling https://api.example.test?key=AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz "
        f"with {custom_secret}",
        extra_secrets=(custom_secret,),
    )
    rendered = console.export_text()
    assert "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz" not in rendered
    assert custom_secret not in rendered
    assert "[REDACTED]" in rendered


def test_redact_secrets_scrubs_all_supported_patterns() -> None:
    google_key = "AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4"
    custom_key = "my-custom-api-secret-xyz"
    short_secret = "abc1234"  # length 7 (< 8) should not be scrubbed

    raw = (
        f"key={google_key} "
        f"url=https://generativelanguage.googleapis.com/v1/models?key=secretQuery123&api_key=abc999&access_token=tok_777 "
        f"header X-Goog-Api-Key: hdrSecretVal "
        f"auth=Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig "
        f"custom={custom_key} short={short_secret}"
    )

    scrubbed = redact_secrets(raw, extra_secrets=(custom_key, short_secret, None, "        "))

    assert google_key not in scrubbed
    assert "secretQuery123" not in scrubbed
    assert "abc999" not in scrubbed
    assert "tok_777" not in scrubbed
    assert "hdrSecretVal" not in scrubbed
    assert "eyJhbGciOiJIUzI1NiJ9.payload.sig" not in scrubbed
    assert custom_key not in scrubbed

    assert "?key=[REDACTED]" in scrubbed
    assert "&api_key=[REDACTED]" in scrubbed
    assert "&access_token=[REDACTED]" in scrubbed
    assert "X-Goog-Api-Key: [REDACTED]" in scrubbed
    assert "Bearer [REDACTED]" in scrubbed
    assert f"short={short_secret}" in scrubbed


@pytest.mark.parametrize(
    "valid_id",
    [
        "1AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "0B_test-folder_99",
        "a",
        "A" + "z" * 255,
    ],
)
def test_validate_drive_id_token_accepts_valid_ids(valid_id: str) -> None:
    assert validate_drive_id_token(valid_id) == valid_id


@pytest.mark.parametrize(
    "invalid_id",
    [
        "",
        "-flag",
        "--help",
        "folder with space",
        "folder/sub",
        "folder\\sub",
        "../secret",
        "valid_id\n",
        "A" * 257,
    ],
)
def test_validate_drive_id_token_rejects_invalid_ids(invalid_id: str) -> None:
    with pytest.raises(ValueError):
        validate_drive_id_token(invalid_id)


def test_sanitize_filename_safe_neutralizes_reserved_traversal_and_long_names() -> None:
    assert sanitize_filename_safe("CON.mp4") == "_CON.mp4"
    assert sanitize_filename_safe("con.MP4") == "_con.MP4"
    assert sanitize_filename_safe("nul") == "_nul"
    assert sanitize_filename_safe("LPT9.mkv") == "_LPT9.mkv"

    passwd_safe = sanitize_filename_safe("../../etc/passwd")
    assert passwd_safe == "passwd"
    assert "/" not in passwd_safe
    assert ".." not in passwd_safe

    win_traversal = sanitize_filename_safe(r"..\..\Windows\System32\clip.mp4")
    assert win_traversal == "clip.mp4"

    assert sanitize_filename_safe(".") == "video.mp4"
    assert sanitize_filename_safe("..") == "video.mp4"
    assert sanitize_filename_safe("   ...  ") == "video.mp4"
    assert sanitize_filename_safe("bad:name<1>|?.mp4") == "bad_name_1_.mp4"

    long_name = ("a" * 300) + ".mp4"
    truncated = sanitize_filename_safe(long_name, max_len=180)
    assert len(truncated) <= 180
    assert truncated.endswith(".mp4")


def test_sanitize_rel_path_segment_neutralizes_dangerous_segments() -> None:
    assert sanitize_rel_path_segment("..") == "folder"
    assert sanitize_rel_path_segment(".") == "folder"
    assert sanitize_rel_path_segment("--evil") == "evil"
    assert sanitize_rel_path_segment("--..") == "folder"
    assert sanitize_rel_path_segment("---") == "folder"
    assert sanitize_rel_path_segment("clip\x00name\r\n") == "clipname"
    assert sanitize_rel_path_segment("a/b\\c") == "abc"
    assert sanitize_rel_path_segment("Season 01") == "Season 01"


def test_ensure_within_directory_allows_children_and_blocks_escape(tmp_path: Path) -> None:
    parent = tmp_path / "workspace"
    parent.mkdir()
    child = parent / "nested" / "clip.mp4"

    resolved = ensure_within_directory(child, parent)
    assert resolved == child.resolve()
    assert ensure_within_directory(parent, parent) == parent.resolve()

    escaped = parent / ".." / "outside.mp4"
    with pytest.raises(ValueError):
        ensure_within_directory(escaped, parent)


def test_gemini_gateway_ping_redacts_api_key_in_error() -> None:
    api_key = "AIzaSyPingLeakSecretKey0123456789"
    custom_key = "custom_gateway_secret_key_987654"

    class _FailingInteractions:
        def create(self, **_: object) -> object:
            raise RuntimeError(
                f"403 Forbidden at https://api.test/v1?key={api_key} (token {custom_key})"
            )

    fake_client = SimpleNamespace(interactions=_FailingInteractions())

    for key in (api_key, custom_key):
        settings = AivisSettings(gemini_api_key=key)
        gateway = GeminiGateway(settings=settings, v1_client=fake_client, retry_attempts=1)
        ok, msg = gateway.ping()
        assert ok is False
        assert api_key not in msg
        assert key not in msg
        assert "[REDACTED]" in msg


def test_gemini_gateway_poll_and_upload_redact_secrets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_key = "custom-upload-secret-key-4242"
    settings = AivisSettings(gemini_api_key=secret_key)

    class _FakeFiles:
        def get(self, name: str) -> object:
            raise RuntimeError(f"Lookup failed with x-goog-api-key: {secret_key} for {name}")

        def upload(self, file: str) -> object:
            return SimpleNamespace(
                name="files/123",
                uri="https://files.example/123",
                state="FAILED",
                error=f"Upload rejected for key={secret_key} and AIzaSyAbCdEfGhIjKlMnOpQrStUvWx",
            )

    fake_client = SimpleNamespace(files=_FakeFiles())
    gateway = GeminiGateway(
        settings=settings,
        v1_client=fake_client,
        retry_attempts=1,
        poll_interval_sec=0.0,
        file_poll_interval_sec=0.0,
    )

    # 1. _poll_interaction redacts interaction.error
    failed_interaction = SimpleNamespace(
        id="int-1",
        status="failed",
        error=f"Invalid credential {secret_key} / Bearer secretBearerToken123",
    )
    with pytest.raises(RuntimeError) as poll_exc:
        gateway._poll_interaction(fake_client, failed_interaction)
    assert secret_key not in str(poll_exc.value)
    assert "secretBearerToken123" not in str(poll_exc.value)
    assert "[REDACTED]" in str(poll_exc.value)

    # 2. ensure_file_uploaded redacts warning log and raised RuntimeError
    now = datetime.now(UTC)
    lease = GeminiFileLease(
        fingerprint="fp-1",
        file_name="files/old",
        file_uri="https://files.example/old",
        mime_type="video/mp4",
        uploaded_at_utc=now,
        expires_at_utc=now + timedelta(hours=10),
    )
    cache = {"fp-1": lease}
    media_file = tmp_path / "clip.mp4"
    media_file.write_bytes(b"fake")

    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError) as upload_exc:
        gateway.ensure_file_uploaded(media_file, "fp-1", cache)

    assert secret_key not in caplog.text
    assert "[REDACTED]" in caplog.text
    assert secret_key not in str(upload_exc.value)
    assert "AIzaSyAbCdEfGhIjKlMnOpQrStUvWx" not in str(upload_exc.value)
    assert "[REDACTED]" in str(upload_exc.value)
