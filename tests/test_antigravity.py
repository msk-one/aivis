"""Contract tests for CLI-only Gemini, without a network or cached sign-in."""

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import pytest

from aivis.config import AivisSettings
from aivis.gemini import antigravity as agy
from aivis.gemini.antigravity import AntigravityGateway
from aivis.models.index import VisualProofAnchor
from aivis.pipeline.orchestrator import _ensure_gateway


def test_subscription_routing_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "AGY_ADC_AUTH",
        "ANTHROPIC_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "AGY_API_KEY",
        "OPENAI_API_KEY",
    ]:
        monkeypatch.setenv(key, "must-never-leak")
    monkeypatch.setenv("AIVIS_GEMINI_BACKEND", "antigravity")
    cfg = AivisSettings()
    assert cfg.gemini_api_key == "must-never-leak"
    assert isinstance(_ensure_gateway(cfg, None), AntigravityGateway)
    assert "must-never-leak" not in agy._subscription_env().values()
    with pytest.raises(ValueError):
        AivisSettings(gemini_backend="wrong")


def test_acp_model_selection_and_stream() -> None:
    class FakeProcess:
        def __init__(self) -> None:
            self.stdin = self.stdout = self
            self.sent: list[dict] = []
            self.responses = iter(
                [
                    {"id": 1, "result": {}},
                    {
                        "id": 2,
                        "result": {
                            "sessionId": "new-session",
                            "models": {"availableModels": [{"modelId": "gemini-4-neon-high"}]},
                        },
                    },
                    {"id": 3, "result": {}},
                    {"method": "session/request_permission", "id": 9},
                    {
                        "method": "session/update",
                        "params": {
                            "update": {
                                "sessionUpdate": "agent_thought_chunk",
                                "content": {"type": "text", "text": "ignored"},
                            }
                        },
                    },
                    {
                        "method": "session/update",
                        "params": {
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "OK"},
                            }
                        },
                    },
                    {"id": 4, "result": {"stopReason": "end_turn"}},
                ]
            )

        def write(self, data: bytes) -> None:
            self.sent.append(json.loads(data))

        async def drain(self) -> None:
            pass

        async def readline(self) -> bytes:
            return json.dumps(next(self.responses)).encode() + b"\n"

    proc = FakeProcess()
    blocks = [{"type": "text", "text": "test"}]
    assert asyncio.run(agy._exchange(proc, "/work", "gemini-4-neon-high", blocks)) == "OK"
    assert proc.sent[1]["params"]["mcpServers"] == []
    assert proc.sent[2]["params"]["modelId"] == "gemini-4-neon-high"
    assert proc.sent[3]["params"] == {"sessionId": "new-session", "prompt": blocks}
    assert "error" in proc.sent[4]
    with pytest.raises(ValueError, match="does not offer"):
        asyncio.run(agy._exchange(FakeProcess(), "/work", "unavailable", blocks))


def test_subscription_covers_video_frames_text_and_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = AntigravityGateway(AivisSettings(gemini_backend="antigravity"))
    video = tmp_path / "input.mp4"
    video.write_bytes(b"untouched")
    lease = g.ensure_file_uploaded(video, "clip-1", None)
    assert lease.file_uri == "local:clip-1"
    assert list(tmp_path.iterdir()) == [video]
    calls = []

    def segment(p: Path, start: float, end: float, fps: float, resolution: str) -> bytes:
        assert p == video and (start, end) == (15, 18)
        calls.append((fps, resolution))
        return b"MP4"

    monkeypatch.setattr(agy, "_segment", segment)
    answers = iter(
        [
            {"ready": True},
            {"ready": True},
            {"match_probability": 0.95, "confidence": 0.8},
            {
                axis: {"score": 4 if axis == "scenario_relevance" else 2, "confidence": 0.9}
                for axis in agy._CLIP_SCORING_RUBRIC
            },
        ]
    )
    prompts: list[tuple[str, list[dict[str, Any]]]] = []

    async def request(settings, model, blocks):
        prompts.append((model, blocks))
        return json.dumps(next(answers))

    monkeypatch.setattr(agy, "_request", request)
    assert g.ping()[0]
    assert g.analyze_video_window(
        lease.file_uri, "video/mp4", 15, 18, 6, "high", "gemini-4-carbon", "test", agy._Ping
    ).ready
    assert prompts[1][0] == "gemini-4-carbon-high"
    assert base64.b64decode(prompts[1][1][0]["resource"]["blob"]) == b"MP4"
    assert "15.000" in prompts[1][1][-1]["text"]
    anchor = VisualProofAnchor(
        offset_sec=16,
        hud_or_onscreen_text="Filter",
        visible_entities_and_gear="wood",
        environment_and_lighting="daylight",
    )
    assert g.verify_canary_frame(b"frame", 16, anchor, "Example") == (0.95, 0.8)
    assert prompts[2][1][0]["type"] == "image"
    assert prompts[2][0] == "gemini-4-neon-medium"
    scores = g.score_candidate_clip(lease.file_uri, "video/mp4", 15, 18, "build", "a bridge")
    assert scores.composite_score == pytest.approx(67.5)
    assert scores.virality_potential == 50
    assert calls == [(6, "high"), (2, "low")]
    with pytest.raises(KeyError):
        g.score_candidate_clip("file:///not-an-input", "video/mp4", 15, 18, "build", "a bridge")


def test_no_fallback_or_raw_response_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    g = AntigravityGateway(AivisSettings(gemini_backend="antigravity", gemini_api_key="not-used"))

    async def bad(*args):
        return "invalid PRIVATE_CONTENT"

    monkeypatch.setattr(agy, "_request", bad)
    with pytest.raises(ValueError, match="Invalid _Ping") as exc:
        g.ping()
    assert "PRIVATE_CONTENT" not in str(exc.value)

    async def quota(*args):
        raise ValueError("quota")

    monkeypatch.setattr(agy, "_request", quota)
    with pytest.raises(ValueError, match="quota"):
        g.ping()


def test_multi_frame_verdicts_require_complete_ordered_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = AntigravityGateway(AivisSettings(gemini_backend="antigravity"))
    frames = [
        (
            b"frame",
            i,
            VisualProofAnchor(
                offset_sec=i,
                hud_or_onscreen_text="Filter",
                visible_entities_and_gear="wood",
                environment_and_lighting="daylight",
            ),
        )
        for i in [3, 5]
    ]
    responses = iter([[1, 2], [1], [1, 1], [2, 1]])

    async def request(settings, model, blocks):
        assert [b["type"] for b in blocks] == ["text", "image", "text", "image", "text"]
        return json.dumps(
            {
                "matches": [
                    {"image_number": n, "match_probability": 0.92, "confidence": 0.9}
                    for n in next(responses)
                ]
            }
        )

    monkeypatch.setattr(agy, "_request", request)
    assert g.verify_canary_frames(frames, "Example") == [(0.92, 0.9)] * 2
    for _ in range(3):
        with pytest.raises(ValueError, match="numbered verdict"):
            g.verify_canary_frames(frames, "Example")


def test_short_video_watcher_gets_video_and_absolute_time_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = AntigravityGateway(AivisSettings(gemini_backend="antigravity"))
    path = tmp_path / "example.mp4"
    path.write_bytes(b"mp4")
    lease = g.ensure_file_uploaded(path, "example", None)
    monkeypatch.setattr(agy, "_segment", lambda *args: b"original video with audio")
    seen = []

    def frame(src, ts, duration):
        assert src == path.resolve()
        assert 90 <= ts < duration == 99
        seen.append(ts)
        return b"reference"

    async def request(settings, model, blocks):
        assert base64.b64decode(blocks[0]["resource"]["blob"]) == b"original video with audio"
        assert [b["type"] for b in blocks[1:-1]] == ["text", "image"] * 3
        assert "91.500s" in blocks[1]["text"] and "97.500s" in blocks[5]["text"]
        return '{"detected_game_title":"Test","window_summary":"Menu","beats":[]}'

    monkeypatch.setattr("aivis.media.ffmpeg.extract_canary_frame_jpeg", frame)
    monkeypatch.setattr(agy, "_request", request)
    g.analyze_video_window(
        lease.file_uri,
        "video/mp4",
        90,
        99,
        2,
        "high",
        "gemini-4-neon",
        "Test",
        agy.WindowWatchResponse,
    )
    assert seen == [91.5, 94.5, 97.5]
