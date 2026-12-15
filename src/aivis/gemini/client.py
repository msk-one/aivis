"""Gemini 4 Interactions API (v1) and Decisions API (v1beta) gateway."""

from __future__ import annotations

import base64
import inspect
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

from google import genai
from google.genai import errors
from pydantic import BaseModel
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from aivis.config import AivisSettings
from aivis.models.catalog import CalibratedClipScores
from aivis.models.index import VisualProofAnchor
from aivis.models.media import GeminiFileLease
from aivis.security import redact_secrets

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}

_CLIP_SCORING_RUBRIC: dict[str, dict[str, Any]] = {
    "scenario_relevance": {
        "type": "score",
        "instructions": "How strongly does this clip match the user's target scenario prompt?",
        "criteria": [
            "0 - Completely unrelated to the requested scenario.",
            "1 - Tangentially related at best; does not fulfill the core scenario.",
            "2 - Partially matches the scenario, but weak or generic execution.",
            "3 - Clear, solid match to the requested scenario with recognizable payoff.",
            "4 - Bullseye quintessential match to the exact scenario requested.",
        ],
    },
    "virality_potential": {
        "type": "score",
        "instructions": (
            "How likely is this gaming clip to hold attention, earn shares, and perform "
            "strongly on short-form platforms (TikTok/Shorts/Reels)?"
        ),
        "criteria": [
            "0 - Routine filler gameplay with no entertainment value or payoff.",
            "1 - Mildly interesting moment, unlikely to keep viewers past a few seconds.",
            "2 - Decent clip for fans of the game, moderate shareability.",
            "3 - Strong standout moment with high rewatch and share appeal.",
            "4 - Peak viral highlight with instant payoff and broad shareability.",
        ],
    },
    "hook_strength_first_2s": {
        "type": "score",
        "instructions": (
            "How gripping are the opening 2 seconds of this clip visually and audibly?"
        ),
        "criteria": [
            "0 - Dead air, static menu, or slow empty traversal in the opening 2 seconds.",
            "1 - Slow setup with minimal visual tension or immediate curiosity.",
            "2 - Moderate opening; clear context but takes several seconds to heat up.",
            "3 - Immediate motion, tension, or vocal cue that pulls the viewer in.",
            "4 - Explosive, scroll-stopping opening frame and sound within the first 2 seconds.",
        ],
    },
    "visual_clarity": {
        "type": "score",
        "instructions": (
            "How clean, legible, and visually readable is the gameplay action in this clip?"
        ),
        "criteria": [
            "0 - Unwatchable due to heavy compression, black frames, severe stutter, or obstruction.",
            "1 - Hard to follow; dark, cluttered, blurry, or obscured by intrusive overlays.",
            "2 - Watchable, with minor clutter, motion blur, or UI noise.",
            "3 - Clean, sharp gameplay where the key action is easy to follow.",
            "4 - Crisp, high-contrast framing where every key movement and payoff pops.",
        ],
    },
    "audio_reaction_energy": {
        "type": "score",
        "instructions": (
            "How compelling is the vocal reaction, banter, and/or in-game audio impact?"
        ),
        "criteria": [
            "0 - Silent, muted, or severely clipped/distorted audio.",
            "1 - Flat, low-energy ambient sound with no notable vocal or SFX punch.",
            "2 - Present gameplay audio or mild commentary without strong emotional spikes.",
            "3 - Expressive vocal reaction, funny banter, or punchy in-game sound cues.",
            "4 - Electric, contagious reaction and/or iconic audio impact elevating the moment.",
        ],
    },
}


def _is_transient_error(exc: BaseException) -> bool:
    """Return True for transient network or API errors eligible for backoff retry."""
    if isinstance(exc, errors.ServerError):
        return True
    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        return code in _TRANSIENT_HTTP_CODES
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    cls_name = type(exc).__name__
    module_name = type(exc).__module__
    return module_name.startswith("httpx") and (
        "Timeout" in cls_name or "Transport" in cls_name or "Connect" in cls_name
    )


def _normalize_thinking_level(model: str, thinking_level: str) -> str:
    """Clamp thinking_level for models with narrower supported ranges."""
    level = thinking_level.strip().lower()
    if model == "gemini-4-carbon" and level == "xhigh":
        return "high"
    return level


def _extract_file_state(file_obj: Any) -> str:
    """Safely extract uppercase file state string from a google-genai File object."""
    state = getattr(file_obj, "state", None)
    if state is None:
        return ""
    name = getattr(state, "name", None)
    if name is not None:
        return str(name).upper()
    return str(state).upper()


def _get_cached_lease(cache: Any, fingerprint: str) -> GeminiFileLease | None:
    """Retrieve a cached GeminiFileLease from a dict or cache store object if supported."""
    if cache is None:
        return None
    if isinstance(cache, dict):
        lease = cache.get(fingerprint)
        return lease if isinstance(lease, GeminiFileLease) else None

    for attr in (
        "get_gemini_lease",
        "load_gemini_lease",
        "get_file_lease",
        "load_file_lease",
        "get_lease",
    ):
        method = getattr(cache, attr, None)
        if callable(method):
            result = method(fingerprint)
            if isinstance(result, GeminiFileLease):
                return result
            if isinstance(result, dict):
                return GeminiFileLease.model_validate(result)
            return None
    return None


def _save_cached_lease(cache: Any, lease: GeminiFileLease) -> None:
    """Persist a GeminiFileLease to a dict or cache store object if supported."""
    if cache is None:
        return
    if isinstance(cache, dict):
        cache[lease.fingerprint] = lease
        return

    for attr in (
        "save_gemini_lease",
        "put_gemini_lease",
        "set_gemini_lease",
        "save_file_lease",
        "put_file_lease",
        "save_lease",
        "set_lease",
    ):
        method = getattr(cache, attr, None)
        if callable(method):
            sig = inspect.signature(method)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            if len(params) == 1:
                method(lease)
            else:
                method(lease.fingerprint, lease)
            return


def _build_static_video_part(
    file_uri: str,
    mime_type: str,
    start_sec: float,
    end_sec: float,
    fps: float,
    resolution: str,
) -> dict[str, Any]:
    """Build a static-processing Gemini Interactions/Decisions video content block."""
    clamped_start = max(0.0, float(start_sec))
    clamped_end = max(clamped_start + 0.1, float(end_sec))
    return {
        "type": "video",
        "uri": file_uri,
        "mime_type": mime_type,
        "resolution": resolution,
        "processing": {
            "type": "static",
            "start_offset": f"{clamped_start:.2f}s",
            "end_offset": f"{clamped_end:.2f}s",
            "fps": fps,
        },
    }


@runtime_checkable
class GeminiGatewayProtocol(Protocol):
    """Protocol for all Gemini 4 and Gemini Decision 1 API interactions."""

    def ensure_file_uploaded(
        self, media_path: Path, fingerprint: str, cache: Any
    ) -> GeminiFileLease:
        """Upload media_path to the Gemini Files API (or reuse a valid cached lease)."""
        ...

    def analyze_video_window(
        self,
        file_uri: str,
        mime_type: str,
        start_sec: float,
        end_sec: float,
        fps: float,
        resolution: str,
        model: str,
        prompt: str,
        schema_cls: type[T],
        thinking_level: str = "high",
        use_background: bool = True,
    ) -> T:
        """Analyze a static video window and parse structured JSON into schema_cls."""
        ...

    def generate_structured_text(
        self,
        model: str,
        prompt: str,
        schema_cls: type[T],
        thinking_level: str = "high",
    ) -> T:
        """Generate structured JSON text output via the Interactions API."""
        ...

    def verify_canary_frame(
        self,
        jpeg_bytes: bytes,
        timestamp_sec: float,
        anchor: VisualProofAnchor,
        detected_game: str,
    ) -> tuple[float, float]:
        """Blindly verify a canary JPEG frame against a VisualProofAnchor via gemini-decision-1."""
        ...

    def score_candidate_clip(
        self,
        file_uri: str,
        mime_type: str,
        start_sec: float,
        end_sec: float,
        scenario_prompt: str,
        clip_summary: str,
    ) -> CalibratedClipScores:
        """Score a candidate clip on 5 calibrated rubric axes via gemini-decision-1."""
        ...

    def ping(self) -> tuple[bool, str]:
        """Check connectivity and credentials against the Gemini API."""
        ...


class GeminiGateway:
    """Production Gemini 4 gateway using v1 Interactions API and v1beta Decisions API."""

    def __init__(
        self,
        settings: AivisSettings,
        *,
        v1_client: Any | None = None,
        v1beta_client: Any | None = None,
        poll_interval_sec: float = 2.0,
        file_poll_interval_sec: float = 2.0,
        file_active_timeout_sec: float = 600.0,
        interaction_timeout_sec: float = 900.0,
        retry_attempts: int = 4,
        retry_min_wait_sec: float = 1.0,
        retry_max_wait_sec: float = 30.0,
    ) -> None:
        self.settings = settings
        self._v1_client = v1_client
        self._v1beta_client = v1beta_client
        self._poll_interval_sec = poll_interval_sec
        self._file_poll_interval_sec = file_poll_interval_sec
        self._file_active_timeout_sec = file_active_timeout_sec
        self._interaction_timeout_sec = interaction_timeout_sec
        self._retry_attempts = max(1, retry_attempts)
        self._retry_min_wait_sec = retry_min_wait_sec
        self._retry_max_wait_sec = retry_max_wait_sec

    def _require_api_key(self) -> str:
        api_key = self.settings.gemini_api_key
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required to call the Gemini API."
            )
        return api_key

    def _get_v1_client(self) -> Any:
        if self._v1_client is None:
            self._v1_client = genai.Client(api_key=self._require_api_key())
        return self._v1_client

    def _get_v1beta_client(self) -> Any:
        if self._v1beta_client is None:
            self._v1beta_client = genai.Client(
                api_key=self._require_api_key(),
                http_options={"api_version": "v1beta"},
            )
        return self._v1beta_client

    def _call_with_retry(self, fn: Callable[[], Any]) -> Any:
        retrying = Retrying(
            retry=retry_if_exception(_is_transient_error),
            wait=wait_exponential(
                multiplier=self._retry_min_wait_sec,
                min=self._retry_min_wait_sec,
                max=self._retry_max_wait_sec,
            ),
            stop=stop_after_attempt(self._retry_attempts),
            reraise=True,
        )
        for attempt in retrying:
            with attempt:
                return fn()
        raise RuntimeError("Unreachable retry loop exit")  # pragma: no cover

    def _poll_interaction(self, client: Any, interaction: Any) -> Any:
        deadline = time.monotonic() + self._interaction_timeout_sec
        current = interaction
        while getattr(current, "status", None) in ("queued", "in_progress"):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Gemini interaction {getattr(current, 'id', '<unknown>')} timed out "
                    f"after {self._interaction_timeout_sec:.1f}s"
                )
            time.sleep(self._poll_interval_sec)
            interaction_id = current.id
            current = self._call_with_retry(
                lambda iid=interaction_id: client.interactions.get(iid)
            )
        status = getattr(current, "status", None)
        if status in ("failed", "cancelled", "incomplete"):
            error_info = getattr(current, "error", None)
            safe_error = redact_secrets(
                repr(error_info),
                extra_secrets=(self.settings.gemini_api_key,),
            )
            raise RuntimeError(
                f"Gemini interaction {getattr(current, 'id', '<unknown>')} ended with "
                f"status={status!r}, error={safe_error}"
            )
        return current

    def ensure_file_uploaded(
        self, media_path: Path, fingerprint: str, cache: Any
    ) -> GeminiFileLease:
        client = self._get_v1_client()

        cached = _get_cached_lease(cache, fingerprint)
        if cached is not None and cached.is_valid():
            try:
                remote = self._call_with_retry(
                    lambda name=cached.file_name: client.files.get(name=name)
                )
                if _extract_file_state(remote) == "ACTIVE":
                    return cached
            except Exception as exc:  # noqa: BLE001
                safe_exc = redact_secrets(
                    str(exc),
                    extra_secrets=(self.settings.gemini_api_key,),
                )
                logger.warning(
                    "Cached Gemini file lease %s unavailable (%s); re-uploading %s",
                    cached.file_name,
                    safe_exc,
                    media_path,
                )

        uploaded = self._call_with_retry(lambda: client.files.upload(file=str(media_path)))
        deadline = time.monotonic() + self._file_active_timeout_sec
        while True:
            state = _extract_file_state(uploaded)
            if state == "ACTIVE":
                break
            if state == "FAILED":
                safe_error = redact_secrets(
                    str(getattr(uploaded, "error", None)),
                    extra_secrets=(self.settings.gemini_api_key,),
                )
                raise RuntimeError(
                    f"Gemini Files API processing failed for {media_path}: {safe_error}"
                )
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out waiting for Gemini file {uploaded.name} to become ACTIVE "
                    f"(last state: {state!r})"
                )
            time.sleep(self._file_poll_interval_sec)
            file_name = uploaded.name
            uploaded = self._call_with_retry(
                lambda fname=file_name: client.files.get(name=fname)
            )

        now = datetime.now(UTC)
        lease = GeminiFileLease(
            fingerprint=fingerprint,
            file_name=uploaded.name,
            file_uri=uploaded.uri,
            mime_type=getattr(uploaded, "mime_type", None) or "video/mp4",
            uploaded_at_utc=now,
            expires_at_utc=now + timedelta(hours=47),
        )
        _save_cached_lease(cache, lease)
        return lease

    def analyze_video_window(
        self,
        file_uri: str,
        mime_type: str,
        start_sec: float,
        end_sec: float,
        fps: float,
        resolution: str,
        model: str,
        prompt: str,
        schema_cls: type[T],
        thinking_level: str = "high",
        use_background: bool = True,
    ) -> T:
        client = self._get_v1_client()
        video_part = _build_static_video_part(
            file_uri=file_uri,
            mime_type=mime_type,
            start_sec=start_sec,
            end_sec=end_sec,
            fps=fps,
            resolution=resolution,
        )
        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema_cls.model_json_schema(),
        }
        effective_thinking = _normalize_thinking_level(model, thinking_level)

        create_kwargs: dict[str, Any] = {
            "model": model,
            "input": [video_part, {"type": "text", "text": prompt}],
            "response_format": response_format,
            "generation_config": {"thinking_level": effective_thinking},
        }
        if use_background:
            create_kwargs["background"] = True

        interaction = self._call_with_retry(
            lambda: client.interactions.create(**create_kwargs)
        )
        if use_background or getattr(interaction, "status", None) in ("queued", "in_progress"):
            interaction = self._poll_interaction(client, interaction)

        output_text = getattr(interaction, "output_text", None)
        if not output_text:
            raise RuntimeError(
                f"Gemini interaction {getattr(interaction, 'id', '<unknown>')} returned empty output_text."
            )
        return schema_cls.model_validate_json(output_text)

    def generate_structured_text(
        self,
        model: str,
        prompt: str,
        schema_cls: type[T],
        thinking_level: str = "high",
    ) -> T:
        client = self._get_v1_client()
        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema_cls.model_json_schema(),
        }
        effective_thinking = _normalize_thinking_level(model, thinking_level)

        interaction = self._call_with_retry(
            lambda: client.interactions.create(
                model=model,
                input=[{"type": "text", "text": prompt}],
                response_format=response_format,
                generation_config={"thinking_level": effective_thinking},
            )
        )
        if getattr(interaction, "status", None) in ("queued", "in_progress"):
            interaction = self._poll_interaction(client, interaction)

        output_text = getattr(interaction, "output_text", None)
        if not output_text:
            raise RuntimeError(
                f"Gemini interaction {getattr(interaction, 'id', '<unknown>')} returned empty output_text."
            )
        return schema_cls.model_validate_json(output_text)

    def verify_canary_frame(
        self,
        jpeg_bytes: bytes,
        timestamp_sec: float,
        anchor: VisualProofAnchor,
        detected_game: str,
    ) -> tuple[float, float]:
        beta_client = self._get_v1beta_client()
        b64_image = base64.b64encode(jpeg_bytes).decode("ascii")
        claim_text = (
            f"Blind audit of a single video frame extracted at {timestamp_sec:.2f}s.\n"
            f"Claimed game title: {detected_game}\n"
            f"Claimed HUD / onscreen text: {anchor.hud_or_onscreen_text}\n"
            f"Claimed visible entities & gear: {anchor.visible_entities_and_gear}\n"
            f"Claimed environment & lighting: {anchor.environment_and_lighting}"
        )

        result = self._call_with_retry(
            lambda: beta_client.decisions.create(
                model=self.settings.decision_model,
                input=[
                    {
                        "type": "image",
                        "data": b64_image,
                        "mime_type": "image/jpeg",
                        "resolution": "high",
                    },
                    {"type": "text", "text": claim_text},
                ],
                questions={
                    "anchor_matches_frame": {
                        "type": "noul",
                        "instructions": (
                            "Does this video frame genuinely match the claimed visual proof "
                            "anchor (environment/architecture/lighting, 3D gameplay vs menu/catalogue "
                            "overlay, visible objects/gear/entities, and primary HUD layout/mode "
                            "banners)? Do NOT fail an accurate observation over minor <=2s motion "
                            "drift or tiny micro-font digit jitter (such as FPS, ping ms, or tiny "
                            "corner build-version strings). Fail only if the scene, gameplay mode, "
                            "location, entities, or major HUD state are fabricated or contradicted."
                        ),
                        "criteria": {
                            "true_description": (
                                "The frame clearly depicts the described environment/lighting, "
                                "gameplay vs menu mode, visible entities/gear, and compatible "
                                "primary HUD layout/banners."
                            ),
                            "false_description": (
                                "The frame shows a different scene or location, wrong weapon/entities, "
                                "a menu/black screen when active 3D gameplay was claimed (or vice versa), "
                                "or fabricated visual details."
                            ),
                        },
                    }
                },
            )
        )

        answer = result.answers["anchor_matches_frame"]
        prob = max(0.0, min(1.0, float(answer.noul)))
        confidence = max(0.0, min(1.0, float(answer.confidence)))
        return prob, confidence

    def score_candidate_clip(
        self,
        file_uri: str,
        mime_type: str,
        start_sec: float,
        end_sec: float,
        scenario_prompt: str,
        clip_summary: str,
    ) -> CalibratedClipScores:
        beta_client = self._get_v1beta_client()
        video_part = _build_static_video_part(
            file_uri=file_uri,
            mime_type=mime_type,
            start_sec=start_sec,
            end_sec=end_sec,
            fps=2.0,
            resolution="low",
        )
        context_text = (
            f"Target Scenario Prompt:\n{scenario_prompt}\n\n"
            f"Candidate Clip Interval: {start_sec:.2f}s - {end_sec:.2f}s\n"
            f"Editorial Summary:\n{clip_summary}"
        )

        result = self._call_with_retry(
            lambda: beta_client.decisions.create(
                model=self.settings.decision_model,
                input=[video_part, {"type": "text", "text": context_text}],
                questions=_CLIP_SCORING_RUBRIC,
            )
        )

        scaled: dict[str, float] = {}
        confidences: list[float] = []
        for axis in _CLIP_SCORING_RUBRIC:
            ans = result.answers[axis]
            scaled[axis] = max(0.0, min(100.0, (float(ans.score) / 4.0) * 100.0))
            confidences.append(max(0.0, min(1.0, float(ans.confidence))))

        composite = (
            scaled["scenario_relevance"] * self.settings.weight_scenario_relevance
            + scaled["virality_potential"] * self.settings.weight_virality_potential
            + scaled["hook_strength_first_2s"] * self.settings.weight_hook_strength_first_2s
            + scaled["visual_clarity"] * self.settings.weight_visual_clarity
            + scaled["audio_reaction_energy"] * self.settings.weight_audio_reaction_energy
        )
        composite = max(0.0, min(100.0, composite))
        mean_conf = sum(confidences) / len(confidences) if confidences else 0.0

        return CalibratedClipScores(
            composite_score=composite,
            scenario_relevance=scaled["scenario_relevance"],
            virality_potential=scaled["virality_potential"],
            hook_strength_first_2s=scaled["hook_strength_first_2s"],
            visual_clarity=scaled["visual_clarity"],
            audio_reaction_energy=scaled["audio_reaction_energy"],
            mean_confidence=max(0.0, min(1.0, mean_conf)),
        )

    def ping(self) -> tuple[bool, str]:
        if self._v1_client is None and not self.settings.gemini_api_key:
            return False, "GEMINI_API_KEY is not configured."
        try:
            client = self._get_v1_client()
            interaction = self._call_with_retry(
                lambda: client.interactions.create(
                    model=self.settings.watch_model,
                    input="Reply with OK.",
                    store=False,
                    generation_config={"thinking_level": "low"},
                )
            )
            text = (getattr(interaction, "output_text", None) or "").strip()
            return True, f"Gemini API reachable ({self.settings.watch_model}): {text or 'OK'}"
        except Exception as exc:  # noqa: BLE001
            safe_exc = redact_secrets(str(exc), extra_secrets=(self.settings.gemini_api_key,))
            return False, f"Gemini API ping failed: {safe_exc}"
