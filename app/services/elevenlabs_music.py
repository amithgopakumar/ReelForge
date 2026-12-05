import math
import os
import tempfile
from pathlib import Path
from typing import Any

import requests
from loguru import logger

from app.utils.request_logging import trace_http_call

from app.config import config
from app.services import bgm as bgm_service
from app.utils import provider_http, utils, video_proxy


DEFAULT_BASE_URL = "https://api.elevenlabs.io"
VIDEO_TO_MUSIC_PATH = "/v1/music/video-to-music"
SUBSCRIPTION_PATH = "/v1/user/subscription"
DEFAULT_MODEL_ID = "music_v2"
SUPPORTED_MODEL_IDS = frozenset({"music_v1", "music_v2"})
MAX_VIDEO_DURATION_SECONDS = 600
MAX_PROMPT_LENGTH = 1000
MAX_PROXY_BYTES = 200 * 1024 * 1024
MAX_GENERATED_AUDIO_BYTES = 50 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 500


class ElevenLabsMusicError(RuntimeError):
    """An ElevenLabs music request, proxy creation or returned-audio check failed."""


class ElevenLabsPaidPlanRequiredError(ElevenLabsMusicError):
    """The key is valid, but the account's plan lacks the ElevenLabs Music API."""


class ElevenLabsAuthenticationError(ElevenLabsMusicError):
    """The ElevenLabs API key is missing or was rejected by the server."""


def get_api_key() -> str:
    """
    Read the shared ElevenLabs API key.

    Music generation uses the same account configuration as the existing ElevenLabs
    TTS, so users don't have to maintain two keys in the WebUI; the environment
    variable is only a fallback when the local config is empty.
    """
    configured_key = str(config.elevenlabs.get("api_key", "") or "").strip()
    return configured_key or os.getenv("ELEVENLABS_API_KEY", "").strip()


def is_enabled() -> bool:
    return bool(get_api_key())


def _base_url() -> str:
    return str(
        config.elevenlabs.get("music_base_url", DEFAULT_BASE_URL)
        or DEFAULT_BASE_URL
    ).rstrip("/")


def _model_id() -> str:
    """Allow only public Video-to-Music models; fall back safely if misconfigured."""
    model_id = str(
        config.elevenlabs.get("music_model_id", DEFAULT_MODEL_ID)
        or DEFAULT_MODEL_ID
    ).strip()
    return model_id if model_id in SUPPORTED_MODEL_IDS else DEFAULT_MODEL_ID


def _request_timeout() -> tuple[int, int]:
    """
    Cap the music read timeout, balancing the time long videos need to generate
    against recovering from a bad configuration.
    """
    raw_timeout = config.elevenlabs.get("music_timeout", 600)
    try:
        read_timeout = float(raw_timeout)
    except (TypeError, ValueError):
        read_timeout = 600
    if not math.isfinite(read_timeout) or read_timeout <= 0:
        read_timeout = 600
    return 15, max(1, math.ceil(min(read_timeout, 1800)))


def _safe_response_error(response: requests.Response) -> str:
    return provider_http.bounded_error_body(response, MAX_ERROR_BODY_BYTES)


def test_connection() -> dict[str, Any]:
    """
    Check the API key and account plan via the subscription endpoint, which does not
    consume music generation credits.

    This endpoint can only confirm that the key can read subscription info and that
    the account is not on the free plan; it cannot prove the key actually has access
    to the Music endpoint. ElevenLabs allows keys to be restricted by endpoint, quota
    and IP, so the UI success message must keep this caveat, and the actual access is
    only confirmed by the generation request. Billing and usage details from the
    response are never logged, to avoid recording private account information.
    """
    api_key = get_api_key()
    if not api_key:
        raise ElevenLabsAuthenticationError("ElevenLabs API key is required")
    try:
        with trace_http_call(
            "GET", requests.get,
            f"{_base_url()}{SUBSCRIPTION_PATH}",
            headers={"xi-api-key": api_key},
            timeout=(15, 30),
            stream=True,
            allow_redirects=False,
        ) as response:
            if 300 <= response.status_code < 400:
                raise ElevenLabsMusicError(
                    "ElevenLabs account check returned a redirect; "
                    "the API key was not forwarded"
                )
            if response.status_code == 401:
                raise ElevenLabsAuthenticationError(
                    "ElevenLabs API key was rejected (401): "
                    f"{_safe_response_error(response)}"
                )
            if not response.ok:
                raise ElevenLabsMusicError(
                    "ElevenLabs account check failed "
                    f"({response.status_code}): "
                    f"{_safe_response_error(response)}"
                )
            try:
                payload = response.json()
            except ValueError as exc:
                raise ElevenLabsMusicError(
                    "ElevenLabs returned an invalid subscription response"
                ) from exc
    except requests.RequestException as exc:
        raise ElevenLabsMusicError(
            f"failed to connect to ElevenLabs: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ElevenLabsMusicError(
            "ElevenLabs returned an unexpected subscription response"
        )
    tier = str(payload.get("tier") or "").strip().lower()
    if not tier:
        raise ElevenLabsMusicError(
            "ElevenLabs subscription response does not include an account tier"
        )
    if tier == "free":
        raise ElevenLabsPaidPlanRequiredError(
            "ElevenLabs Music API requires a paid plan; "
            "the current account is on the free tier"
        )
    logger.info(f"ElevenLabs account and plan check succeeded: tier={tier}")
    return payload


def validate_generation_access() -> None:
    """
    Rule out accounts that definitely cannot generate music before the expensive
    video pipeline starts.

    A free plan and an invalid key are deterministic errors and must stop the task
    immediately, before LLM, TTS and material service credits are spent. The
    subscription endpoint may also be unreachable because of a Music-only endpoint
    scope, IP restrictions or temporary network problems; these results do not prove
    the Music API is unavailable, so only a warning is logged and the real generation
    request decides the outcome, to avoid wrongly blocking a restricted but usable key.
    """
    try:
        test_connection()
    except (ElevenLabsPaidPlanRequiredError, ElevenLabsAuthenticationError):
        raise
    except ElevenLabsMusicError as exc:
        logger.warning(
            "ElevenLabs account preflight was inconclusive; "
            f"generation will verify Music API access: error={exc}"
        )


def _remove_file(file_path: str) -> None:
    utils.remove_file_quietly(file_path, "ElevenLabs temporary file")


def _create_video_proxy(video_path: str) -> str:
    """Silent proxy within the official 200 MB upload limit; the caller deletes it
    after the request finishes."""
    return video_proxy.create_silent_proxy(
        video_path,
        label="ElevenLabs",
        prefix=".elevenlabs-music-proxy-",
        max_bytes=MAX_PROXY_BYTES,
        error_cls=ElevenLabsMusicError,
    )


def _stream_audio(response: requests.Response, temp_audio_path: str) -> int:
    """Save audio in chunks with a size cap so a bad response can't fill the disk."""
    total_bytes = 0
    with open(temp_audio_path, "wb") as output:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > MAX_GENERATED_AUDIO_BYTES:
                raise ElevenLabsMusicError(
                    "ElevenLabs audio exceeds the 50 MB limit"
                )
            output.write(chunk)
        output.flush()
        os.fsync(output.fileno())
    if total_bytes <= 0:
        raise ElevenLabsMusicError("ElevenLabs returned no audio data")
    return total_bytes


def _request_bgm(video_path: str, output_path: str, prompt: str) -> str:
    """
    Request ElevenLabs music and publish it atomically only after it is fully
    downloaded and has passed FFmpeg validation.
    """
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    descriptor, temp_audio_path = tempfile.mkstemp(
        prefix=".elevenlabs-music-",
        suffix=Path(output_path).suffix or ".mp3",
        dir=output_dir,
    )
    os.close(descriptor)
    try:
        model_id = _model_id()
        logger.info(
            "requesting ElevenLabs background music: "
            f"video={video_path}, model={model_id}, "
            f"prompt_provided={bool(prompt)}"
        )
        request_data = {"model_id": model_id}
        if prompt:
            request_data["description"] = prompt
        try:
            with open(video_path, "rb") as video_file:
                response = trace_http_call(
                    "POST", requests.post,
                    f"{_base_url()}{VIDEO_TO_MUSIC_PATH}",
                    headers={"xi-api-key": get_api_key()},
                    params={"output_format": "mp3_44100_128"},
                    files=[
                        (
                            # The official docs show the form array as ``videos[]``,
                            # but as of 2026-07-18 the production API returns 422 for
                            # that field; the actual Starlette parameter name is
                            # ``videos``. For multiple uploads, requests can keep
                            # adding fields with the same name.
                            "videos",
                            (Path(video_path).name, video_file, "video/mp4"),
                        )
                    ],
                    data=request_data,
                    stream=True,
                    timeout=_request_timeout(),
                    allow_redirects=False,
                )
                with response:
                    if 300 <= response.status_code < 400:
                        raise ElevenLabsMusicError(
                            "ElevenLabs generation returned a redirect; "
                            "the video and API key were not forwarded"
                        )
                    if not response.ok:
                        raise ElevenLabsMusicError(
                            "ElevenLabs generation failed "
                            f"({response.status_code}): "
                            f"{_safe_response_error(response)}"
                        )
                    total_bytes = _stream_audio(response, temp_audio_path)
        except requests.RequestException as exc:
            # A disconnect during download is also a request failure and must go
            # through the task fallback logic; it must not leave half an audio file or
            # make an already generated video fail entirely because of third-party
            # network hiccups.
            raise ElevenLabsMusicError(
                f"failed to request ElevenLabs music: {exc}"
            ) from exc

        try:
            bgm_service.validate_audio_file(temp_audio_path, timeout_seconds=120)
        except (bgm_service.BgmUploadError, bgm_service.BgmServiceError) as exc:
            raise ElevenLabsMusicError(
                "ElevenLabs returned audio that FFmpeg cannot decode"
            ) from exc
        os.replace(temp_audio_path, output_path)
        temp_audio_path = ""
        logger.info(
            "ElevenLabs background music generated: "
            f"output={output_path}, size={total_bytes} bytes"
        )
        return output_path
    finally:
        _remove_file(temp_audio_path)


def generate_bgm(
    video_path: str,
    output_path: str,
    video_duration: float,
    prompt: str = "",
) -> str:
    """Generate ElevenLabs BGM matching the length and visuals of a combined video."""
    if not get_api_key():
        raise ElevenLabsMusicError("ElevenLabs API key is required")
    if not os.path.isfile(video_path):
        raise ElevenLabsMusicError("ElevenLabs input video does not exist")
    try:
        duration = float(video_duration)
    except (TypeError, ValueError) as exc:
        raise ElevenLabsMusicError(
            "ElevenLabs video duration is invalid"
        ) from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ElevenLabsMusicError("ElevenLabs video duration is invalid")
    if duration > MAX_VIDEO_DURATION_SECONDS:
        raise ElevenLabsMusicError(
            "ElevenLabs supports videos up to 600 seconds"
        )
    prompt = str(prompt or "").strip()
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise ElevenLabsMusicError(
            "ElevenLabs music prompt exceeds 1000 characters"
        )

    proxy_path = ""
    try:
        proxy_path = _create_video_proxy(video_path)
        return _request_bgm(proxy_path, output_path, prompt)
    except ElevenLabsMusicError:
        raise
    except OSError as exc:
        raise ElevenLabsMusicError(
            f"ElevenLabs local file operation failed: {exc}"
        ) from exc
    finally:
        _remove_file(proxy_path)
