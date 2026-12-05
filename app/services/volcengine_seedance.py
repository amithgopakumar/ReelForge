import os
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import requests
from loguru import logger

from app.utils.request_logging import trace_http_call
from app.utils.provider_http import (
    RETRYABLE_STATUS_CODES,
    bounded_float as _bounded_float,
    code_message_error as _response_error,
    config_bool as _config_bool,
    is_retryable_error as _is_retryable_error,
    redact_secret as _redact_secret,
    response_status_code as _status_code,
    tls_verify as _tls_verify,
)

from app.config import config
from app.services import generation_progress
from app.models.schema import MaterialInfo, VideoAspect


DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_MODEL_ID = "doubao-seedance-1-0-pro-250528"
DEFAULT_RESOLUTION = "1080p"
DEFAULT_MIN_DURATION_SECONDS = 2
DEFAULT_MAX_DURATION_SECONDS = 12
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_RUN_TIMEOUT_SECONDS = 1800.0
MAX_POLL_RETRIES = 5
RETRY_BASE_SECONDS = 1.0
TERMINAL_FAILURE_STATUSES = frozenset(
    {"failed", "cancelled", "canceled", "expired"}
)
# Ark itself reports "queued" before "running". Ark-compatible gateways reached
# through volcengine_seedance_base_url may report the same waiting state as
# "pending", so it is polled like "queued" instead of failing as unknown.
ACTIVE_STATUSES = frozenset({"queued", "pending", "running"})
SUPPORTED_RESOLUTIONS = frozenset({"480p", "720p", "1080p"})


@dataclass(frozen=True)
class SeedanceEndpoint:
    """
    Submission snapshot for an endpoint using the same protocol, so different providers
    don't overwrite each other's global config.
    """

    provider_id: str
    display_name: str
    api_key: str = field(repr=False)
    tasks_url: str
    model: str
    resolution: str
    min_duration: int = 2
    max_duration: int = 30
    watermark: bool = False
    generate_audio: bool = False
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS
    run_timeout: float = DEFAULT_RUN_TIMEOUT_SECONDS


class VolcEngineSeedanceError(RuntimeError):
    """Deterministic configuration, request or response error."""

    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message)
        # Once the remote task has been created, every error type carries the task
        # ID. Callers don't need separate recovery logic per exception subclass, and
        # the WebUI/API can reliably show it for troubleshooting.
        self.task_id = task_id


class VolcEngineSeedanceUnconfirmedTaskError(VolcEngineSeedanceError):
    """A paid task may exist remotely, but its final state can't be confirmed here."""

    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message, task_id=task_id)


class VolcEngineSeedanceDownloadError(VolcEngineSeedanceError):
    """The remote paid task succeeded, but the video could not be downloaded locally."""

    def __init__(self, message: str, task_id: str):
        super().__init__(message, task_id=task_id)


def get_api_key(settings: Mapping[str, Any] | None = None) -> str:
    """
    Read the Ark credentials using one explicit, unambiguous priority order.

    The Seedance-specific setting has the highest priority; the only supported
    runtime environment variable is the clearly named ``VOLCENGINE_ARK_API_KEY``.
    The legacy ``volcengine_api_key`` is only a shared-config fallback, so users who
    already set up Ark LLMs don't have to enter the same key again after upgrading.
    """
    settings = config.app if settings is None else settings
    configured = str(settings.get("volcengine_seedance_api_key", "") or "").strip()
    environment_key = os.getenv("VOLCENGINE_ARK_API_KEY", "").strip()
    shared_ark_key = str(settings.get("volcengine_api_key", "") or "").strip()
    return configured or environment_key or shared_ark_key


def is_enabled(settings: Mapping[str, Any] | None = None) -> bool:
    return bool(get_api_key(settings))


def _base_url() -> str:
    return str(
        config.app.get("volcengine_seedance_base_url", DEFAULT_BASE_URL)
        or DEFAULT_BASE_URL
    ).rstrip("/")


def _model_id() -> str:
    return str(
        config.app.get("volcengine_seedance_model", DEFAULT_MODEL_ID)
        or DEFAULT_MODEL_ID
    ).strip()


def _resolution() -> str:
    configured = config.app.get("volcengine_seedance_resolution", DEFAULT_RESOLUTION)
    value = str(configured).strip().lower()
    if value not in SUPPORTED_RESOLUTIONS:
        # The resolution directly determines the spec of the paid task. An invalid
        # value must not silently fall back to the highest default resolution. When
        # the setting is missing, get() supplies the default; but once the user
        # explicitly writes an invalid value such as empty, None or 0, it must raise
        # an error, or it could still incur unexpected charges.
        supported = ", ".join(sorted(SUPPORTED_RESOLUTIONS))
        raise VolcEngineSeedanceError(
            f"Unsupported Seedance resolution {value!r}; expected one of: {supported}"
        )
    return value


def _duration_bounds() -> tuple[int, int]:
    def read(key: str, default: int) -> int:
        try:
            value = int(config.app.get(key, default))
        except (TypeError, ValueError, OverflowError):
            # TOML accepts `inf`; int(inf) raises OverflowError, which is not
            # a provider error and would abort the task with a traceback.
            return default
        return value if value >= 1 else default

    minimum = read(
        "volcengine_seedance_min_duration", DEFAULT_MIN_DURATION_SECONDS
    )
    maximum = read(
        "volcengine_seedance_max_duration", DEFAULT_MAX_DURATION_SECONDS
    )
    return minimum, max(minimum, maximum)


def _rendition_size(aspect: VideoAspect, resolution: str) -> tuple[int, int]:
    # Ark's 480p video actually comes out with a long edge of 864 due to encoder
    # alignment, not the mathematically derived 854; 720p and 1080p output 1280 and
    # 1920 at the official ratio. Real calls from this machine confirmed that a 480p
    # portrait output is 480x864. The source record must describe the real output,
    # or later audits or material diagnostics would see dimensions that don't match
    # the file.
    short_edge = {"480p": 480, "720p": 720, "1080p": 1080}[resolution]
    long_edge = {"480p": 864, "720p": 1280, "1080p": 1920}[resolution]
    if aspect == VideoAspect.portrait:
        return short_edge, long_edge
    if aspect == VideoAspect.square:
        return short_edge, short_edge
    return long_edge, short_edge


def generate_videos(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
    *,
    endpoint: SeedanceEndpoint | None = None,
) -> list[MaterialInfo]:
    """
    Submit a Seedance text-to-video task; the original Ark config is still used by
    default.
    """
    api_key = endpoint.api_key if endpoint else get_api_key()
    provider_id = endpoint.provider_id if endpoint else "volcengine_seedance"
    display_name = endpoint.display_name if endpoint else "Volcano Engine Seedance"
    if not api_key:
        raise VolcEngineSeedanceError(
            f"{display_name} requires an API key"
            if endpoint
            else "Volcano Engine Seedance requires an Ark API key"
        )

    term = str(search_term or "").strip()
    if not term:
        # An empty prompt may come from an upstream script-splitting error. A paid
        # generation source must not submit it to the remote side: even if the API
        # accepted the request, the result would be an unusable video that is
        # already billed.
        raise VolcEngineSeedanceError("Seedance search term must not be empty")

    aspect = VideoAspect(video_aspect)
    try:
        requested_duration = max(int(minimum_duration), 1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VolcEngineSeedanceError(
            "Seedance clip duration must be a positive integer"
        ) from exc
    minimum, maximum = (
        (endpoint.min_duration, endpoint.max_duration) if endpoint else _duration_bounds()
    )
    duration = min(max(requested_duration, minimum), maximum)
    if duration != requested_duration:
        # Generating longer than requested doesn't affect the final video: editing
        # still trims to the clip duration. Generating shorter only happens when the
        # request exceeds the model maximum, in which case it can only be clamped to
        # that maximum. The other paid video sources all report this clamping;
        # otherwise users couldn't explain why clips in the final video are shorter
        # than configured.
        logger.info(
            "Seedance clip duration clamped to the configured model range: "
            f"requested={requested_duration}s, using={duration}s "
            f"(configured {minimum}-{maximum}s)"
        )
    resolution = endpoint.resolution if endpoint else _resolution()
    payload = {
        "model": endpoint.model if endpoint else _model_id(),
        "content": [{"type": "text", "text": term}],
        "ratio": aspect.value,
        "duration": duration,
        "resolution": resolution,
        "watermark": endpoint.watermark
        if endpoint else _config_bool("volcengine_seedance_watermark", False),
    }
    if endpoint:
        # New endpoints explicitly turn off the clip's native audio; the final video
        # still goes through the project's own voiceover and music pipeline.
        payload["generate_audio"] = endpoint.generate_audio
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    tasks_url = (
        endpoint.tasks_url if endpoint
        else f"{_base_url()}/contents/generations/tasks"
    )
    logger.info(
        f"generating video with {display_name}: "
        f"model={payload['model']}, term={term!r}, duration={duration}s"
    )

    # The submit endpoint is never retried automatically: a timeout or 5xx may occur
    # after the paid task has already been created, and blind retries would cause
    # duplicate charges. Only an explicit rejection response counts as a
    # deterministic failure.
    generation_progress.submitting(provider_id)
    try:
        response = trace_http_call(
            "POST", requests.post,
            tasks_url,
            json=payload,
            headers=headers,
            proxies=config.proxy,
            verify=_tls_verify(),
            timeout=(30, 60),
            allow_redirects=False,
        )
    except Exception as exc:
        raise VolcEngineSeedanceUnconfirmedTaskError(
            "Seedance submission returned no response; a paid task may already "
            "exist remotely: "
            f"error={type(exc).__name__}, detail={_redact_secret(exc, api_key)}"
        ) from exc

    status_code = _status_code(response)
    if 300 <= status_code < 400:
        raise VolcEngineSeedanceUnconfirmedTaskError(
            "Seedance submission returned a redirect; the paid task state is "
            "unknown and the request was not replayed"
        )
    if status_code >= 500:
        raise VolcEngineSeedanceUnconfirmedTaskError(
            f"Seedance submission failed with HTTP {status_code}; a paid task may "
            "already exist remotely"
        )
    if not 200 <= status_code < 300:
        raise VolcEngineSeedanceError(
            "Seedance video generation request rejected: "
            f"HTTP {status_code}, {_response_error(response, api_key)}"
        )
    try:
        body = response.json()
    except Exception as exc:
        raise VolcEngineSeedanceUnconfirmedTaskError(
            "Seedance submission returned an unreadable response; a paid task may "
            f"already exist remotely: error={type(exc).__name__}"
        ) from exc
    task_id = str(body.get("id") or "").strip() if isinstance(body, dict) else ""
    if not task_id:
        raise VolcEngineSeedanceUnconfirmedTaskError(
            "Seedance accepted the submission without returning a task id"
        )
    logger.info(f"{display_name} task created: id={task_id}")

    poll_options = (
        {"run_timeout": endpoint.run_timeout, "poll_interval": endpoint.poll_interval}
        if endpoint else {}
    )
    task = _wait_for_task(
        task_id=task_id,
        tasks_url=tasks_url,
        headers=headers,
        api_key=api_key,
        **poll_options,
    )
    if task is None:
        return []
    content = task.get("content")
    video_url = content.get("video_url") if isinstance(content, dict) else None
    if not isinstance(video_url, str) or not video_url.startswith(("http://", "https://")):
        raise VolcEngineSeedanceError(
            f"Seedance task succeeded without a downloadable video: id={task_id}",
            task_id=task_id,
        )

    rendition = {"id": task_id}
    if endpoint is None:
        width, height = _rendition_size(aspect, resolution)
        rendition.update(width=width, height=height)
    return [
        MaterialInfo(
            provider=provider_id,
            url=video_url,
            duration=duration,
            source_info={
                "provider": provider_id,
                "search_term": term,
                "asset_id": task_id,
                "rendition": rendition,
            },
        )
    ]


def _wait_for_task(
    *,
    task_id: str,
    tasks_url: str,
    headers: dict[str, str],
    api_key: str,
    run_timeout: float | None = None,
    poll_interval: float | None = None,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + (
        run_timeout if run_timeout is not None else _bounded_float(
            "volcengine_seedance_run_timeout",
            DEFAULT_RUN_TIMEOUT_SECONDS,
            60.0,
            7200.0,
        )
    )
    poll_interval = (
        poll_interval if poll_interval is not None else _bounded_float(
            "volcengine_seedance_poll_interval",
            DEFAULT_POLL_INTERVAL_SECONDS,
            0.5,
            60.0,
        )
    )
    generation_progress.remote('', task_id)
    consecutive_failures = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise VolcEngineSeedanceUnconfirmedTaskError(
                "Seedance task is still running after the configured local wait "
                f"timeout: id={task_id}",
                task_id=task_id,
            )

        # requests times the connect and read timeouts separately, so each uses half
        # of the remaining total time. Even if both connect and read hit their limit,
        # a single request won't deliberately exceed the overall deadline; the
        # networking library may still have tiny scheduling delays, and the next
        # deadline check prevents another retry.
        phase_timeout = max(min(remaining / 2.0, 30.0), 0.001)
        try:
            response = trace_http_call(
                "GET", requests.get,
                f"{tasks_url}/{task_id}",
                headers=headers,
                proxies=config.proxy,
                verify=_tls_verify(),
                timeout=(phase_timeout, phase_timeout),
                allow_redirects=False,
            )
            status_code = _status_code(response)
            if status_code in RETRYABLE_STATUS_CODES:
                raise requests.exceptions.HTTPError(
                    f"HTTP {status_code}", response=response
                )
            if not 200 <= status_code < 300:
                raise VolcEngineSeedanceUnconfirmedTaskError(
                    "Seedance task status is unknown: "
                    f"http_status={status_code}, detail={_response_error(response, api_key)}",
                    task_id=task_id,
                )
            body = response.json()
            if not isinstance(body, dict):
                raise VolcEngineSeedanceUnconfirmedTaskError(
                    "Seedance task status response is malformed", task_id=task_id
                )
        except VolcEngineSeedanceUnconfirmedTaskError:
            raise
        except Exception as exc:
            if not _is_retryable_error(exc):
                raise VolcEngineSeedanceUnconfirmedTaskError(
                    "Seedance polling failed and the paid task state is unknown: "
                    f"error={type(exc).__name__}, detail={_redact_secret(exc, api_key)}",
                    task_id=task_id,
                ) from exc

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VolcEngineSeedanceUnconfirmedTaskError(
                    "Seedance task is still running after the configured local wait "
                    f"timeout: id={task_id}",
                    task_id=task_id,
                ) from exc
            consecutive_failures += 1
            generation_progress.remote('', task_id, retrying=True)
            if consecutive_failures > MAX_POLL_RETRIES:
                raise VolcEngineSeedanceUnconfirmedTaskError(
                    "Seedance polling failed after retries; the paid task may still "
                    f"be running remotely: id={task_id}",
                    task_id=task_id,
                ) from exc
            delay = min(RETRY_BASE_SECONDS * consecutive_failures, remaining)
            logger.warning(
                "Seedance polling hit a transient error; retrying the same task: "
                f"id={task_id}, attempt={consecutive_failures}/{MAX_POLL_RETRIES}, "
                f"retry_in={delay:.1f}s"
            )
            time.sleep(delay)
            continue

        consecutive_failures = 0
        status = str(body.get("status") or "").strip().lower()
        generation_progress.remote('', task_id, status)
        if status == "succeeded":
            return body
        if status in TERMINAL_FAILURE_STATUSES:
            raise VolcEngineSeedanceError(
                "Seedance task did not produce a video: "
                f"id={task_id}, status={status}, "
                f"detail={_redact_secret(body.get('error'), api_key)}",
                task_id=task_id,
            )
        if status not in ACTIVE_STATUSES:
            raise VolcEngineSeedanceUnconfirmedTaskError(
                f"Seedance returned an unknown task status: id={task_id}, status={status!r}",
                task_id=task_id,
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise VolcEngineSeedanceUnconfirmedTaskError(
                "Seedance task is still running after the configured local wait "
                f"timeout: id={task_id}",
                task_id=task_id,
            )
        time.sleep(min(poll_interval, remaining))
