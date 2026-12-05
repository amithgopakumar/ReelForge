"""Helpers shared by the clients of paid remote providers: the text-to-video
services (MuAPI, useapi.net, Metaso MiniMax, Volcengine Seedance, OFOX, WaveSpeed)
and the background-music services (ElevenLabs Music, Sonilo)."""

import math
from typing import Any
from urllib.parse import quote_plus

import requests

from app.config import config

MAX_ERROR_TEXT_LENGTH = 500
# 429 and 5xx are transient failures worth a limited number of backoff retries;
# other 4xx responses are clear client errors and fail fast.
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def config_bool(key: str, default: bool) -> bool:
    """Read a boolean ``[app]`` setting; "0", "false", "no", "off" and "" are false."""
    value = config.app.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", ""}
    return bool(value)


def bounded_float(key: str, default: float, minimum: float, maximum: float) -> float:
    """
    Read a finite float setting, clamped to a safe range that won't overwhelm the
    remote service or the local machine.
    """
    try:
        value = float(config.app.get(key, default))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, minimum), maximum)


def tls_verify() -> bool:
    return config_bool("tls_verify", True)


def response_status_code(response: Any) -> int:
    """Return the status code, or 200 when a test double or error object has none."""
    try:
        return int(getattr(response, "status_code", 200))
    except (TypeError, ValueError):
        return 200


def is_retryable_error(
    error: Exception, retryable_status_codes: frozenset = RETRYABLE_STATUS_CODES
) -> bool:
    """
    Decide whether a polling error is worth retrying.

    Network errors such as connection failures and timeouts have no status code and
    are treated as transient; responses with a status code are retried only on the
    given retryable codes (429 and 5xx by default).
    """
    if isinstance(
        error,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ),
    ):
        return True
    response = getattr(error, "response", None)
    return (
        response is not None
        and response_status_code(response) in retryable_status_codes
    )


def redact_secret(value: Any, secret: str) -> str:
    """
    Keep text useful for troubleshooting while removing the API key, the URL-encoded
    key and proxy credentials, capped at ``MAX_ERROR_TEXT_LENGTH`` characters.
    """
    text = str(value or "")
    if secret:
        text = text.replace(secret, "***")
        encoded = quote_plus(secret)
        if encoded != secret:
            text = text.replace(encoded, "***")
    for proxy_url in config.proxy.values():
        proxy_secret = str(proxy_url or "")
        if proxy_secret:
            text = text.replace(proxy_secret, "***")
    return text[:MAX_ERROR_TEXT_LENGTH]


def code_message_error(response: Any, api_key: str) -> str:
    """Summarise a JSON error body of the form ``{"error": {"code", "message"}}``
    (or top-level ``code``/``message``) as "code: message", without the API key."""
    try:
        payload = response.json()
    except Exception:
        return f"HTTP {response_status_code(response)}"
    if not isinstance(payload, dict):
        return f"HTTP {response_status_code(response)}"
    error = payload.get("error")
    if isinstance(error, dict):
        code = error.get("code") or payload.get("code")
        message = error.get("message") or payload.get("message")
    else:
        code = payload.get("code")
        message = payload.get("message") or error
    detail = ": ".join(str(item) for item in (code, message) if item not in (None, ""))
    return redact_secret(detail or f"HTTP {response_status_code(response)}", api_key)


def bounded_error_body(response: requests.Response, max_bytes: int) -> str:
    """
    Read only a bounded part of a third-party error body, so abnormal responses
    cannot exhaust memory or pollute the task log.
    """
    try:
        body_bytes = next(
            response.iter_content(chunk_size=max_bytes),
            b"",
        )
    except requests.RequestException:
        body_bytes = b""
    if isinstance(body_bytes, bytes):
        try:
            body = body_bytes.decode(
                response.encoding or "utf-8",
                errors="replace",
            )
        except LookupError:
            # response.encoding comes straight from the charset declared upstream; an
            # unknown value (e.g. charset=unknown-charset) makes codecs raise
            # LookupError, while errors= only affects UnicodeDecodeError. The old
            # response.text fell back to UTF-8 internally; keep the same behavior here
            # so this exception cannot bypass the caller's music fallback chain.
            body = body_bytes.decode("utf-8", errors="replace")
    else:
        body = str(body_bytes)
    body = body.strip().replace("\n", " ")[:max_bytes]
    return body or response.reason or "request failed"
