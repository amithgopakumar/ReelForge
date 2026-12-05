import json
import logging
import math
import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import List

from loguru import logger
from openai import AzureOpenAI, OpenAI
from openai.types.chat import ChatCompletion

from app.config import config
from app.models.llm_provider import DEFAULT_LLM_PROVIDER_ID, get_llm_provider
from app.utils import utils
from app.utils.request_logging import trace_sdk_call

_max_retries = 5
MIN_SCRIPT_PARAGRAPH_NUMBER = 1
MAX_SCRIPT_PARAGRAPH_NUMBER = 10
MAX_SCRIPT_PROMPT_LENGTH = 2000
MAX_SCRIPT_SYSTEM_PROMPT_LENGTH = 8000
# "Test Model Connection" sends only one tiny request. The OpenAI SDK defaults to a
# 600-second timeout with 2 automatic retries, so when the endpoint is unreachable
# (proxy, firewall or DNS failure) the test button first hangs for a long time and
# then leaves only "Request timed out." (see issue #1642). The connection test gets
# a short bounded timeout with SDK retries disabled so failures are fast and easy
# to diagnose; the real script generation pipeline keeps the SDK defaults so slow
# reasoning models and local Ollama cold starts aren't hurt.
LLM_CONNECTION_TEST_TIMEOUT_SECONDS = 30.0
LLM_CONNECTION_TEST_MAX_RETRIES = 0
# These fragments come from the messages of the OpenAI SDK's APITimeoutError /
# APIConnectionError and httpx's low-level connection exceptions; matching any of
# them is treated as "endpoint unreachable".
_CONNECTION_FAILURE_MARKERS = (
    "timed out",
    "timeout",
    "connection error",
    "connection refused",
    "connection reset",
    "connection aborted",
    "failed to connect",
)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_UNOPENED_THINK_BLOCK_RE = re.compile(r"^.*</think\s*>", re.IGNORECASE | re.DOTALL)
# Chat Completions and DashScope report "length", Gemini reports MAX_TOKENS.
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})
# Set while a caller reads its answer as JSON; see _json_answer().
_cut_off_answer_is_parsed = ContextVar("llm_cut_off_answer_is_parsed", default=False)
_URL_USERINFO_RE = re.compile(
    r"((?:https?|wss?)://)([^/\s?#@]+@)", re.IGNORECASE
)
_SENSITIVE_QUERY_RE = re.compile(
    r"([?&](?:api[_-]?key|access[_-]?token|token|key|secret|password)=)([^&#\s]+)",
    re.IGNORECASE,
)

DEFAULT_SCRIPT_SYSTEM_PROMPT = """
# Role: Video Script Generator

## Goals:
Generate a script for a video, depending on the subject of the video.

## Constrains:
1. the script is to be returned as a string with the specified number of paragraphs.
2. do not under any circumstance reference this prompt in your response.
3. get straight to the point, don't start with unnecessary things like, "welcome to this video".
4. you must not include any type of markdown or formatting in the script, never use a title.
5. only return the raw content of the script.
6. do not include "voiceover", "narrator" or similar indicators of what should be spoken at the beginning of each paragraph or line.
7. you must not mention the prompt, or anything about the script itself. also, never talk about the amount of paragraphs or lines. just write the script.
8. respond in the same language as the video subject.
""".strip()

# Default request timeout for subscription providers (OpenAI Codex / ChatGPT).
SUBSCRIPTION_DEFAULT_TIMEOUT = 300.0


def coerce_subscription_timeout(value, config_key: str = "timeout"):
    """
    Parse the configured timeout into a positive, finite number of seconds.

    TOML may contain either `timeout = 300` (int/float) or `"300"`
    (string), so `strip()` can't be called directly. nan / inf would make
    `subprocess.run(timeout=...)` block forever, so they are rejected as well.
    """
    if value is None:
        return SUBSCRIPTION_DEFAULT_TIMEOUT

    if isinstance(value, bool):
        # bool is a subclass of int, but True seconds is clearly not the timeout
        # the user meant.
        raise ValueError(f"{config_key} must be a number of seconds, got {value!r}")

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return SUBSCRIPTION_DEFAULT_TIMEOUT
        try:
            seconds = float(text)
        except ValueError:
            raise ValueError(
                f"{config_key} must be a number of seconds, got {value!r}"
            ) from None
    elif isinstance(value, (int, float)):
        seconds = float(value)
    else:
        raise ValueError(f"{config_key} must be a number of seconds, got {value!r}")

    if not math.isfinite(seconds):
        raise ValueError(f"{config_key} must be a finite number, got {value!r}")
    if seconds <= 0:
        raise ValueError(f"{config_key} must be greater than 0, got {value!r}")
    return seconds


def _resolve_provider_field_value(raw_value, default_value):
    """
    Fall back to the Registry default only when the value is "not configured".

    The old `raw or default_value` also replaced valid values such as 0 and false
    as if they were unset: `openai_codex_timeout = 0` was silently changed to 300,
    while `"0"` raised an error. The default applies only to None or a blank
    string, so config validation behaves the same for every way of writing a value.
    """
    if raw_value is None:
        return default_value
    if isinstance(raw_value, str) and not raw_value.strip():
        return default_value
    return raw_value


def _normalize_text_response(content, llm_provider: str) -> str:
    # When something fails or a request is blocked, different LLM SDKs may return
    # None, an empty string, or even a non-string object. Validate it here so a
    # later `.replace()` call doesn't raise an attribute error such as `NoneType`.
    if content is None:
        raise ValueError(f"[{llm_provider}] returned empty text content")

    if not isinstance(content, str):
        raise TypeError(
            f"[{llm_provider}] returned non-text content: {type(content).__name__}"
        )

    # Reasoning models such as MiniMax M3 and DeepSeek R1 may return their internal
    # reasoning wrapped in `<think>...</think>`. Video scripts and keywords only need
    # the final readable text; if it isn't cleaned up in the service layer, the
    # WebUI, subtitles and narration would all treat the reasoning as content.
    content = _THINK_BLOCK_RE.sub("", content)
    # The chat templates of models such as DeepSeek R1 and QwQ put the opening
    # `<think>` into the prompt, so the text returned by gateways like vLLM/Ollama is
    # just `reasoning...</think>answer`. After the paired tags are removed, anything
    # before a leftover closing tag is still reasoning and must not reach the script.
    content = _UNOPENED_THINK_BLOCK_RE.sub("", content)
    content = _UNCLOSED_THINK_BLOCK_RE.sub("", content).strip()
    if not content:
        raise ValueError(f"[{llm_provider}] returned empty text content")

    # The ``strip()`` above already removed leading/trailing whitespace. Single and
    # double newlines inside the text must be kept: script generation relies on
    # double newlines to separate paragraphs, and subtitle processing reads the
    # user's copy line by line.
    return content


def _sanitize_error_message(error: object) -> str:
    """
    Sanitize error messages returned to the WebUI/API so credentials in a custom
    base_url don't leak.

    Some OpenAI-compatible SDKs put the request URL verbatim into the exception
    message. If a user configured `https://user:pass@example.com/v1` for a proxy
    gateway, returning `str(e)` directly would expose the password to the page,
    API callers or later logs. Only the error text is changed, never the actual
    request URL, so normal calls are unaffected.
    """
    message = str(error)
    message = _URL_USERINFO_RE.sub(r"\1***:***@", message)
    message = _SENSITIVE_QUERY_RE.sub(r"\1***", message)
    return message


def _reject_truncated_response(finish_reason, llm_provider: str) -> None:
    """Fail an answer that the provider stopped at its output token limit.

    Such an answer still carries the text written so far. The Responses adapter
    already refuses an incomplete response; without the same check here the
    cut-off script is narrated, subtitled and rendered as if it were whole.
    """
    if _cut_off_answer_is_parsed.get():
        return
    reason = getattr(finish_reason, "value", finish_reason)
    if isinstance(reason, str) and reason.lower() in _TRUNCATED_FINISH_REASONS:
        raise ValueError(
            f"[{llm_provider}] response was cut off at the output token limit "
            f"(finish_reason={reason})"
        )


@contextmanager
def _json_answer():
    """Hand a cut-off answer to a caller that parses it as JSON.

    A script is prose, so a cut-off one cannot be told from a whole one and is
    refused. Search terms and social metadata are JSON: their parsers already
    refuse a value that is not complete, and a provider can report the limit on
    an answer whose array or object is all there.
    """
    token = _cut_off_answer_is_parsed.set(True)
    try:
        yield
    finally:
        _cut_off_answer_is_parsed.reset(token)


def _extract_chat_completion_text(response, llm_provider: str) -> str:
    # When something goes wrong, OpenAI-compatible APIs may return a response
    # with no choices, or with empty choices/message/content.
    # Validate the structure here to avoid low-level attribute errors such as
    # `NoneType is not subscriptable`.
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError(f"[{llm_provider}] returned empty choices")

    first_choice = choices[0]
    _reject_truncated_response(
        getattr(first_choice, "finish_reason", None), llm_provider
    )
    message = getattr(first_choice, "message", None)
    if message is None:
        raise ValueError(f"[{llm_provider}] returned empty message")

    content = getattr(message, "content", None)
    return _normalize_text_response(content, llm_provider)


def _get_response_field(value, key: str):
    """Read a field from either a dict or an SDK response object."""
    if isinstance(value, dict):
        return value.get(key)

    try:
        return value[key]
    except (KeyError, TypeError, AttributeError):
        return getattr(value, key, None)


def _sdk_transport_options(request_timeout, max_retries) -> dict:
    """Turn optional timeout/retry limits into OpenAI SDK client constructor args.

    When both are None an empty dict is returned and the client keeps the SDK
    defaults (600-second timeout, 2 automatic retries), so regular pipelines such
    as script generation behave as before; the request budget is tightened only
    when a caller that needs to fail fast, such as the connection test, passes
    bounded values explicitly.
    """
    options = {}
    if request_timeout is not None:
        options["timeout"] = request_timeout
    if max_retries is not None:
        options["max_retries"] = max_retries
    return options


def _explain_connection_test_failure(error_message: str) -> str:
    """Add troubleshooting hints to timeout/connection failures instead of showing
    only the raw SDK message.

    In issue #1642 the user's API itself worked; the failure was a network path
    problem between this machine and the endpoint (proxy, firewall or DNS), but
    "Request timed out." pointed to no possible cause. Other errors (auth, quota,
    etc.) are returned unchanged.
    """
    normalized = (error_message or "").lower()
    if not any(marker in normalized for marker in _CONNECTION_FAILURE_MARKERS):
        return error_message
    return (
        f"{error_message} (the request did not complete within "
        f"{LLM_CONNECTION_TEST_TIMEOUT_SECONDS:.0f}s). Please check that the "
        "configured base URL is reachable from this machine, and that no proxy "
        "or firewall is blocking the request."
    )


def _extract_qwen_generation_text(response) -> str:
    """
    Extract the text from a DashScope Generation response.

    When Qwen is called with `messages` it returns a chat structure:
    `output.choices[0].message.content`; only the old completion form returns
    `output.text`. Both paths are supported, so a None `output.text` doesn't lead
    to a `.replace()` call raising an undiagnosable AttributeError.
    """
    output = _get_response_field(response, "output")
    choices = _get_response_field(output, "choices") if output else None
    if choices is not None:
        if not choices:
            logger.warning("Qwen returned an empty choices list")
            raise ValueError("[qwen] returned empty choices")

        first_choice = choices[0]
        _reject_truncated_response(
            _get_response_field(first_choice, "finish_reason"), "qwen"
        )
        message = _get_response_field(first_choice, "message")
        content = _get_response_field(message, "content") if message else None
        if content is not None:
            return _normalize_text_response(content, "qwen")

    if output:
        _reject_truncated_response(_get_response_field(output, "finish_reason"), "qwen")
    text = _get_response_field(output, "text") if output else None
    return _normalize_text_response(text, "qwen")


def _generate_response(
    prompt: str,
    app_config=None,
    request_timeout: float | None = None,
    max_retries: int | None = None,
) -> str:
    sdk_client = None
    sdk_stream = None
    try:
        # The WebUI lets users prepare the next script while a video is being
        # generated. Callers can pass a snapshot of the config taken at submit time,
        # so model request retries never switch to another provider, base URL or
        # model because a background task finished and applied a new config.
        runtime_app_config = app_config if app_config is not None else config.app
        llm_provider = str(
            runtime_app_config.get("llm_provider", DEFAULT_LLM_PROVIDER_ID)
        ).lower()
        provider = get_llm_provider(llm_provider)
        if provider is None:
            raise ValueError(f"{llm_provider}: unsupported llm provider")

        logger.info(f"llm provider: {llm_provider}")
        api_key = runtime_app_config.get(provider.config_key("api_key"), "")
        configured_model = runtime_app_config.get(provider.config_key("model_name"), "")
        model_name = provider.resolve_model_name(configured_model)
        if configured_model and model_name != configured_model:
            logger.warning(
                f"{llm_provider} model '{configured_model}' is deprecated, "
                f"fallback to '{model_name}'"
            )
        configured_base_url = runtime_app_config.get(
            provider.config_key("base_url"), ""
        )
        base_url = provider.resolve_base_url(configured_base_url)
        if configured_base_url and configured_base_url.strip().rstrip("/") in {
            url.rstrip("/") for url in provider.deprecated_base_urls
        }:
            logger.warning(
                f"{llm_provider} base URL '{configured_base_url}' is deprecated, "
                f"fallback to '{base_url}'"
            )
        adapter = provider.adapter
        api_version = ""

        # Ollama's default URL depends on whether we're running in a container, so
        # it can't be stored as a static Registry value; the Registry still owns the
        # model and required-field rules, and runtime differences are resolved here.
        if llm_provider == "ollama":
            api_key = "ollama"
            if not base_url:
                base_url = config.get_default_ollama_base_url()

        if adapter == "azure":
            api_version = runtime_app_config.get(
                provider.config_key("api_version"), "2024-02-15-preview"
            )

        extra_values = {
            field.config_suffix: _resolve_provider_field_value(
                runtime_app_config.get(provider.config_key(field.config_suffix)),
                field.default_value,
            )
            for field in provider.extra_fields
        }

        if provider.requires_api_key and not api_key:
            raise ValueError(
                f"{llm_provider}: api_key is not set, please set it in the config.toml file."
            )
        if provider.requires_model_name and not model_name:
            raise ValueError(
                f"{llm_provider}: model_name is not set, please set it in the config.toml file."
            )
        if provider.requires_base_url and not base_url:
            raise ValueError(
                f"{llm_provider}: base_url is not set, please set it in the config.toml file."
            )

        for field in provider.extra_fields:
            if field.required and not extra_values[field.config_suffix]:
                raise ValueError(
                    f"{llm_provider}: {field.config_suffix} is not set, "
                    "please set it in the config.toml file."
                )

        if adapter == "qwen":
            import dashscope
            from dashscope.api_entities.dashscope_response import GenerationResponse

            response = trace_sdk_call(
                llm_provider, base_url, dashscope.Generation.call,
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                api_key=api_key,
            )
            if response:
                if isinstance(response, GenerationResponse):
                    status_code = response.status_code
                    if status_code != 200:
                        raise Exception(
                            f'[{llm_provider}] returned an error response: "{response}"'
                        )

                    return _extract_qwen_generation_text(response)
                else:
                    raise Exception(
                        f'[{llm_provider}] returned an invalid response: "{response}"'
                    )
            else:
                raise Exception(f"[{llm_provider}] returned an empty response")

        if adapter == "gemini":
            from google import genai
            from google.genai import types

            http_options = types.HttpOptions(base_url=base_url) if base_url else None
            generation_config = types.GenerateContentConfig(
                temperature=0.5,
                top_p=1,
                top_k=1,
                max_output_tokens=2048,
                safety_settings=[
                    types.SafetySetting(
                        category="HARM_CATEGORY_HARASSMENT",
                        threshold="BLOCK_ONLY_HIGH",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_HATE_SPEECH",
                        threshold="BLOCK_ONLY_HIGH",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                        threshold="BLOCK_ONLY_HIGH",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_DANGEROUS_CONTENT",
                        threshold="BLOCK_ONLY_HIGH",
                    ),
                ],
            )

            try:
                # Newer google-genai exposes model services through a unified
                # Client. The context manager closes the underlying HTTP connection
                # after the request, so frequent generation doesn't pile up
                # connections.
                with genai.Client(
                    api_key=api_key,
                    http_options=http_options,
                ) as client:
                    response = trace_sdk_call(
                        llm_provider, base_url, client.models.generate_content,
                        model=model_name,
                        contents=prompt,
                        config=generation_config,
                    )
                generated_text = response.text
            except (AttributeError, IndexError, ValueError) as e:
                logger.warning(f"gemini returned invalid response content: {str(e)}")
                raise ValueError(f"[{llm_provider}] returned invalid response content")

            # response.text is whatever was written before max_output_tokens.
            candidates = getattr(response, "candidates", None)
            _reject_truncated_response(
                getattr(candidates[0], "finish_reason", None) if candidates else None,
                llm_provider,
            )
            return _normalize_text_response(generated_text, llm_provider)

        if adapter == "cloudflare_ai_gateway":
            account_id = extra_values["account_id"]
            gateway_id = extra_values["gateway_id"]
            # Cloudflare's currently recommended AI Gateway REST API is compatible
            # with the OpenAI SDK. The Account ID builds the unified endpoint and
            # the Gateway ID is selected through a request header; the dedicated
            # Workers AI /ai/run/{model} endpoint is no longer called.
            client = sdk_client = OpenAI(
                api_key=api_key,
                base_url=(
                    f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
                ),
                default_headers={"cf-aig-gateway-id": gateway_id},
                **_sdk_transport_options(request_timeout, max_retries),
            )
            response = trace_sdk_call(
                llm_provider, base_url, client.chat.completions.create,
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
            )
            return _extract_chat_completion_text(response, llm_provider)

        if adapter == "litellm":
            import litellm

            if not model_name:
                raise ValueError(
                    f"{llm_provider}: model_name is not set, please set it in the config.toml file."
                )

            response = trace_sdk_call(
                llm_provider, base_url, litellm.completion,
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                drop_params=True,
            )

            if not response:
                raise ValueError(f"[{llm_provider}] returned empty response")
            if not getattr(response, "choices", None):
                raise ValueError(f"[{llm_provider}] returned empty response")

            return _extract_chat_completion_text(response, llm_provider)

        if adapter == "azure":
            # The Azure OpenAI SDK builds its own request URL from `azure_endpoint`
            # and `api_version`, so it can't reuse the regular OpenAI-compatible
            # `base_url` setup below. The request is completed and returned inside
            # the Azure branch, so the client isn't overwritten by the later
            # fallback, which would let the user's Azure credentials pass
            # validation without actually being used for the request.
            logger.info(f"requesting azure chat completion, model: {model_name}")
            client = sdk_client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=base_url,
                **_sdk_transport_options(request_timeout, max_retries),
            )
            response = trace_sdk_call(
                llm_provider, base_url, client.chat.completions.create,
                model=model_name, messages=[{"role": "user", "content": prompt}]
            )
            if response:
                if isinstance(response, ChatCompletion):
                    return _extract_chat_completion_text(response, llm_provider)
                else:
                    raise Exception(
                        f'[{llm_provider}] returned an invalid response: "{response}", please check your network '
                        f"connection and try again."
                    )
            else:
                raise Exception(
                    f"[{llm_provider}] returned an empty response, please check your network connection and try again."
                )

        if adapter in {"openai_codex", "openai_chatgpt"}:
            if adapter == "openai_chatgpt":
                from app.services import chatgpt_oauth as subscription_provider
            else:
                from app.services import codex_oauth as subscription_provider

            timeout_seconds = coerce_subscription_timeout(
                extra_values.get("timeout"), provider.config_key("timeout")
            )
            if request_timeout is not None:
                timeout_seconds = min(timeout_seconds, request_timeout)
            return _normalize_text_response(
                subscription_provider.generate_text(prompt, model_name, timeout_seconds),
                llm_provider,
            )

        if adapter == "kimi_code":
            # Kimi subscriptions (the Kimi Code benefit of Plus+) don't issue
            # pay-as-you-go API keys; authentication uses the OAuth device flow: the
            # WebUI guides the user to confirm with one click in the browser and the
            # refresh token is stored locally. The access token expires after 15
            # minutes and kimi_code_oauth renews it transparently. Requests go to the
            # official OpenAI-compatible endpoint, with a quota separate from the
            # pay-as-you-go API.
            from app.services import kimi_code_oauth

            try:
                timeout_seconds = kimi_code_oauth.coerce_timeout(
                    extra_values.get("timeout")
                )
            except ValueError as timeout_error:
                raise ValueError(f"{llm_provider}: {timeout_error}") from None

            access_token = kimi_code_oauth.get_valid_access_token()
            # The credential decides the authorized region: a token is only valid in
            # the region that issued it. If the user switches API Platform after
            # authorizing, sending requests by the UI's region would hit the Global
            # endpoint with a China-issued token (always a 401), so the request URL
            # follows the token's issuing region first.
            authorized_region = kimi_code_oauth.authorized_region()
            if authorized_region:
                request_base_url = kimi_code_oauth.api_base_url(authorized_region)
                if base_url and authorized_region != kimi_code_oauth.resolve_region(
                    base_url
                ):
                    logger.warning(
                        f"kimi_code: API Platform selection differs from the "
                        f"authorized region; using '{authorized_region}' to match "
                        "the issued token"
                    )
            else:
                request_base_url = base_url or kimi_code_oauth.api_base_url(
                    kimi_code_oauth.resolve_region(base_url)
                )
            # An empty model name defaults to kimi-for-coding, the dedicated coding
            # model included in the subscription, so a hardcoded general model id
            # can't go stale as the benefits change.
            request_model = model_name or "kimi-for-coding"
            logger.info(f"requesting kimi code chat completion, model: {request_model}")
            # In a connection test, the provider's own generous timeout is tightened
            # to fit the test budget.
            effective_timeout = timeout_seconds
            if request_timeout is not None:
                effective_timeout = min(effective_timeout, request_timeout)
            client = sdk_client = OpenAI(
                api_key=access_token,
                base_url=request_base_url,
                timeout=effective_timeout,
                # The server's anti-scraping pipeline requires the same device
                # identity headers as the CLI.
                default_headers=kimi_code_oauth.api_headers(),
                **_sdk_transport_options(None, max_retries),
            )
            response = trace_sdk_call(
                llm_provider, base_url, client.chat.completions.create,
                model=request_model, messages=[{"role": "user", "content": prompt}]
            )
            if response and isinstance(response, ChatCompletion):
                return _extract_chat_completion_text(response, llm_provider)
            raise Exception(
                f'[{llm_provider}] returned an invalid response: "{response}"'
            )

        if adapter == "modelscope":
            content = ""
            client = sdk_client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                **_sdk_transport_options(request_timeout, max_retries),
            )
            response = sdk_stream = trace_sdk_call(
                llm_provider, base_url, client.chat.completions.create,
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                extra_body={"enable_thinking": False},
                stream=True,
            )
            if response:
                for chunk in response:
                    if not chunk.choices:
                        continue
                    _reject_truncated_response(
                        getattr(chunk.choices[0], "finish_reason", None), llm_provider
                    )
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        content += delta.content

                if not content.strip():
                    raise ValueError("Empty content in stream response")

                return _normalize_text_response(content, llm_provider)
            else:
                raise Exception(f"[{llm_provider}] returned an empty response")

        client = sdk_client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            **_sdk_transport_options(request_timeout, max_retries),
        )

        if adapter == "openai_responses":
            # APIXO's GPT models only support Responses; an incomplete response may
            # carry partial text, so the completion status must be checked first to
            # avoid handing truncated copy to narration and footage generation.
            response = trace_sdk_call(
                llm_provider, base_url, client.responses.create,
                model=model_name, input=prompt,
            )
            if getattr(response, "status", None) != "completed":
                raise ValueError(
                    f"[{llm_provider}] response did not complete "
                    f"(status={getattr(response, 'status', None)})"
                )
            return _normalize_text_response(
                getattr(response, "output_text", None), llm_provider
            )

        response = trace_sdk_call(
            llm_provider, base_url, client.chat.completions.create,
            model=model_name, messages=[{"role": "user", "content": prompt}]
        )
        if response:
            if isinstance(response, ChatCompletion):
                return _extract_chat_completion_text(response, llm_provider)
            else:
                raise Exception(
                    f'[{llm_provider}] returned an invalid response: "{response}", please check your network '
                    f"connection and try again."
                )
        else:
            raise Exception(
                f"[{llm_provider}] returned an empty response, please check your network connection and try again."
            )

    except Exception as e:
        return f"Error: {_sanitize_error_message(e)}"

    finally:
        for resource in (sdk_stream, sdk_client):
            close = getattr(resource, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as cleanup_error:
                    logger.warning(
                        f"could not close LLM transport: {type(cleanup_error).__name__}"
                    )


def test_connection() -> tuple[bool, str, float]:
    """
    Send one minimal request with the current provider config to verify that the
    real generation pipeline works.

    The connection test reuses `_generate_response()` directly, so it covers the
    API key, base URL, model name and provider-specific fields, but it doesn't go
    through the script generation retry logic and never sends the user's video
    subject or script. The request uses a short bounded timeout with SDK automatic
    retries disabled: when the endpoint is unreachable (proxy, firewall or DNS
    failure) it fails fast with troubleshooting hints, instead of hanging for
    minutes and leaving only "Request timed out." (issue #1642). Returns the
    success status, the error message and the request duration, in that order.
    """
    started_at = perf_counter()
    response = _generate_response(
        prompt="Reply with exactly: OK",
        request_timeout=LLM_CONNECTION_TEST_TIMEOUT_SECONDS,
        max_retries=LLM_CONNECTION_TEST_MAX_RETRIES,
    )
    elapsed = perf_counter() - started_at

    if not response:
        error_message = "LLM returned an empty response"
        logger.warning(f"llm connection test failed: {error_message}")
        return False, error_message, elapsed

    if response.startswith("Error:"):
        error_message = _explain_connection_test_failure(
            response.removeprefix("Error:").strip()
        )
        logger.warning(f"llm connection test failed: {error_message}")
        return False, error_message, elapsed

    logger.info(f"llm connection test succeeded, elapsed: {elapsed:.2f}s")
    return True, "", elapsed


def _limit_script_text(text: str | None, max_length: int, field_name: str) -> str:
    value = (text or "").strip()
    if len(value) <= max_length:
        return value

    # The API layer already validates length with Pydantic; this extra safeguard
    # keeps the WebUI or internal services that call generate_script directly from
    # sending an overly long prompt to the model, avoiding runaway token costs and
    # failed requests.
    logger.warning(
        f"{field_name} is too long and will be truncated to {max_length} characters."
    )
    return value[:max_length]


def _normalize_script_paragraph_number(paragraph_number: int | None) -> int:
    try:
        value = int(paragraph_number or MIN_SCRIPT_PARAGRAPH_NUMBER)
    except (TypeError, ValueError):
        value = MIN_SCRIPT_PARAGRAPH_NUMBER

    if value < MIN_SCRIPT_PARAGRAPH_NUMBER or value > MAX_SCRIPT_PARAGRAPH_NUMBER:
        # The WebUI and API both limit the range; this safeguard covers internal
        # calls, so an invalid value can't inflate LLM generation cost or produce
        # an empty result.
        logger.warning(
            f"script paragraph_number is out of range and will be clamped: {value}"
        )
        return max(MIN_SCRIPT_PARAGRAPH_NUMBER, min(value, MAX_SCRIPT_PARAGRAPH_NUMBER))

    return value


def build_script_prompt(
    video_subject: str,
    language: str = "",
    paragraph_number: int = 1,
    video_script_prompt: str = "",
    custom_system_prompt: str = "",
) -> str:
    paragraph_number = _normalize_script_paragraph_number(paragraph_number)
    video_script_prompt = _limit_script_text(
        video_script_prompt, MAX_SCRIPT_PROMPT_LENGTH, "video_script_prompt"
    )
    custom_system_prompt = _limit_script_text(
        custom_system_prompt, MAX_SCRIPT_SYSTEM_PROMPT_LENGTH, "custom_system_prompt"
    )

    # Build the "script generation rules" and the "runtime context" separately.
    # That way, even if advanced users override the default system prompt, the
    # parameters every generation must include (video subject, language, number of
    # paragraphs) are never left out.
    prompt = custom_system_prompt or DEFAULT_SCRIPT_SYSTEM_PROMPT
    prompt += f"""

# Initialization:
- video subject: {video_subject}
- number of paragraphs: {paragraph_number}
""".rstrip()
    if language:
        prompt += f"\n- language: {language}"
    if video_script_prompt:
        prompt += f"""

# Additional User Requirements:
{video_script_prompt}
""".rstrip()

    return prompt


def _clean_script_response(response: str) -> str:
    """Strip markdown, stage directions and link targets from generated narration."""
    # Clean the script
    # Remove emphasis and heading markers without changing inline names
    # or musical notes such as C#, F# and G#.
    response = response.replace("*", "")
    response = re.sub(
        r"(?m)^[ \t]{0,3}#{1,6}[ \t]+(.*?)[ \t]*$",
        lambda match: re.sub(r"[ \t]+#+[ \t]*$", "", match.group(1)),
        response,
    )

    # Link labels are narration; discard destinations before stripping
    # bracketed stage directions. Common parenthesized URL components fit.
    response = re.sub(
        r"\[([^\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)",
        lambda match: match.group(1),
        response,
    )

    # Remove markdown syntax.  Use non-greedy .*? so each bracket/paren
    # group is removed independently; the greedy form would eat all text
    # between the first opener and the last closer on the same line.
    response = re.sub(r"\[.*?\]", "", response)
    response = re.sub(r"\(.*?\)", "", response)

    # Split the script into paragraphs
    paragraphs = response.split("\n\n")

    # Join the selected paragraphs into a single string
    return "\n\n".join(paragraphs)


def generate_script(
    video_subject: str,
    language: str = "",
    paragraph_number: int = 1,
    video_script_prompt: str = "",
    custom_system_prompt: str = "",
    app_config=None,
) -> str:
    paragraph_number = _normalize_script_paragraph_number(paragraph_number)
    video_script_prompt = _limit_script_text(
        video_script_prompt, MAX_SCRIPT_PROMPT_LENGTH, "video_script_prompt"
    )
    custom_system_prompt = _limit_script_text(
        custom_system_prompt, MAX_SCRIPT_SYSTEM_PROMPT_LENGTH, "custom_system_prompt"
    )
    prompt = build_script_prompt(
        video_subject=video_subject,
        language=language,
        paragraph_number=paragraph_number,
        video_script_prompt=video_script_prompt,
        custom_system_prompt=custom_system_prompt,
    )
    final_script = ""
    logger.info(
        "generating video script: "
        f"subject={video_subject}, paragraph_number={paragraph_number}, "
        f"has_custom_prompt={bool(video_script_prompt.strip())}, "
        f"has_custom_system_prompt={bool(custom_system_prompt.strip())}"
    )

    for i in range(_max_retries):
        try:
            if app_config is None:
                response = _generate_response(prompt=prompt)
            else:
                response = _generate_response(prompt=prompt, app_config=app_config)
            if isinstance(response, str) and response.startswith("Error: "):
                # _generate_response returns provider failures as text. Passing
                # that text through would make the task treat it as narration.
                raise ValueError(response)
            if response:
                candidate = _clean_script_response(_strip_code_fence(response)).strip()
            else:
                logging.error("gpt returned an empty response")
                candidate = ""

            if candidate:
                final_script = candidate
                break
        except Exception as e:
            logger.error(f"failed to generate script: {e}")

        if i < _max_retries - 1:
            logger.warning(f"failed to generate video script, trying again... {i + 1}")
    if not final_script:
        logger.error("failed to generate video script after retries")
    else:
        logger.success(f"completed: \n{final_script}")
    return final_script.strip()


# ---------------------------------------------------------------------------
# YouTube videos: long scripts written section by section
# ---------------------------------------------------------------------------

# Average narration speed used to size a long script (spoken English and Indian
# languages both land around 130-150 words per minute in TTS voices).
NARRATION_WORDS_PER_MINUTE = 140
YOUTUBE_MIN_SECTIONS = 3
YOUTUBE_MAX_SECTIONS = 15
YOUTUBE_TITLE_MAX_LENGTH = 100
YOUTUBE_DESCRIPTION_MAX_LENGTH = 4500
YOUTUBE_TAGS_MAX_TOTAL_LENGTH = 450


def youtube_section_count(target_minutes: int) -> int:
    """About one section (chapter) per minute, within YouTube-friendly bounds."""
    return max(YOUTUBE_MIN_SECTIONS, min(YOUTUBE_MAX_SECTIONS, round(target_minutes)))


def build_outline_prompt(
    video_subject: str,
    language: str,
    section_count: int,
    target_minutes: int,
    video_script_prompt: str = "",
) -> str:
    prompt = f"""
# Role: YouTube Video Planner
## Task:
Plan a {target_minutes}-minute narrated YouTube video about the subject below as
exactly {section_count} sections, in viewing order: a short hook/introduction first
and a conclusion last.
## Output:
Return only a JSON array of {section_count} short section titles (2-6 words each),
for example ["Why It Matters", "How It Works", "What Comes Next"]. Write the titles
in the language of the video. No numbering, no extra text.

# Initialization:
- video subject: {video_subject}
""".strip()
    if language:
        prompt += f"\n- language: {language}"
    if video_script_prompt:
        prompt += f"\n\n# Additional User Requirements:\n{video_script_prompt}"
    return prompt


def build_section_prompt(
    video_subject: str,
    language: str,
    titles: list[str],
    index: int,
    words: int,
    previous_text: str = "",
    video_script_prompt: str = "",
    custom_system_prompt: str = "",
) -> str:
    outline = "\n".join(f"{n + 1}. {title}" for n, title in enumerate(titles))
    position = (
        "This is the opening section: start with a strong hook."
        if index == 0
        else "This is the final section: wrap up and end naturally."
        if index == len(titles) - 1
        else "Continue naturally from the previous section; do not re-introduce the video."
    )
    prompt = (custom_system_prompt or DEFAULT_SCRIPT_SYSTEM_PROMPT) + f"""

# Initialization:
- video subject: {video_subject}
- full video outline:
{outline}
- write only section {index + 1}: {titles[index]}
- length: about {words} words of narration, in 2-4 paragraphs
- {position}
- do not say the section title or number aloud
""".rstrip()
    if language:
        prompt += f"\n- language: {language}"
    if previous_text:
        prompt += f"\n\n# End of the previous section (for continuity only, do not repeat):\n{previous_text[-600:]}"
    if video_script_prompt:
        prompt += f"\n\n# Additional User Requirements:\n{video_script_prompt}"
    return prompt


def _llm_text(prompt: str, app_config=None) -> str:
    """One generation; provider failures come back as text, so turn them into errors."""
    response = (
        _generate_response(prompt=prompt)
        if app_config is None
        else _generate_response(prompt=prompt, app_config=app_config)
    )
    if isinstance(response, str) and response.startswith("Error: "):
        raise ValueError(response)
    return response or ""


def _generate_outline(
    video_subject, language, section_count, target_minutes, video_script_prompt, app_config
) -> list[str]:
    prompt = build_outline_prompt(
        video_subject, language, section_count, target_minutes, video_script_prompt
    )
    for attempt in range(_max_retries):
        try:
            with _json_answer():
                response = _llm_text(prompt, app_config)
            text = _strip_code_fence(response)
            try:
                titles = json.loads(text)
            except json.JSONDecodeError:
                titles = _extract_embedded_json(text, "[")
            titles = [
                _clamp_text(str(title).strip().strip("#*").strip(), 80)
                for title in titles
                if isinstance(title, (str, int, float)) and str(title).strip()
            ]
            if len(titles) >= YOUTUBE_MIN_SECTIONS:
                return titles[:YOUTUBE_MAX_SECTIONS]
            logger.warning(f"outline has too few sections: {titles}")
        except Exception as exc:
            logger.error(f"failed to generate video outline: {exc}")
        if attempt < _max_retries - 1:
            logger.warning(f"failed to generate video outline, trying again... {attempt + 1}")
    return []


def generate_long_script(
    video_subject: str,
    language: str = "",
    target_minutes: int = 5,
    video_script_prompt: str = "",
    custom_system_prompt: str = "",
    app_config=None,
) -> tuple[str, list[dict]]:
    """
    Write a long YouTube script as an outline plus one generation per section.

    A single request for a 10-minute script tends to come back far too short or cut
    off, so the outline is generated first and every section is written on its
    own, with the end of the previous section as context for continuity. Returns
    the full script (sections separated by blank lines) and the sections as
    ``{"title", "text"}`` dicts, or ``("", [])`` when generation fails.
    """
    target_minutes = int(max(1, target_minutes or 1))
    video_script_prompt = _limit_script_text(
        video_script_prompt, MAX_SCRIPT_PROMPT_LENGTH, "video_script_prompt"
    )
    custom_system_prompt = _limit_script_text(
        custom_system_prompt, MAX_SCRIPT_SYSTEM_PROMPT_LENGTH, "custom_system_prompt"
    )
    section_count = youtube_section_count(target_minutes)
    logger.info(
        f"generating long video script: subject={video_subject}, "
        f"target_minutes={target_minutes}, sections={section_count}"
    )
    titles = _generate_outline(
        video_subject, language, section_count, target_minutes, video_script_prompt, app_config
    )
    if not titles:
        logger.error("failed to generate the video outline")
        return "", []
    words = max(60, round(target_minutes * NARRATION_WORDS_PER_MINUTE / len(titles)))
    sections: list[dict] = []
    for index, title in enumerate(titles):
        prompt = build_section_prompt(
            video_subject,
            language,
            titles,
            index,
            words,
            previous_text=sections[-1]["text"] if sections else "",
            video_script_prompt=video_script_prompt,
            custom_system_prompt=custom_system_prompt,
        )
        text = ""
        for attempt in range(_max_retries):
            try:
                text = _clean_script_response(_strip_code_fence(_llm_text(prompt, app_config))).strip()
            except Exception as exc:
                logger.error(f"failed to generate section {index + 1}: {exc}")
                text = ""
            if text:
                break
            if attempt < _max_retries - 1:
                logger.warning(f"failed to generate section {index + 1}, trying again... {attempt + 1}")
        if not text:
            logger.error(f"failed to generate section {index + 1}: {title}")
            return "", []
        sections.append({"title": title, "text": text})
        logger.info(f"section {index + 1}/{len(titles)} ready: {title}")
    script = "\n\n".join(section["text"] for section in sections)
    logger.success(f"completed long script: {len(script.split())} words, {len(sections)} sections")
    return script, sections


def sections_from_script(script: str) -> list[dict]:
    """
    Split a user-written script into sections for chapters: one per paragraph,
    titled with the paragraph's first words.
    """
    sections = []
    for paragraph in re.split(r"\n\s*\n", script or ""):
        text = paragraph.strip()
        if not text:
            continue
        # The first sentence makes a natural chapter title; long ones are shortened.
        first_sentence = re.split(r"(?<=[.!?\u0964])\s+", re.sub(r"\s+", " ", text), maxsplit=1)[0]
        words = first_sentence.split(" ")
        title = " ".join(words[:6]).rstrip(",.;:!?\u0964") + ("..." if len(words) > 6 else "")
        sections.append({"title": title, "text": text})
    return sections


def build_youtube_metadata_prompt(video_subject: str, video_script: str, language: str = "") -> str:
    script = _limit_script_text(video_script, 6000, "video_script")
    prompt = f"""
# Role: YouTube SEO Writer
Write YouTube metadata for the narrated video below.
Return only JSON: {{"title": "...", "description": "...", "tags": ["...", "..."]}}
- title: at most {YOUTUBE_TITLE_MAX_LENGTH} characters, specific and click-worthy, no clickbait lies
- description: 2-4 short paragraphs summarising what viewers will learn; no hashtags,
  no links, no timestamps (chapters are added separately)
- tags: 8-15 search keywords or short phrases
- write everything in the language of the video

# Video subject:
{video_subject}

# Narration:
{script}
""".strip()
    if language:
        prompt += f"\n\n# Language: {language}"
    return prompt


def _normalize_youtube_tags(raw) -> list[str]:
    if isinstance(raw, str):
        raw = re.split(r"[,\n]", raw)
    tags, total = [], 0
    for tag in raw or []:
        tag = re.sub(r"\s+", " ", str(tag)).strip().lstrip("#").strip()
        if not tag or tag.lower() in (t.lower() for t in tags):
            continue
        tag = tag[:60]
        if total + len(tag) > YOUTUBE_TAGS_MAX_TOTAL_LENGTH:
            break
        tags.append(tag)
        total += len(tag)
    return tags


def generate_youtube_metadata(
    video_subject: str,
    video_script: str,
    language: str = "",
    chapters_text: str = "",
    app_config=None,
) -> dict:
    """
    Title, description and tags for a regular YouTube upload.

    Never raises: when the model fails, a plain fallback built from the subject and
    the script is returned so a finished video is never lost over metadata.
    The chapter list, when given, is appended to the description.
    """
    title, description, tags = "", "", []
    prompt = build_youtube_metadata_prompt(video_subject, video_script, language)
    for attempt in range(_max_retries):
        try:
            with _json_answer():
                response = _llm_text(prompt, app_config)
            text = _strip_code_fence(response)
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = _extract_embedded_json(text, "{")
            if isinstance(data, dict) and str(data.get("title") or "").strip():
                title = str(data.get("title")).strip()
                description = str(data.get("description") or "").strip()
                tags = _normalize_youtube_tags(data.get("tags"))
                break
        except Exception as exc:
            logger.error(f"failed to generate YouTube metadata: {exc}")
        if attempt < _max_retries - 1:
            logger.warning(f"failed to generate YouTube metadata, trying again... {attempt + 1}")
    if not title:
        title = (video_subject or _first_social_title_sentence(video_script) or "Video").strip()
    if not description:
        sentences = re.split(r"(?<=[.!?\u0964])\s+", (video_script or "").strip())
        description = " ".join(sentences[:3]).strip()
    title = _clamp_text(title, YOUTUBE_TITLE_MAX_LENGTH)
    if chapters_text:
        description = f"{description}\n\nChapters:\n{chapters_text}".strip()
    description = _clamp_text(description, YOUTUBE_DESCRIPTION_MAX_LENGTH)
    return {"title": title, "description": description, "tags": tags}


def _strip_code_fence(text: str) -> str:
    """Strip a surrounding markdown code fence from an LLM response.

    Non-OpenAI providers (Gemini and others) frequently wrap JSON output in a
    ```json … ``` fence even when asked to return raw JSON. Removing it lets the
    first json.loads() succeed instead of falling through to the regex recovery
    path (and spuriously logging a warning). Mirrors the DOTALL handling already
    used in _parse_social_metadata().
    """
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _extract_embedded_json(text: str, opening: str):
    """Decode one complete JSON value without absorbing later prose/examples."""
    decoder = json.JSONDecoder()
    for index, character in enumerate(text or ""):
        if character != opening:
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        return value
    raise ValueError("response contains no complete JSON value")


def generate_terms(
    video_subject: str,
    video_script: str,
    amount: int = 5,
    match_script_order: bool = False,
    app_config=None,
) -> List[str]:
    video_script = utils.remove_pause_tags(video_script or "").strip()
    if match_script_order:
        goal = (
            f"Generate {amount} chronological stock-video search terms that follow "
            "the order of topics in the video script."
        )
        ordering_rule = (
            "6. keep the terms in the same order as the script narration; "
            "earlier terms must describe earlier visual moments."
        )
        # In ordered-keyword mode the number of examples must match amount, so the
        # model isn't misled by a fixed set of 4 examples into returning only a few
        # keywords for a long script, which would hurt footage coverage.
        example_terms = [
            "opening visual topic",
            *[f"script visual topic {index}" for index in range(2, max(amount, 1))],
            "final visual topic",
        ]
        output_example = json.dumps(example_terms[:amount], ensure_ascii=False)
    else:
        goal = (
            f"Generate {amount} search terms for stock videos, depending on the "
            "subject of a video."
        )
        ordering_rule = ""
        output_example = (
            '["search term 1", "search term 2", "search term 3",'
            '"search term 4", "search term 5"]'
        )

    term_rule = (
        "each search term should consist of 1-3 words, "
        "always add the main subject of the video."
    )
    language_rule = "reply with english search terms only."
    language_reminder = (
        "Please note that you must use English for generating video search terms; "
        "other languages are not accepted."
    )

    prompt = f"""
# Role: Video Search Terms Generator

## Goals:
{goal}

## Constrains:
1. the search terms are to be returned as a json-array of strings.
2. {term_rule}
3. you must only return the json-array of strings. you must not return anything else. you must not return the script.
4. the search terms must be related to the subject of the video.
5. {language_rule}
{ordering_rule}

## Output Example:
{output_example}

## Context:
### Video Subject
{video_subject}

### Video Script
{video_script}

{language_reminder}
""".strip()

    logger.info(f"subject: {video_subject}, match_script_order: {match_script_order}")

    search_terms = []
    response = ""
    for i in range(_max_retries):
        search_terms = []
        try:
            with _json_answer():
                if app_config is None:
                    response = _generate_response(prompt)
                else:
                    response = _generate_response(prompt, app_config=app_config)
            if response.startswith("Error: "):
                # The public return type of generate_terms is List[str]. If the
                # provider's error text were returned as-is, downstream code that
                # only checks for empty values would take the non-empty string as
                # success, and the footage download loop would iterate over the
                # error text character by character, making pointless external
                # requests. Return an empty list instead so the task orchestration
                # layer stops the task right where the real failure happened.
                logger.error(f"failed to generate video terms: {response}")
                return []
            search_terms = json.loads(_strip_code_fence(response))
        except Exception as e:
            logger.warning(f"failed to generate video terms: {str(e)}")
            if response:
                try:
                    search_terms = _extract_embedded_json(response, "[")
                except ValueError as e:
                    logger.warning(f"failed to generate video terms: {str(e)}")

        # Apply the same contract to direct JSON and prose-wrapped recovery.
        # Otherwise a nonempty array of numbers or objects reaches material search.
        if not isinstance(search_terms, list) or not all(
            isinstance(term, str) for term in search_terms
        ):
            logger.error("response is not a list of strings.")
            search_terms = []

        # The model may ignore the requested count or return blank strings.
        # Enforce the prompt contract before material providers are contacted;
        # repeated topics remain meaningful in chronological mode.
        search_terms = [term.strip() for term in search_terms if term.strip()][:amount]
        if search_terms:
            break
        if i < _max_retries - 1:
            logger.warning(f"failed to generate video terms, trying again... {i + 1}")

    logger.success(f"completed: \n{search_terms}")
    return search_terms


# =============================================================================
# Social publishing metadata
#
# Generate the title, caption and hashtags commonly used when publishing to
# short-video platforms, based on the video subject and script. This feature only
# reuses the existing LLM providers, connects to no external publishing service, and
# doesn't affect the main video generation pipeline.
# =============================================================================

# Platforms prefer different caption lengths and hashtag counts. Conservative limits
# are used so callers don't have to trim again after the model returns overly long
# content.
SOCIAL_PLATFORMS = {
    "tiktok": {"title_max": 100, "caption_max": 2200, "hashtag_count": 5},
    "youtube_shorts": {"title_max": 100, "caption_max": 5000, "hashtag_count": 3},
    "instagram_reels": {"title_max": 125, "caption_max": 2200, "hashtag_count": 8},
    "facebook_reels": {"title_max": 125, "caption_max": 2200, "hashtag_count": 5},
}
DEFAULT_SOCIAL_PLATFORM = "tiktok"
DEFAULT_SOCIAL_LANGUAGE = "auto"
MAX_SOCIAL_SUBJECT_LENGTH = 500
MAX_SOCIAL_SCRIPT_LENGTH = 8000
MAX_SOCIAL_LANGUAGE_LENGTH = 64

SOCIAL_PLATFORM_LABELS = {
    "tiktok": "TikTok",
    "youtube_shorts": "YouTube Shorts",
    "instagram_reels": "Instagram Reels",
    "facebook_reels": "Facebook Reels",
}

# Generic fallback tags for when the LLM is unavailable. They are deliberately not
# tied to any country or language, so the API returns a usable structure for
# English, Hindi, Vietnamese and other cases.
DEFAULT_SOCIAL_HASHTAGS = [
    "#shorts",
    "#viral",
    "#trending",
    "#fyp",
    "#video",
    "#reels",
    "#creator",
    "#content",
]


def _resolve_social_platform(platform: str | None) -> str:
    value = (platform or "").strip().lower()
    return value if value in SOCIAL_PLATFORMS else DEFAULT_SOCIAL_PLATFORM


def _normalize_social_language(language: str | None) -> str:
    value = (language or DEFAULT_SOCIAL_LANGUAGE).strip()
    if len(value) > MAX_SOCIAL_LANGUAGE_LENGTH:
        logger.warning(
            "social metadata language is too long and will be truncated to "
            f"{MAX_SOCIAL_LANGUAGE_LENGTH} characters."
        )
        value = value[:MAX_SOCIAL_LANGUAGE_LENGTH]
    return value or DEFAULT_SOCIAL_LANGUAGE


def _limit_social_text(text: str | None, max_length: int, field_name: str) -> str:
    value = (text or "").strip()
    if len(value) <= max_length:
        return value

    # The API layer limits the length; this extra safeguard keeps internal calls,
    # or future direct calls from the WebUI, from sending overly long content to the
    # model and running up token costs.
    logger.warning(
        f"{field_name} is too long and will be truncated to {max_length} characters."
    )
    return value[:max_length]


def _social_language_instruction(language: str | None) -> str:
    language = _normalize_social_language(language)
    if language.lower() == DEFAULT_SOCIAL_LANGUAGE:
        return (
            "Use the same language as the video subject and script. If the subject "
            "and script use different languages, prefer the script language."
        )

    return f'Write "title" and "caption" in this language: {language}.'


def _clamp_text(text, max_length: int) -> str:
    value = ("" if text is None else str(text)).strip()
    if max_length and len(value) > max_length:
        return value[:max_length].rstrip()
    return value


def _normalize_hashtags(raw, count: int) -> List[str]:
    """
    Normalize the hashtags returned by the LLM into `#tag` format.

    The LLM may return a string, an array, phrases with spaces, duplicate tags or
    content with punctuation. Cleaning it in one place keeps the API response
    structure stable and avoids empty tags, duplicate tags or hashtags in unusual
    formats when publishing to a platform.
    """
    if isinstance(raw, str):
        # Tags are separated by whitespace, commas or semicolons; # starts a new tag.
        candidates = re.split(r"[\s,;#]+", raw)
    elif isinstance(raw, (list, tuple)):
        # Each array item is treated as one complete tag, so "du lich" becomes
        # "#dulich" instead of being split into two tags.
        candidates = [str(entry) for entry in raw]
    else:
        candidates = []

    seen = set()
    result: List[str] = []
    for item in candidates:
        # Hindi, Thai and similar scripts rely on combining marks, so they can't
        # simply be removed as \w would. But a combining mark must attach to a
        # kept character; once an emoji is removed, its variation selector must be
        # dropped too, otherwise #☕️ leaves a tag of invisible characters only and
        # #coffee☕️ can't be deduplicated against #coffee. Digits themselves are
        # kept, so emoji presentation selectors and keycap combining marks also
        # have to be removed to make #1️⃣ match #1; other combining marks and
        # variation selectors are still kept under the attachment rule.
        characters = []
        can_attach_mark = False
        for character in item:
            if character in {"\ufe0e", "\ufe0f", "\u20e3"}:
                can_attach_mark = False
            elif character.isalnum() or character == "_":
                characters.append(character)
                can_attach_mark = True
            elif can_attach_mark and unicodedata.category(character).startswith("M"):
                characters.append(character)
            else:
                can_attach_mark = False
        tag = "".join(characters)
        if not tag:
            continue
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(f"#{tag}")
        if count and len(result) >= count:
            break
    return result


def build_social_metadata_prompt(
    video_subject: str,
    video_script: str = "",
    language: str = DEFAULT_SOCIAL_LANGUAGE,
    platform: str = DEFAULT_SOCIAL_PLATFORM,
) -> str:
    video_subject = _limit_social_text(
        video_subject, MAX_SOCIAL_SUBJECT_LENGTH, "video_subject"
    )
    video_script = _limit_social_text(
        video_script, MAX_SOCIAL_SCRIPT_LENGTH, "video_script"
    )
    platform = _resolve_social_platform(platform)
    spec = SOCIAL_PLATFORMS[platform]
    label = SOCIAL_PLATFORM_LABELS.get(platform, platform)
    language_instruction = _social_language_instruction(language)

    prompt = f"""
# Role: Short-Video Social Media Copywriter

## Goal
Write engaging publishing metadata for a short video that will be posted on {label}.

## Constraints
1. Respond ONLY with a single valid minified JSON object. No markdown, no code fences, no commentary.
2. The JSON must contain exactly these keys: "title", "caption", "hashtags".
3. "title": a catchy hook, at most {spec["title_max"]} characters.
4. "caption": an engaging description that ends with a call to action, at most {spec["caption_max"]} characters. Do not put hashtags inside the caption.
5. "hashtags": a JSON array of exactly {spec["hashtag_count"]} strings. Each must start with "#", contain no spaces, and be relevant to the topic and to {label}.
6. {language_instruction}

## Output Example
{{"title":"...","caption":"...","hashtags":["#example","#video"]}}

## Context
### Video Subject
{video_subject}

### Video Script
{video_script}
""".strip()
    return prompt


def _parse_social_metadata(response: str, platform: str) -> dict:
    spec = SOCIAL_PLATFORMS[_resolve_social_platform(platform)]

    data = None
    try:
        data = json.loads(_strip_code_fence(response))
    except Exception:
        # Some models wrap the JSON in explanatory text or a markdown fence.
        # API callers only need a stable structure, so try to extract the first
        # JSON object.
        data = _extract_embedded_json(response, "{")

    if not isinstance(data, dict):
        raise ValueError("social metadata response is not a JSON object")

    title = _clamp_text(data.get("title", ""), spec["title_max"])
    caption = _clamp_text(data.get("caption", ""), spec["caption_max"])
    hashtags = _normalize_hashtags(data.get("hashtags", []), spec["hashtag_count"])

    if not title and not caption:
        raise ValueError("social metadata response is missing both title and caption")

    return {"title": title, "caption": caption, "hashtags": hashtags}


# A period with a following space is not the end of the first sentence when
# it marks a numbered tip at the start of a line ("1. Save weekly."), closes a
# dotted abbreviation ("U.S. policy", "10:30 a.m."), or follows a short title
# ("No. 1", "Mr. Smith", "Fig. 3"). "My score is 42." and "option A." still end
# the sentence. "2.0" has no space after the dot and never reaches this check.
_SOCIAL_TITLE_ABBREVIATIONS = frozenset(
    {"no", "fig", "vol", "mr", "mrs", "ms", "dr", "st", "prof", "jr", "sr"}
)
_SOCIAL_TITLE_BREAK = re.compile(r"(?<=[.!?])\s+")
_SOCIAL_TITLE_TOKEN = re.compile(r"[A-Za-z]+$|[0-9]+$")


def _first_social_title_sentence(script: str) -> str:
    """Return the first sentence of a fallback title."""
    for match in _SOCIAL_TITLE_BREAK.finditer(script):
        punctuation = script[match.start() - 1]
        if punctuation != ".":
            return script[: match.start()]
        head = script[: match.start() - 1]
        token = _SOCIAL_TITLE_TOKEN.search(head)
        if token is None:
            return script[: match.start()]
        word = token.group()
        before = head[: token.start()].rstrip(" \t")
        if word.isdigit():
            is_marker = not before or before.endswith("\n")
        elif len(word) == 1:
            is_marker = before.endswith(".")
        else:
            is_marker = word.lower() in _SOCIAL_TITLE_ABBREVIATIONS
        if not is_marker:
            return script[: match.start()]
    return script


def _fallback_social_metadata(
    video_subject: str, video_script: str, platform: str
) -> dict:
    spec = SOCIAL_PLATFORMS[_resolve_social_platform(platform)]
    subject = (video_subject or "").strip()
    script = (video_script or "").strip()

    title = subject
    if not title and script:
        # A sentence end needs whitespace after it, so numbers such as 2.0
        # aren't split.
        title = _first_social_title_sentence(script)

    return {
        "title": _clamp_text(title, spec["title_max"]),
        "caption": _clamp_text(script or subject, spec["caption_max"]),
        "hashtags": _normalize_hashtags(DEFAULT_SOCIAL_HASHTAGS, spec["hashtag_count"]),
    }


def generate_social_metadata(
    video_subject: str,
    video_script: str = "",
    language: str = DEFAULT_SOCIAL_LANGUAGE,
    platform: str = DEFAULT_SOCIAL_PLATFORM,
) -> dict:
    """
    Generate publishing copy metadata for a short video.

    The return structure is always `{"title": str, "caption": str,
    "hashtags": List[str]}`. If the LLM is unavailable or returns a malformed
    result, it falls back to a generic heuristic result, so API callers always get
    a data structure they can display and edit before publishing.
    """
    platform = _resolve_social_platform(platform)
    language = _normalize_social_language(language)
    video_subject = _limit_social_text(
        video_subject, MAX_SOCIAL_SUBJECT_LENGTH, "video_subject"
    )
    video_script = _limit_social_text(
        video_script, MAX_SOCIAL_SCRIPT_LENGTH, "video_script"
    )
    prompt = build_social_metadata_prompt(
        video_subject=video_subject,
        video_script=video_script,
        language=language,
        platform=platform,
    )
    logger.info(f"generating social metadata: platform={platform}, language={language}")

    response = ""
    for i in range(_max_retries):
        try:
            with _json_answer():
                response = _generate_response(prompt)
            if isinstance(response, str) and response.startswith("Error: "):
                logger.error(f"failed to generate social metadata: {response}")
                break
            metadata = _parse_social_metadata(response, platform)
            logger.success(f"completed: \n{metadata}")
            return metadata
        except Exception as e:
            logger.warning(f"failed to parse social metadata: {str(e)}")

        if i < _max_retries - 1:
            logger.warning(
                f"failed to generate social metadata, trying again... {i + 1}"
            )

    logger.warning("falling back to heuristic social metadata")
    return _fallback_social_metadata(video_subject, video_script, platform)


if __name__ == "__main__":
    video_subject = "What is the meaning of life"
    script = generate_script(
        video_subject=video_subject, language="en-US", paragraph_number=1
    )
    print("######################")
    print(script)
    search_terms = generate_terms(
        video_subject=video_subject, video_script=script, amount=5
    )
    print("######################")
    print(search_terms)
