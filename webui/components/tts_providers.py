"""Settings helpers for individual TTS providers (Chatterbox, Kokoro, MiniMax,
ElevenLabs, VoxCPM)."""

import os
import time

import streamlit as st
from loguru import logger

from app.config import config
from app.services import voice

from webui.components.common import _credential_signature, _set_runtime_config, tr
from webui.components.constants import (
    DEFAULT_CHATTERBOX_BASE_URL,
    DEFAULT_CHATTERBOX_MODEL,
    DEFAULT_CHATTERBOX_VOICES,
    DEFAULT_KOKORO_BASE_URL,
    DEFAULT_KOKORO_MODEL,
    DEFAULT_KOKORO_VOICES,
)
from webui.components.widgets import stable_selectbox


def _parse_chatterbox_voices(voices):
    # Chatterbox is a self-hosted service and its voice list is entered manually by
    # the user in the WebUI. Accept both a TOML array and a comma-separated string
    # from the input box here, so the dropdown, the preview button and the later
    # generation flow don't end up inconsistent by using different formats.
    if isinstance(voices, str):
        return [v.strip() for v in voices.split(",") if v.strip()]
    return [str(v).strip() for v in voices or [] if str(v).strip()]


def _sync_chatterbox_config_from_session_state():
    # Streamlit buttons trigger a full-page rerun, and the Chatterbox config inputs
    # are rendered after the voice preview button. If the preview only read
    # config.chatterbox, it might miss the base_url/model/voices the user just typed
    # into the inputs. Syncing from session_state first ensures the button logic and
    # the input display logic use the same latest config.
    _set_runtime_config(
        "chatterbox",
        "base_url",
        (
            st.session_state.get(
                "chatterbox_base_url_input",
                config.chatterbox.get("base_url") or DEFAULT_CHATTERBOX_BASE_URL,
            )
            or ""
        ).strip(),
    )
    _set_runtime_config(
        "chatterbox",
        "api_key",
        st.session_state.get(
            "chatterbox_api_key_input", config.chatterbox.get("api_key", "")
        ),
    )
    _set_runtime_config(
        "chatterbox",
        "model_id",
        (
            st.session_state.get(
                "chatterbox_model_input",
                config.chatterbox.get("model_id") or DEFAULT_CHATTERBOX_MODEL,
            )
            or DEFAULT_CHATTERBOX_MODEL
        ).strip(),
    )
    _set_runtime_config(
        "chatterbox",
        "voices",
        _parse_chatterbox_voices(
            st.session_state.get(
                "chatterbox_voices_input",
                config.chatterbox.get("voices") or DEFAULT_CHATTERBOX_VOICES,
            )
        ),
    )


def _sync_kokoro_config_from_session_state():
    # The voice catalog is rendered before the settings inputs, so sync the browser
    # state first; this rerun then already uses the new endpoint and manually
    # configured voices, without the user having to touch a widget again.
    _set_runtime_config(
        "kokoro",
        "base_url",
        (
            st.session_state.get(
                "kokoro_base_url_input",
                config.kokoro.get("base_url") or DEFAULT_KOKORO_BASE_URL,
            )
            or ""
        ).strip(),
    )
    _set_runtime_config(
        "kokoro",
        "api_key",
        st.session_state.get(
            "kokoro_api_key_input", config.kokoro.get("api_key", "")
        ),
    )
    _set_runtime_config(
        "kokoro",
        "model_id",
        (
            st.session_state.get(
                "kokoro_model_input",
                config.kokoro.get("model_id") or DEFAULT_KOKORO_MODEL,
            )
            or DEFAULT_KOKORO_MODEL
        ).strip(),
    )
    _set_runtime_config(
        "kokoro",
        "voices",
        _parse_chatterbox_voices(
            st.session_state.get(
                "kokoro_voices_input",
                config.kokoro.get("voices") or DEFAULT_KOKORO_VOICES,
            )
        ),
    )


def _get_kokoro_voice_options(saved_voice_name: str) -> list[str]:
    """
    Cache the remote catalog briefly per session. When the service is unreachable,
    keep the last selection instead of treating the outage as a voice change.
    """
    if config.kokoro.get("voices"):
        return voice.get_kokoro_voices()

    # Keep only one cache entry, for the current service. Changing the endpoint or
    # credentials triggers an immediate re-query, and the cache never stores the
    # plaintext key. Other UI interactions within 30 seconds don't block again for
    # 5 seconds waiting on a service already known to be offline.
    signature = (
        (config.kokoro.get("base_url") or "").strip().rstrip("/"),
        _credential_signature(config.kokoro.get("api_key", "")),
    )
    catalog = st.session_state.get("kokoro_voice_catalog", {})
    if catalog.get("signature") != signature:
        catalog = {"signature": signature, "voices": [], "checked_at": None}
    now = time.monotonic()
    if catalog["checked_at"] is None or now - catalog["checked_at"] >= 30:
        fetched = voice.get_kokoro_voices(fallback=False)
        catalog.update(checked_at=now, available=bool(fetched))
        if fetched:
            catalog["voices"] = fetched
        st.session_state["kokoro_voice_catalog"] = catalog

    options = list(catalog["voices"])
    if not catalog["available"]:
        st.warning(tr("Kokoro Voices Unavailable"))
        # On first open there may be no cache, so keep the actual choice from the
        # config file. After the connection recovers, only a newly returned catalog
        # can prove that an old voice was really removed from the server.
        if voice.is_kokoro_voice(saved_voice_name) and saved_voice_name not in options:
            options.insert(0, saved_voice_name)
    return options or [f"kokoro:{voice.KOKORO_DEFAULT_VOICE}"]


def _sync_minimax_tts_api_key_input():
    """
    Sync the MiniMax TTS password widget and return the currently active key.

    When the TTS-specific key is empty, the MiniMax LLM key may be reused. The shared
    key is only used for the current widget and requests and is not copied into
    [minimax_tts] automatically, to avoid maintaining the same credential twice in
    the config file.
    """
    widget_key = "minimax_tts_api_key_input"
    configured_key = str(config.minimax_tts.get("api_key", "") or "").strip()
    shared_key = str(
        config.app.get("minimax_api_key", "") or os.getenv("MINIMAX_API_KEY", "") or ""
    ).strip()
    effective_key = configured_key or shared_key
    had_widget_state = widget_key in st.session_state
    entered_key = str(st.session_state.get(widget_key, "") or "").strip()

    if not entered_key and effective_key:
        # A browser reconnect may replay an empty password state. Restore the
        # configured credential so the empty value doesn't overwrite the config, and
        # so the preview request in this rerun can use the active key directly.
        st.session_state[widget_key] = effective_key
        entered_key = effective_key
        if had_widget_state:
            logger.debug("restored MiniMax TTS API key after empty session replay")
    elif not had_widget_state:
        st.session_state[widget_key] = effective_key
        entered_key = effective_key

    if entered_key and entered_key != effective_key:
        _set_runtime_config("minimax_tts", "api_key", entered_key)

    return entered_key


def _get_cached_minimax_voices(api_key: str, endpoint: str) -> list[dict[str, str]]:
    """Read this session's MiniMax voice query results by endpoint and key digest."""
    cache = st.session_state.get("minimax_tts_voice_catalog_cache", {})
    cache_key = f"{endpoint}|{_credential_signature(api_key)}"
    cached_voices = cache.get(cache_key, [])
    return cached_voices if isinstance(cached_voices, list) else []


def _cache_minimax_voices(
    api_key: str,
    endpoint: str,
    voices: list[dict[str, str]],
):
    """
    Cache voices fetched on request, so ordinary widget reruns don't query MiniMax
    again.
    """
    cache = st.session_state.setdefault("minimax_tts_voice_catalog_cache", {})
    cache_key = f"{endpoint}|{_credential_signature(api_key)}"
    cache[cache_key] = voices


def _render_minimax_tts_settings() -> tuple[list[str], dict[str, str]]:
    """
    Render the MiniMax TTS config and return the options and labels used by the
    shared voice selector.
    """
    effective_api_key = _sync_minimax_tts_api_key_input()
    effective_api_key = st.text_input(
        tr("MiniMax TTS API Key"),
        type="password",
        key="minimax_tts_api_key_input",
    ).strip()

    dedicated_key = str(config.minimax_tts.get("api_key", "") or "").strip()
    minimax_tts_endpoints = [voice.MINIMAX_TTS_GLOBAL_URL, voice.MINIMAX_TTS_CN_URL]
    effective_endpoint = voice.get_minimax_tts_endpoint()
    if effective_endpoint not in minimax_tts_endpoints:
        effective_endpoint = voice.MINIMAX_TTS_GLOBAL_URL
    minimax_tts_base_url = stable_selectbox(
        tr("MiniMax TTS Endpoint"),
        options=minimax_tts_endpoints,
        default_value=effective_endpoint,
        key="minimax_tts_endpoint_select",
        # When reusing the LLM key, the endpoint must follow the LLM's region, so the
        # UI doesn't allow choosing an address that wouldn't actually take effect;
        # once a separate TTS key is entered, the endpoint can be chosen on its own.
        disabled=not dedicated_key,
    )
    if dedicated_key:
        _set_runtime_config("minimax_tts", "base_url", minimax_tts_base_url)

    configured_model = config.minimax_tts.get(
        "model_id", voice.MINIMAX_TTS_DEFAULT_MODEL
    )
    if configured_model not in voice.MINIMAX_TTS_MODELS:
        configured_model = voice.MINIMAX_TTS_DEFAULT_MODEL
    minimax_tts_model = stable_selectbox(
        tr("MiniMax TTS Model"),
        options=list(voice.MINIMAX_TTS_MODELS),
        default_value=configured_model,
        key="minimax_tts_model_select",
    )
    _set_runtime_config("minimax_tts", "model_id", minimax_tts_model)

    if st.button(
        tr("Load MiniMax Voices"),
        key="load_minimax_voices_button",
        icon=":material/refresh:",
        use_container_width=True,
    ):
        try:
            available_voices = voice.get_minimax_voice_catalog(
                api_key=effective_api_key,
                endpoint=minimax_tts_base_url,
                voice_type="all",
            )
        except Exception as exc:
            # The exception must be shown to the user and logged here. Account region
            # mismatches, insufficient key permissions and network failures are all
            # common; silently returning an empty list would make users think the
            # account has no voices.
            logger.warning(f"load MiniMax voices failed: {exc}")
            st.error(tr("MiniMax Voices Load Failed").format(error=str(exc)))
        else:
            _cache_minimax_voices(
                effective_api_key,
                minimax_tts_base_url,
                available_voices,
            )
            st.success(tr("MiniMax Voices Loaded").format(count=len(available_voices)))

    available_voices = _get_cached_minimax_voices(
        effective_api_key,
        minimax_tts_base_url,
    )
    voice_labels = {
        f"minimax:{item['voice_id']}": (
            f"{item['voice_name']} ({item['voice_id']})"
            if item["voice_name"] != item["voice_id"]
            else item["voice_id"]
        )
        for item in available_voices
    }
    configured_voice_id = str(
        config.minimax_tts.get("voice_id", voice.MINIMAX_TTS_DEFAULT_VOICE)
        or voice.MINIMAX_TTS_DEFAULT_VOICE
    ).strip()
    configured_voice = f"minimax:{configured_voice_id}"
    # Keep the current Voice ID even when voices haven't been fetched yet, the API is
    # temporarily unavailable, or the config uses a cloned voice not in the list, so
    # the existing generation flow doesn't depend on the remote voice query result.
    voice_labels.setdefault(configured_voice, configured_voice_id)
    return list(voice_labels), voice_labels


def _sync_elevenlabs_api_key_input():
    """
    Sync the ElevenLabs password widget, persisted config and environment variable,
    and return the currently active key.

    When a browser tab reconnects to a restarted server, Streamlit may replay an
    empty password widget state. That empty value can't be reliably told apart from
    the user deliberately clearing it, so while the config file or environment
    variable still has a key, the active value is restored first; this keeps the
    empty state from overwriting the config and lets this rerun load voices right
    away. To remove the key completely, edit the config file or environment variable
    instead, which avoids misjudging reconnects.
    """
    widget_key = "elevenlabs_api_key_input"
    configured_key = str(config.elevenlabs.get("api_key", "") or "").strip()
    env_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    effective_key = configured_key or env_key
    had_widget_state = widget_key in st.session_state
    entered_key = str(st.session_state.get(widget_key, "") or "").strip()

    if not entered_key and effective_key:
        # An empty state after reconnecting must not overwrite valid credentials, and
        # it must be restored before the voice list is rendered; otherwise, even
        # though the config file wasn't cleared, the current page would still call
        # ElevenLabs with an empty key.
        st.session_state[widget_key] = effective_key
        entered_key = effective_key
        if had_widget_state:
            logger.debug("restored ElevenLabs API key after empty session replay")
    elif not had_widget_state:
        # Initialize before creating the widget, so passing both value and
        # session_state doesn't trigger Streamlit's default-value conflict warning;
        # with no key at all, initializing to empty is fine.
        st.session_state[widget_key] = entered_key

    if entered_key and entered_key != effective_key:
        # Only a new value actively entered by the user goes into config.toml. When
        # the environment variable is backfilled as the active value it isn't copied
        # to the file, so keys injected by containers or deployment platforms stay
        # only in the runtime environment.
        for cache_key in list(st.session_state.keys()):
            if str(cache_key).startswith("elevenlabs_voices_"):
                del st.session_state[cache_key]
        _set_runtime_config("elevenlabs", "api_key", entered_key)

    return entered_key


def _sync_voxcpm_api_key_input():
    """Restore the empty VoxCPM password state that Streamlit replays on reconnect."""
    widget_key = "voxcpm_api_key_input"
    configured_key = str(config.voxcpm.get("api_key", "") or "").strip()
    had_widget_state = widget_key in st.session_state
    entered_key = str(st.session_state.get(widget_key, "") or "").strip()

    if not entered_key and configured_key:
        # A browser reconnect may replay an empty password state. Keep the saved
        # credential, so this rerun doesn't overwrite the valid key in config.toml
        # with an empty value through _set_runtime_config.
        st.session_state[widget_key] = configured_key
        entered_key = configured_key
        if had_widget_state:
            logger.debug("restored VoxCPM API key after empty session replay")
    elif not had_widget_state:
        st.session_state[widget_key] = entered_key

    return entered_key


def _render_elevenlabs_api_key_input(label_key):
    """
    Render the single API key input state shared by ElevenLabs TTS and music.

    If TTS and music used two separate widget keys on the same page, Streamlit would
    keep an old value for each, and the input rendered later would also overwrite
    the shared config. Use a single key here and handle environment variable
    backfill, config updates and voice cache invalidation in one place, so the UI
    and background tasks always read the same value.
    """
    _sync_elevenlabs_api_key_input()
    return st.text_input(
        tr(label_key),
        type="password",
        key="elevenlabs_api_key_input",
    ).strip()
