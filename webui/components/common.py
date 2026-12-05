"""Shared WebUI helpers: translation, runtime config, saved UI choices, session
state initialisation, logging and small helpers used by several panels."""

import hashlib
import math
import os
import re
import sys
from collections.abc import Mapping

import streamlit as st
from loguru import logger

from app.config import config
from app.models.llm_provider import get_llm_provider, normalize_provider_override
from app.services import llm, loomloom
from app.services import elevenlabs_music as elevenlabs_music_service
from app.services import sonilo as sonilo_service
from app.services import task as tm
from app.utils.logging_utils import configure_terminal_logger, get_logging_options
from app.utils import utils

from webui.components.constants import VIDEO_SOURCE_GROUPS


i18n_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "i18n")
is_desktop = os.environ.get("REELFORGE_DESKTOP") == "1"

# Define resource directories
font_dir = utils.font_dir()
song_dir = utils.song_dir()
# The locale list must be available before session state is initialized, so that on
# the first visit the browser locale can be mapped to a language the project really
# supports. The auto-detected result only applies to the current session and does
# not change the global config.
locales = utils.load_locales(i18n_dir)


class _RuntimeConfigSections(Mapping):
    """
    The config sections the WebUI writes, looked up on every access.

    Main.py used to rebuild this mapping on every rerun. Page modules are imported
    once per process, so the sections are read from the config module when they are
    used; a reloaded config (or a test) can replace config.app and the others.
    """

    _NAMES = (
        "app",
        "azure",
        "chatterbox",
        "kokoro",
        "elevenlabs",
        "minimax_tts",
        "siliconflow",
        "fish_audio",
        "voxcpm",
        "ui",
    )

    def __getitem__(self, section_name):
        if section_name not in self._NAMES:
            raise KeyError(section_name)
        return getattr(config, section_name)

    def __iter__(self):
        return iter(self._NAMES)

    def __len__(self):
        return len(self._NAMES)


_RUNTIME_CONFIG_SECTIONS = _RuntimeConfigSections()


def _set_runtime_config(section_name, key, value):
    """
    Update the WebUI config without waiting for background video generation tasks.

    Until the background task finishes, the config layer only keeps the latest value
    of each config item; it is applied and saved automatically when the task
    releases the config lock. Widget values are still kept in Streamlit
    session_state, so a rerun while changes are pending does not reset what the user
    just entered to the old config.
    """
    config_section = _RUNTIME_CONFIG_SECTIONS[section_name]
    updated = config.update_config_nonblocking(config_section, key, value)
    if not updated:
        logger.debug(f"deferred WebUI config update: section={section_name}, key={key}")
    return updated


def _delete_runtime_config(section_name, key):
    """Delete a WebUI config item; deferred if a background task holds the config."""
    config_section = _RUNTIME_CONFIG_SECTIONS[section_name]
    deleted = config.delete_config_nonblocking(config_section, key)
    if not deleted:
        logger.debug(f"deferred WebUI config delete: section={section_name}, key={key}")
    return deleted


def _save_runtime_config():
    """Request a WebUI config save; return at once if a background task holds it."""
    saved = config.try_save_config()
    if not saved:
        logger.debug("deferred WebUI config save until active task completes")
    return saved


def _saved_ui_choice(key, options, default, section=None):
    """Read a persisted choice; invalid old or hand-edited values become the default."""
    options = list(options)
    section = config.ui if section is None else section
    saved = section.get(key, default)
    numeric_default = isinstance(default, (int, float)) and not isinstance(
        default, bool
    )
    # bool is a subclass of int, so ``True == 1``. A numeric option hand-written as a
    # TOML boolean must be rejected instead of masquerading as the first numeric
    # option.
    if numeric_default and isinstance(saved, bool):
        return default
    for option in options:
        if saved == option:
            # Return the actual value from options, which also normalizes an
            # equivalent TOML 1.0 to the integer option 1, so downstream parameter
            # types don't drift with how the config was written.
            return option

    # Numbers in TOML usually keep their original type; strings hand-written by
    # users are still accepted.
    if numeric_default and isinstance(saved, str):
        try:
            converted = type(default)(saved)
        except (TypeError, ValueError):
            converted = None
        for option in options:
            if converted == option:
                return option
    return default


def _saved_ui_number(key, default, minimum, maximum, number_type=float):
    """Read and clamp a persisted number so invalid config won't break the slider."""
    try:
        saved = config.ui.get(key, default)
        if isinstance(saved, bool):
            raise ValueError("boolean is not a numeric setting")
        value = number_type(saved)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("non-finite value")
    except (TypeError, ValueError, OverflowError):
        value = default
    return min(maximum, max(minimum, value))


def _saved_ui_bool(key, default):
    """Accept TOML bools and common hand-typed strings; reject ambiguous old values."""
    value = config.ui.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def _saved_ui_color(key, default):
    """Only pass standard six-digit hex colors to the Streamlit color picker."""
    value = str(config.ui.get(key, default) or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return value
    return default


def _saved_ui_text(key, default="", max_length=None):
    """Read persisted text and respect the matching WebUI widget's length limit."""
    value = str(config.ui.get(key, default) or default)
    if max_length is not None:
        value = value[:max_length]
    return value


def _run_llm_read_operation(operation_name, operation):
    """
    Run a read-only request with the stable current LLM config, without waiting for
    video generation tasks.

    When the config lock can be acquired immediately, the original mutual exclusion
    is kept. When a background video task holds the lock, the global config cannot
    change until the task finishes, so it is safe to copy the current config and
    overlay the provider, model and key from the page that have not been saved yet.
    New scripts then use the latest selection in the UI without affecting the video
    task currently being generated.
    """
    with config.try_runtime_config_lock() as lock_acquired:
        # The config layer holds the queue lock while copying global values and
        # overlaying pending updates, so the snapshot only ever sees the complete
        # state before or after an update and never mixes two sets of provider
        # parameters.
        app_config_snapshot = config.snapshot_config_with_pending(config.app)
        if lock_acquired:
            return operation(app_config_snapshot)

    logger.info(
        f"run read-only LLM operation with active task configuration: "
        f"operation={operation_name}"
    )
    return operation(app_config_snapshot)


def _initialize_session_state():
    """Initialize, in one place, the page state that persists across reruns."""
    if not st.session_state.get("cross_post_recovery_checked"):
        # The WebUI can run on its own without FastAPI, so publishing state left over
        # from a process restart must also be handled on the first session init. If
        # recovery fails, no marker is written and a later rerun will try again.
        recovered = tm.recover_interrupted_cross_posts()
        if recovered is not None:
            st.session_state["cross_post_recovery_checked"] = True

    saved_ui_language = config.ui.get("language", "")
    browser_locale = st.context.locale
    initial_ui_language = utils.resolve_ui_language(
        saved_language=saved_ui_language,
        browser_locale=browser_locale,
        supported_languages=locales.keys(),
    )

    defaults = {
        "video_subject": "",
        "video_script": "",
        "video_terms": "",
        "paragraph_number_input": _saved_ui_number(
            "paragraph_number",
            1,
            llm.MIN_SCRIPT_PARAGRAPH_NUMBER,
            llm.MAX_SCRIPT_PARAGRAPH_NUMBER,
            int,
        ),
        "video_script_prompt": _saved_ui_text(
            "video_script_prompt",
            max_length=llm.MAX_SCRIPT_PROMPT_LENGTH,
        ),
        "custom_system_prompt": _saved_ui_text(
            "custom_system_prompt",
            llm.DEFAULT_SCRIPT_SYSTEM_PROMPT,
            llm.MAX_SCRIPT_SYSTEM_PROMPT_LENGTH,
        ),
        "match_materials_to_script": bool(
            config.app.get("match_materials_to_script", False)
        ),
        "custom_bgm_file_input": _saved_ui_text("custom_bgm_file"),
        "sonilo_bgm_prompt_input": _saved_ui_text(
            "sonilo_bgm_prompt",
            max_length=sonilo_service.MAX_PROMPT_LENGTH,
        ),
        "elevenlabs_music_prompt_input": _saved_ui_text(
            "elevenlabs_music_prompt",
            max_length=elevenlabs_music_service.MAX_PROMPT_LENGTH,
        ),
        "subtitle_enabled_checkbox": _saved_ui_bool("subtitle_enabled", True),
        "stroke_color_picker": _saved_ui_color("stroke_color", "#000000"),
        "stroke_width_slider": _saved_ui_number(
            "stroke_width", 1.5, 0.0, 10.0
        ),
        "loomloom_candidate_count": _saved_ui_number(
            "loomloom_candidate_count",
            3,
            1,
            loomloom.MAX_SCRIPT_CANDIDATES,
            int,
        ),
        "loomloom_script_duration_seconds": _saved_ui_number(
            "loomloom_script_duration_seconds", 60, 10, 600, int
        ),
        "ui_language": initial_ui_language,
        # Local materials already saved to disk can be reused when the user only
        # edits the script.
        "local_video_materials": [],
        # The generate button callback registers the task first, so the top-bar
        # entry can show the running count immediately.
        "active_generation_tasks": {},
        # The task most recently submitted from this page. Now that generation runs
        # in the background, the page Fragment queries its status by this ID; a
        # refresh no longer depends on the old page script that is still running.
        "current_generation_task_id": "",
        # LoomLoom quoting and execution must keep exactly the same input and
        # clientRequestId across Streamlit reruns, so that network retries don't
        # create duplicate paid tasks.
        "loomloom_script_batch": None,
        "loomloom_script_quote": None,
        "loomloom_script_input_signature": "",
        "loomloom_client_request_id": "",
        "loomloom_run_id": "",
        "loomloom_run_status": "",
        "loomloom_run_error": "",
        "loomloom_poll_failure_count": 0,
        "loomloom_poll_retry_after": 0.0,
        "loomloom_poll_paused": False,
        "loomloom_script_candidates": (),
        "loomloom_candidate_errors": (),
        "loomloom_selected_candidate": 0,
        "loomloom_video_batch": None,
        "loomloom_video_quote": None,
        "loomloom_video_input_signature": "",
        "loomloom_video_client_request_id": "",
        "loomloom_video_confirm_charge": False,
        "loomloom_video_quote_error_signature": "",
        "loomloom_video_quote_error": "",
        "loomloom_video_capability": None,
        "loomloom_video_capability_fingerprint": "",
        "loomloom_video_capability_load_attempt": "",
        "loomloom_video_capability_error": "",
        "loomloom_video_model_id": "",
        # When the script or full voiceover has just been generated, consume this
        # digest before the video count widget is created and auto-fill the
        # recommended number of clips. It is cleared once consumed, so it doesn't
        # override the user's later manual adjustments.
        "loomloom_video_scene_autofill_digest": "",
        "wavespeed_confirm_charge": False,
        "volcengine_seedance_confirm_charge": False,
        "infistar_confirm_charge": False,
        "jalapeno_confirm_charge": False,
        "ofox_confirm_charge": False,
        "metaso_minimax_confirm_charge": False,
        "muapi_confirm_charge": False,
        "useapi_confirm_charge": False,
        # AI video is billed per clip, so only one clip is generated by default; the
        # user can increase the count after confirming the result.
        "loomloom_video_scene_count": _saved_ui_number(
            "loomloom_video_scene_count",
            1,
            1,
            loomloom.MAX_VIDEO_SCENES,
            int,
        ),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def tr(key):
    loc = locales.get(st.session_state["ui_language"], {})
    value = loc.get("Translation", {}).get(key)
    if value is not None:
        return value
    # New features are maintained in English first. When another language lacks
    # an individual translation, fall back to English instead of copying the same
    # English into several locales, where it would drift out of sync over time. The
    # raw key is shown only when English lacks the key as well.
    return locales.get("en", {}).get("Translation", {}).get(key, key)


def _dismiss_settings_dialog():
    """Close the settings dialog and make sure the next full rerun won't reopen it."""
    st.session_state["settings_dialog_open"] = False


def _open_settings_dialog(target_tab=None):
    """Open the settings dialog, optionally jumping straight to a given tab."""
    st.session_state["settings_dialog_open"] = True
    st.session_state.pop("settings_material_focus", None)
    if not target_tab:
        target_tab = "general"
    if target_tab:
        # Only store the stable business ID here, not translated text. The label is
        # resolved in the current UI language right before the tabs are created, so
        # old text doesn't become an invalid option after the user switches language.
        st.session_state["settings_dialog_target_tab"] = target_tab


def _open_material_settings_dialog():
    """Callback for the video source widget: open the material service settings."""
    _open_settings_dialog("material")
    source = config.snapshot_config_with_pending(config.app).get("video_source")
    st.session_state["settings_material_focus"] = next(
        (group for group, sources in VIDEO_SOURCE_GROUPS.items() if source in sources),
        None,
    )


@st.cache_data(ttl=30, show_spinner=False)
def get_all_fonts():
    # The font directory rarely changes, but Streamlit reruns the page on every
    # widget interaction. A short-lived cache avoids repeated back-to-back os.walk
    # calls while ensuring newly added fonts are found within 30 seconds.
    fonts = []
    for root, dirs, files in os.walk(font_dir):
        for file in files:
            if file.endswith(".ttf") or file.endswith(".ttc"):
                # Keep each option tied to its file, including nested fonts.
                relative_path = os.path.relpath(os.path.join(root, file), font_dir)
                fonts.append(relative_path.replace(os.sep, "/"))
    fonts.sort()
    return fonts


@st.cache_data(ttl=30, show_spinner=False)
def get_all_songs():
    # Background music uses the same short-lived cache as fonts, not a permanent
    # one, balancing rerun performance against users adding music files manually
    # while the app is running.
    songs = []
    for root, dirs, files in os.walk(song_dir):
        for file in files:
            if file.endswith(".mp3"):
                songs.append(file)
    return songs


@st.cache_resource
def init_log():
    # The base log handler is a process-wide resource, not page session state.
    # Streamlit reruns the page script on every widget interaction, and hot reloads
    # may also invalidate the cache. Log initialization must replace exactly the
    # terminal handler and must not remove the temporary WebUI handlers used by
    # tasks currently generating.
    _lvl = get_logging_options()[0]

    return configure_terminal_logger(
        sys.stdout,
        level=_lvl,
        colorize=True,
    )


def tr_optional(key, fallback_language=""):
    loc = locales.get(st.session_state["ui_language"], {})
    value = loc.get("Translation", {}).get(key, "")
    if not value and fallback_language:
        fallback_loc = locales.get(fallback_language, {})
        value = fallback_loc.get("Translation", {}).get(key, "")
    return value if value else ""


def get_llm_provider_tips(provider_id, **kwargs):
    # LLM provider help texts all follow the `llm_provider_tips.<provider_id>` rule.
    # A new provider then only needs its text added to the locales; without text no
    # tip block is shown. This avoids piling up more hardcoded descriptions in
    # the WebUI code.
    provider = get_llm_provider(provider_id)
    if provider is None:
        return ""

    # Provider config help is maintained as one canonical English template, used by
    # every UI language, to avoid copying English into locales where it would drift
    # out of sync over time.
    tips = locales.get("en", {}).get("Translation", {}).get(provider.tips_key, "")
    if not tips:
        return tips

    service_endpoint = provider.preferred_service_endpoint(prefer_international=True)
    api_key_url = (
        service_endpoint.api_key_url
        if service_endpoint
        else provider.effective_api_key_url()
    )
    format_context = {
        "api_key_url": api_key_url,
        "default_model": provider.default_model,
        "default_base_url": (
            service_endpoint.base_url
            if service_endpoint
            else provider.effective_default_base_url
        ),
        "model_docs_url": (
            service_endpoint.model_docs_url
            if service_endpoint and service_endpoint.model_docs_url
            else provider.effective_model_docs_url(prefer_international=True)
        ),
        **{
            f"default_{field.config_suffix}": field.default_value
            for field in provider.extra_fields
        },
        **kwargs,
    }
    try:
        return tips.format(**format_context)
    except Exception as e:
        logger.warning(f"format llm provider tips failed: {provider_id}, {e}")
        return tips


def format_llm_connection_error(provider_id, base_url, error):
    """
    Add config check suggestions to clearly identifiable auth errors, while keeping
    the original response.
    """
    error_text = str(error or "").strip()
    if provider_id in {"openai_codex", "openai_chatgpt"}:
        if provider_id == "openai_chatgpt":
            from app.services.chatgpt_oauth import ERROR_MESSAGES
            message_prefix = "chatgpt.oauth"
        else:
            from app.services.codex_oauth import ERROR_MESSAGES
            message_prefix = "codex.oauth"

        for key, message in ERROR_MESSAGES.items():
            if error_text == message:
                return tr(f"{message_prefix}.{key}")
        status_match = re.fullmatch(
            r"OpenAI - (?:Codex|ChatGPT \(Native OAuth\)) returned HTTP (\d+)\. Check the selected model and your account access\.",
            error_text,
        )
        if status_match:
            return tr(f"{message_prefix}.http_error").format(status=status_match[1])
    normalized_error = error_text.lower()
    authentication_markers = (
        "401",
        "authentication",
        "invalid api key",
        "invalid_api_key",
        "unauthorized",
    )
    provider = get_llm_provider(provider_id)
    if provider is None or not provider.service_endpoints or not any(
        marker in normalized_error for marker in authentication_markers
    ):
        return error_text

    message = tr_optional(
        provider.authentication_error_key,
        fallback_language="en",
    )
    if not message:
        return error_text
    return message.format(base_url=base_url or "-", error=error_text)


def get_llm_provider_label(provider):
    return tr_optional(provider.label_key) or provider.default_label


def get_tts_provider_tips(provider_id):
    # TTS config help follows the same maintenance policy as LLM providers: one
    # English template is used by every UI language, to avoid copies drifting out of
    # sync over time.
    return (
        locales.get("en", {})
        .get("Translation", {})
        .get(f"tts_provider_tips.{provider_id}", "")
    )


def _get_material_api_keys(config_key):
    """Convert material API keys from the config into a WebUI-editable string."""
    api_keys = config.snapshot_config_with_pending(config.app).get(config_key, [])
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    return ", ".join(api_keys)


def _save_material_api_keys(config_key, value):
    """Save comma-separated material API keys; users may explicitly clear old values."""
    normalized_value = value.replace(" ", "")
    _set_runtime_config(
        "app",
        config_key,
        normalized_value.split(",") if normalized_value else [],
    )


def _format_file_size(size_bytes):
    """Format a byte count as compact size text for the settings page."""
    size = float(max(0, size_bytes))
    units = ("B", "KB", "MB", "GB", "TB")
    for unit in units:
        # B/KB use integer rounding, MB+ use two decimals. Step to the next
        # unit when that rounding would display as 1024 of the current unit.
        label = f"{size:.0f}" if unit in ("B", "KB") else f"{size:.2f}"
        if float(label) < 1024 or unit == units[-1]:
            return f"{label} {unit}"
        size /= 1024
    return f"{size_bytes} B"


def _save_settings_change(section, config_key, widget_key, transform):
    value = st.session_state.get(widget_key)
    if value is not None:
        _set_runtime_config(section, config_key, transform(value))


def _save_settings_endpoint(provider, widget_key):
    endpoint_id = st.session_state.get(widget_key)
    endpoint = next(
        (
            item
            for item in provider.service_endpoints
            if item.endpoint_id == endpoint_id
        ),
        None,
    )
    if endpoint:
        _set_runtime_config(
            "app",
            provider.config_key("base_url"),
            normalize_provider_override(
                endpoint.base_url, provider.effective_default_base_url
            ),
        )


def _save_settings_api_keys(config_key, widget_key):
    _save_material_api_keys(config_key, st.session_state.get(widget_key, ""))


def _credential_signature(value: str) -> str:
    """
    Build a credential digest used only to decide cache invalidation.

    The digest is never written to config, logs or task files. When the user changes
    the API key the digest changes, which forces a new call to the current voice
    service, so an old cached preview can't make invalid new credentials look usable.
    """
    normalized_value = str(value or "")
    if not normalized_value:
        return ""
    return hashlib.sha256(normalized_value.encode("utf-8")).hexdigest()
