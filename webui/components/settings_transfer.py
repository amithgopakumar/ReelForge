"""Settings preset export/import and API key backup/restore."""

import json
from pathlib import Path

import streamlit as st
from loguru import logger

from app.config import config
from app.models.llm_provider import LLM_PROVIDER_REGISTRY
from app.models.schema import VideoParams
from app.services import bgm as bgm_service

from webui.components.common import (
    _RUNTIME_CONFIG_SECTIONS,
    _save_runtime_config,
    _set_runtime_config,
    tr,
)
from webui.components.task_restore import _apply_restored_params


# Settings presets and key backups each use their own file identifier. On import
# the schema and version are validated first, so that task records, config.toml or
# other JSON files are not mistaken for this feature's export files.
SETTINGS_PRESET_SCHEMA = "reelforge.settings-preset"
SETTINGS_PRESET_VERSION = 1
SETTINGS_PRESET_FILE_NAME = "reelforge-settings.json"
KEY_BACKUP_SCHEMA = "reelforge.key-backup"
KEY_BACKUP_VERSION = 1
KEY_BACKUP_FILE_NAME = "reelforge-keys.json"
# Export files contain only settings or credentials, not media. Reject oversized
# uploads before decoding and parsing them in the Streamlit process.
MAX_SETTINGS_TRANSFER_BYTES = 2 * 1024 * 1024
# Presets only describe generation parameters. Materials, voiceover and background
# music are local file paths, and presets are usually imported on another machine
# or in another container, where those paths would only point to missing files.
PRESET_EXCLUDED_PARAM_KEYS = frozenset(
    {
        "video_materials",
        "custom_audio_file",
        "bgm_file",
    }
)
# Keys are identified by the suffix of the config item name. A new provider that
# follows the existing naming is included in backups automatically, with no second
# key list to maintain.
CREDENTIAL_KEY_SUFFIXES = (
    "api_key",
    "api_keys",
    "api_token",
    "access_key",
    "secret_key",
    "speech_key",
)
# Restoring only the keys without their companion config items still leaves the
# credentials unusable, so these companion items are backed up together with keys.
CREDENTIAL_COMPANION_KEYS = {
    # Azure Speech also needs the region.
    "azure": ("speech_region",),
    # Extra provider fields are declared by the Registry, e.g. the Account ID and
    # Gateway ID of Cloudflare AI Gateway. If only the API key is restored and these
    # fields are dropped, the provider still cannot be called after moving to
    # another machine. Reading from the Registry lets providers added later be
    # included in backups automatically, with no second field list to maintain here.
    "app": tuple(
        provider.config_key(field.config_suffix)
        for provider in LLM_PROVIDER_REGISTRY
        for field in provider.extra_fields
    ),
}
NON_LLM_COMPANION_KEYS = {
    "app": ("upload_post_username",)
}
# The same key may use a different widget key in different panels: the audio panel
# edits the Gemini and MiMo LLM keys directly. When restoring a backup, every alias
# must be cleared, otherwise a leftover old value would overwrite the just-restored
# key on the next rerun.
CREDENTIAL_WIDGET_STATE_ALIASES = {
    ("app", "gemini_api_key"): ("gemini_tts_api_key_input",),
    ("app", "mimo_api_key"): ("mimo_tts_api_key_input",),
}
# The ui section only stores interface preferences and holds no credentials, so it
# is skipped entirely in backups.
KEY_BACKUP_EXCLUDED_SECTIONS = frozenset({"ui"})


def _is_credential_config_key(key):
    """Return whether a config item name denotes a credential."""
    return str(key).endswith(CREDENTIAL_KEY_SUFFIXES)


def _is_backup_config_key(section_name, key):
    """Both credentials and their companion config items are part of key backups."""
    if _is_credential_config_key(key):
        return True
    if key in CREDENTIAL_COMPANION_KEYS.get(section_name, ()):
        return True
    return key in NON_LLM_COMPANION_KEYS.get(section_name, ())


def _credential_widget_state_keys(section_name, key):
    """
    Return all Streamlit widget keys for a credential config item.

    Password inputs all have keys, and in Streamlit the session_state value takes
    precedence over the widget's value parameter. After restoring a backup these
    leftover widget states must be cleared; otherwise the page keeps showing the old
    key and writes the old value back into the config on the next rerun, making the
    restore look ineffective. When several panels share one key, each holds its own
    widget state, so the default key and all aliases are returned.
    """
    if section_name == "app":
        default_widget_key = f"{key}_input"
    else:
        default_widget_key = f"{section_name}_{key}_input"
    return (
        default_widget_key,
        *CREDENTIAL_WIDGET_STATE_ALIASES.get((section_name, key), ()),
    )


def _normalize_backup_value(value):
    """
    Normalize a backup value, dropping empty strings and empty lists so a restore
    doesn't overwrite existing config with empty values.
    """
    if isinstance(value, list):
        items = [
            str(item).strip()
            for item in value
            if isinstance(item, (str, int, float)) and str(item).strip()
        ]
        return items or None
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    return None


def _collect_key_backup(config_sections):
    """Collect every filled-in key and its companion items from runtime config."""
    backup = {}
    for section_name, section in config_sections.items():
        if section_name in KEY_BACKUP_EXCLUDED_SECTIONS:
            continue
        entries = {}
        for key, value in section.items():
            if not _is_backup_config_key(section_name, key):
                continue
            normalized_value = _normalize_backup_value(value)
            if normalized_value is not None:
                entries[key] = normalized_value
        if entries:
            backup[section_name] = entries
    return backup


def _count_backup_keys(backup):
    """Count config items in a backup, for UI hints and disabling empty exports."""
    return sum(len(entries) for entries in backup.values())


def _build_key_backup_payload(config_sections, app_version):
    """Build the content of a key backup file."""
    return {
        "schema": KEY_BACKUP_SCHEMA,
        "version": KEY_BACKUP_VERSION,
        "app_version": str(app_version),
        "keys": _collect_key_backup(config_sections),
    }


def _load_transfer_payload(raw_bytes, schema, version):
    """
    Parse an export file and verify it really comes from the same version of this
    feature.

    Users may upload any JSON. Only files declaring the correct schema and version
    are accepted, so errors stay at the import entry point instead of unrecognized
    content being written into config or widget state. Windows editors may save JSON
    with a BOM, so it is decoded as utf-8-sig.
    """
    if len(raw_bytes) > MAX_SETTINGS_TRANSFER_BYTES:
        raise ValueError("settings import exceeds the 2 MB limit")
    payload = json.loads(raw_bytes.decode("utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("exported file must contain a JSON object")
    if payload.get("schema") != schema:
        raise ValueError(f"unexpected schema: {payload.get('schema')!r}")
    if payload.get("version") != version:
        raise ValueError(f"unsupported version: {payload.get('version')!r}")
    return payload


def _parse_key_backup(raw_bytes, config_sections):
    """
    Parse a key backup file, keeping only sections and config items this version knows.

    Backup files can be edited by hand or come from a newer version. Unknown sections
    and non-credential config items are always ignored, so the import feature can't
    be used to rewrite config unrelated to credentials.
    """
    payload = _load_transfer_payload(raw_bytes, KEY_BACKUP_SCHEMA, KEY_BACKUP_VERSION)
    keys = payload.get("keys")
    if not isinstance(keys, dict):
        raise ValueError("key backup file has no keys object")

    restored = {}
    for section_name, entries in keys.items():
        if section_name not in config_sections:
            continue
        if section_name in KEY_BACKUP_EXCLUDED_SECTIONS:
            continue
        if not isinstance(entries, dict):
            continue
        section_entries = {}
        for key, value in entries.items():
            if not _is_backup_config_key(section_name, key):
                continue
            normalized_value = _normalize_backup_value(value)
            if normalized_value is not None:
                section_entries[key] = normalized_value
        if section_entries:
            restored[section_name] = section_entries

    if not restored:
        raise ValueError("key backup file contains no restorable keys")
    return restored


def _build_settings_preset_payload(params, app_version):
    """Build the content of a generation parameter preset file."""
    preset_params = {
        key: value
        for key, value in params.items()
        if key not in PRESET_EXCLUDED_PARAM_KEYS
    }
    if params.get("bgm_type") == "preset" and params.get("bgm_file"):
        try:
            builtin_bgm_path = bgm_service.resolve_builtin_bgm_file(
                str(params["bgm_file"])
            )
        except ValueError:
            # Custom files are local resources and can't go into a portable settings
            # preset. In this error case keep the existing exclusion, so the export
            # doesn't contain absolute paths or UUIDs that don't exist on another
            # device.
            pass
        else:
            preset_params["bgm_file"] = Path(builtin_bgm_path).name
    return {
        "schema": SETTINGS_PRESET_SCHEMA,
        "version": SETTINGS_PRESET_VERSION,
        "app_version": str(app_version),
        "params": preset_params,
    }


def _parse_settings_preset(raw_bytes):
    """
    Parse a preset file and validate it with VideoParams.

    Presets may be created on other machines or edited by hand. Going through model
    validation reuses the existing value range constraints, so an invalid preset is
    rejected at import time instead of failing when a task is generated.
    """
    payload = _load_transfer_payload(
        raw_bytes, SETTINGS_PRESET_SCHEMA, SETTINGS_PRESET_VERSION
    )
    preset_params = payload.get("params")
    if not isinstance(preset_params, dict):
        raise ValueError("settings preset file has no params object")

    params_input = {
        key: value
        for key, value in preset_params.items()
        if key not in PRESET_EXCLUDED_PARAM_KEYS
    }
    if preset_params.get("bgm_type") == "preset" and preset_params.get("bgm_file"):
        # A settings preset can only restore built-in songs that really exist in the
        # current version. The service layer also rejects directory separators and
        # user-uploaded files, so an imported file can't use the preview feature to
        # read arbitrary local paths.
        builtin_bgm_path = bgm_service.resolve_builtin_bgm_file(
            str(preset_params["bgm_file"])
        )
        params_input["bgm_file"] = Path(builtin_bgm_path).name
    # video_subject is a required VideoParams field, but presets may store only style
    # settings.
    params_input.setdefault("video_subject", "")
    return VideoParams.model_validate(params_input).model_dump(mode="json")


def _apply_key_backup(restored_keys):
    """Write parsed keys to the runtime config and clear their leftover widget state."""
    restored_count = 0
    for section_name, entries in restored_keys.items():
        for key, value in entries.items():
            _set_runtime_config(section_name, key, value)
            for widget_key in _credential_widget_state_keys(section_name, key):
                st.session_state.pop(widget_key, None)
            restored_count += 1
    # The ElevenLabs voice list is cached per key, so it must be fetched again after
    # switching to another backup.
    for cache_key in list(st.session_state.keys()):
        if str(cache_key).startswith("elevenlabs_voices_"):
            del st.session_state[cache_key]
    return restored_count


def _apply_pending_settings_preset():
    """Apply an imported preset before any widget is rendered."""
    preset_params = st.session_state.pop("settings_preset_payload", None)
    if not preset_params:
        return False

    _apply_restored_params(preset_params)
    logger.info("applied imported settings preset")
    return True


def _render_settings_transfer(params):
    """Render the export and import entry points for generation parameter presets."""
    with st.expander(tr("Settings Preset"), expanded=False):
        st.caption(tr("Settings Preset Help"))
        preset_payload = _build_settings_preset_payload(
            params.model_dump(mode="json"), config.project_version
        )
        st.download_button(
            tr("Export Settings"),
            data=json.dumps(preset_payload, ensure_ascii=False, indent=2).encode(
                "utf-8"
            ),
            file_name=SETTINGS_PRESET_FILE_NAME,
            mime="application/json",
            use_container_width=True,
            key="export_settings_preset_button",
            icon=":material/download:",
        )
        uploaded_preset = st.file_uploader(
            tr("Import Settings"),
            type=["json"],
            key="settings_preset_uploader",
        )
        if uploaded_preset is None:
            return
        # An uploaded file reappears on every later rerun. Record the IDs of files
        # already handled, so the same preset doesn't keep overwriting the widgets
        # after the user edits them.
        if st.session_state.get("settings_preset_file_id") == uploaded_preset.file_id:
            return

        st.session_state["settings_preset_file_id"] = uploaded_preset.file_id
        try:
            preset_params = _parse_settings_preset(uploaded_preset.getvalue())
        except Exception as e:
            logger.warning(f"failed to import settings preset: {e}")
            st.error(tr("Settings Preset Import Failed"))
            return

        st.session_state["settings_preset_payload"] = preset_params
        st.rerun()


def _render_key_backup_settings(panel):
    """Render the export and restore entry points for key backups."""
    with panel:
        backup_message = st.session_state.pop("key_backup_message", None)
        if backup_message:
            message_type, message = backup_message
            if message_type == "success":
                st.success(message)
            else:
                st.error(message)

        st.caption(tr("Key Backup Help"))
        st.warning(tr("Key Backup Warning"))

        backup_payload = _build_key_backup_payload(
            _RUNTIME_CONFIG_SECTIONS, config.project_version
        )
        backup_key_count = _count_backup_keys(backup_payload["keys"])
        st.caption(tr("Key Backup Summary").format(count=backup_key_count))
        st.download_button(
            tr("Export Keys"),
            data=json.dumps(backup_payload, ensure_ascii=False, indent=2).encode(
                "utf-8"
            ),
            file_name=KEY_BACKUP_FILE_NAME,
            mime="application/json",
            disabled=backup_key_count == 0,
            use_container_width=True,
            key="export_key_backup_button",
            icon=":material/download:",
        )

        uploaded_backup = st.file_uploader(
            tr("Import Keys"),
            type=["json"],
            key="key_backup_uploader",
        )
        if uploaded_backup is None:
            return
        if st.session_state.get("key_backup_file_id") == uploaded_backup.file_id:
            return

        st.session_state["key_backup_file_id"] = uploaded_backup.file_id
        try:
            restored_keys = _parse_key_backup(
                uploaded_backup.getvalue(), _RUNTIME_CONFIG_SECTIONS
            )
        except Exception as e:
            logger.warning(f"failed to import key backup: {e}")
            st.session_state["key_backup_message"] = (
                "error",
                tr("Key Restore Failed"),
            )
        else:
            restored_count = _apply_key_backup(restored_keys)
            _save_runtime_config()
            logger.info(f"restored keys from backup file: count={restored_count}")
            st.session_state["key_backup_message"] = (
                "success",
                tr("Keys Restored").format(count=restored_count),
            )
        # The TTS key inputs on the main page also need to read the restored config,
        # so refresh the whole page. The settings dialog's open state is kept in
        # session_state, so it reopens after the refresh.
        st.rerun(scope="app")
