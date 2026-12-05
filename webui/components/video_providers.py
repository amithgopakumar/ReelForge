"""Per-provider settings for AI video and image sources."""

import hashlib
import json
import math
import os

import streamlit as st

from app.config import config
from app.services import (
    metaso_minimax,
    infistar_video,
    jalapeno_video,
    useapi,
    volcengine_seedance,
)

from webui.components.common import _save_settings_change, _set_runtime_config, tr
from webui.components.constants import VOICE_MODE_UPLOAD
from webui.components.voice_preview import _estimate_voiceover_duration_range
from webui.components.widgets import localized_widget_key, stable_selectbox


def _render_wavespeed_video_settings(params):
    """
    Render the WaveSpeed generation count estimate and billing confirmation.

    Generation is billed per clip, so before submitting, the user must see roughly
    how many clips will be generated. The estimate is computed entirely locally: the
    estimated voiceover duration range divided by the clip duration gives the number
    of clips needed for coverage. The material flow itself generates clips one at a
    time on demand and stops once the required duration is reached, so the actual
    count is determined at runtime; the estimate only indicates the order of
    magnitude and plays no part in task execution.
    """
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    estimated_range = _estimate_voiceover_duration_range(
        str(params.video_script or ""),
        params.voice_rate,
    )
    if estimated_range:
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("WaveSpeed Billing Notice").format(min=min_clips, max=max_clips)
        )
    else:
        st.warning(tr("WaveSpeed Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm WaveSpeed Charge"),
        key="wavespeed_confirm_charge",
        help=tr("Confirm WaveSpeed Charge Help"),
    )


def _render_seedance_video_settings(params):
    """
    Show the expected number of paid tasks and require the user to explicitly confirm
    the Ark generation cost.
    """
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    estimated_range = _estimate_voiceover_duration_range(
        str(params.video_script or ""), params.voice_rate
    )
    if estimated_range:
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("Volcano Engine Seedance Billing Notice").format(
                min=min_clips, max=max_clips
            )
        )
    else:
        st.warning(tr("Volcano Engine Seedance Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm Volcano Engine Seedance Charge"),
        key="volcengine_seedance_confirm_charge",
        help=tr("Confirm Volcano Engine Seedance Charge Help"),
    )


def _render_jalapeno_provider_settings():
    """
    Fill in defaults directly; the standalone video config doesn't depend on the
    currently selected LLM provider.
    """
    snapshot = config.snapshot_config_with_pending(config.app)
    st.markdown(f"**{tr('Jalapeno Cloud AI Video')}**")
    key = st.text_input(
        tr("Jalapeno Cloud Video API Key"),
        value=str(snapshot.get("jalapeno_video_api_key", "") or ""),
        type="password",
        key="jalapeno_video_api_key_input",
        help=tr("Jalapeno Cloud Video Key Help"),
        on_change=_save_settings_change,
        args=(
            "app",
            "jalapeno_video_api_key",
            "jalapeno_video_api_key_input",
            lambda value: value.strip(),
        ),
    ).strip()
    _set_runtime_config("app", "jalapeno_video_api_key", key)
    if (
        not key
        and not os.getenv("JALAPENO_VIDEO_API_KEY", "").strip()
        and str(snapshot.get("jalapeno_api_key", "") or "").strip()
    ):
        st.caption(tr("Jalapeno Cloud Video Key Reused"))
    model = st.text_input(
        tr("Jalapeno Cloud Video Model"),
        value=str(
            snapshot.get("jalapeno_video_model", "") or jalapeno_video.DEFAULT_MODEL
        ),
        key="jalapeno_video_model_input",
        on_change=_save_settings_change,
        args=(
            "app",
            "jalapeno_video_model",
            "jalapeno_video_model_input",
            lambda value: value.strip(),
        ),
    ).strip()
    _set_runtime_config("app", "jalapeno_video_model", model)
    base = st.text_input(
        tr("Jalapeno Cloud Video Base URL"),
        value=str(
            snapshot.get("jalapeno_video_base_url", "")
            or jalapeno_video.DEFAULT_TASKS_URL
        ),
        help=tr("Jalapeno Cloud Video Base URL Help"),
        key="jalapeno_video_base_url_input",
        on_change=_save_settings_change,
        args=(
            "app",
            "jalapeno_video_base_url",
            "jalapeno_video_base_url_input",
            lambda value: value.strip(),
        ),
    ).strip()
    _set_runtime_config("app", "jalapeno_video_base_url", base)
    resolution = stable_selectbox(
        tr("Jalapeno Cloud Video Resolution"),
        options=sorted(
            volcengine_seedance.SUPPORTED_RESOLUTIONS, key=lambda value: int(value[:-1])
        ),
        default_value=str(
            snapshot.get("jalapeno_video_resolution", "")
            or jalapeno_video.DEFAULT_RESOLUTION
        ),
        key="jalapeno_video_resolution_select",
        on_change=_save_settings_change,
        args=(
            "app",
            "jalapeno_video_resolution",
            localized_widget_key("jalapeno_video_resolution_select"),
            lambda value: value,
        ),
    )
    _set_runtime_config("app", "jalapeno_video_resolution", resolution)


def _sync_jalapeno_charge_confirmation(params):
    """
    Re-confirm after the endpoint, model, spec or active key changes, so an expired
    authorization isn't carried over.
    """
    snapshot = config.snapshot_config_with_pending(config.app)
    signature = _jalapeno_charge_signature(params, snapshot)
    if st.session_state.get("jalapeno_charge_signature") != signature:
        st.session_state["jalapeno_confirm_charge"] = False
        st.session_state["jalapeno_charge_signature"] = signature


def _jalapeno_charge_signature(params, snapshot):
    """
    Check the cost confirmation against the same snapshot, so rendering and clicking
    submit don't read different configs.
    """
    return hashlib.sha256(json.dumps([
        jalapeno_video.get_api_key(snapshot),
        snapshot.get("jalapeno_video_base_url", ""),
        snapshot.get("jalapeno_video_model", ""),
        snapshot.get("jalapeno_video_resolution", ""),
        str(params.video_aspect), params.video_clip_duration, params.video_count,
    ]).encode()).hexdigest()


def _render_infistar_model_selector():
    """
    The model order is fixed as Seedance, MiniMax, Kling; switching models requires
    the cost to be confirmed again.
    """
    snapshot = config.snapshot_config_with_pending(config.app)
    configured = str(snapshot.get("infistar_video_model", "") or infistar_video.DEFAULT_MODEL)
    options = list(infistar_video.MODELS)
    if configured not in options:
        options.append(configured)
        st.error(tr("Infistar Video Invalid Model"))
    model = stable_selectbox(
        tr("Infistar Video Model"), options=options,
        default_value=configured, key="infistar_video_model_select",
        format_func=lambda value: infistar_video.MODELS.get(value, {"label": value})["label"],
    )
    if st.session_state.get("infistar_previous_video_model") != model:
        st.session_state["infistar_confirm_charge"] = False
        st.session_state["infistar_previous_video_model"] = model
    _set_runtime_config("app", "infistar_video_model", model)
    profile = infistar_video.MODELS.get(model)
    if profile:
        st.caption(tr("Infistar Video Specification").format(seconds=profile["seconds"], size=profile["size"]))
        if model == "MiniMax-H3":
            st.info(tr("Infistar MiniMax Landscape Help"))
    return model


def _render_ofox_video_settings(params):
    """
    Show the expected number of paid tasks and require the user to explicitly confirm
    the OFox generation cost.
    """
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    estimated_range = _estimate_voiceover_duration_range(
        str(params.video_script or ""), params.voice_rate
    )
    if estimated_range:
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("OFox Billing Notice").format(min=min_clips, max=max_clips)
        )
    else:
        st.warning(tr("OFox Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm OFox Charge"),
        key="ofox_confirm_charge",
        help=tr("Confirm OFox Charge Help"),
    )


def _render_metaso_minimax_video_settings(params):
    """
    Show the expected number of paid tasks and require the user to confirm the Metaso
    MiniMax generation cost.
    """
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    voice_mode = st.session_state.get(
        localized_widget_key("voice_mode_control"),
        config.ui.get("voice_mode"),
    )
    if voice_mode == VOICE_MODE_UPLOAD:
        # Video settings are rendered before audio settings, so the real duration of
        # a file newly uploaded in this run can't be read reliably yet. Upload mode no
        # longer shows a number derived from the script text, so users don't think a
        # 5-second audio clip will also create several paid tasks based on a longer
        # script; at runtime the file's real duration still decides.
        st.warning(
            tr("Metaso MiniMax Billing Notice Uploaded Audio").format(
                resolution=str(
                    config.app.get(
                        "metaso_minimax_resolution",
                        metaso_minimax.DEFAULT_RESOLUTION,
                    )
                    or metaso_minimax.DEFAULT_RESOLUTION
                ),
                duration=clip_duration,
                count=video_count,
            )
        )
    elif estimated_range := _estimate_voiceover_duration_range(
        str(params.video_script or ""), params.voice_rate
    ):
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("Metaso MiniMax Billing Notice").format(
                min=min_clips,
                max=max_clips,
                resolution=str(
                    config.app.get(
                        "metaso_minimax_resolution",
                        metaso_minimax.DEFAULT_RESOLUTION,
                    )
                    or metaso_minimax.DEFAULT_RESOLUTION
                ),
            )
        )
    else:
        st.warning(tr("Metaso MiniMax Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm Metaso MiniMax Charge"),
        key="metaso_minimax_confirm_charge",
        help=tr("Confirm Metaso MiniMax Charge Help"),
    )


def _render_muapi_video_settings(params):
    """Show an estimated MuAPI task count and require explicit billing consent."""
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    if estimated_range := _estimate_voiceover_duration_range(
        str(params.video_script or ""), params.voice_rate
    ):
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("MuAPI Billing Notice").format(min=min_clips, max=max_clips)
        )
    else:
        st.warning(tr("MuAPI Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm MuAPI Charge"),
        key="muapi_confirm_charge",
        help=tr("Confirm MuAPI Charge Help"),
    )


def _render_useapi_token_input(widget_key, app_settings):
    """
    The video and image sections edit one shared token and can be on screen
    together, so each shows the saved value and writes only when edited;
    otherwise the section rendered last would overwrite the other's edit.
    """
    st.session_state[widget_key] = str(app_settings.get("useapi_api_token", "") or "")
    st.text_input(
        tr("useapi.net API Token"),
        type="password",
        help=tr("useapi.net API Token Help"),
        key=widget_key,
        on_change=_save_settings_change,
        args=("app", "useapi_api_token", widget_key, lambda value: value.strip()),
    )


def _render_useapi_quality_settings(model):
    """Resolution (Kling: quality mode) and Google Flow upscale for ``model``.

    Only the values the selected model accepts are offered, and each model
    keeps its own widget, so switching models never carries a value over to a
    model that would reject it.
    """
    settings = dict(config.snapshot_config_with_pending(config.app))
    settings["useapi_video_model"] = model
    resolutions = useapi.resolution_options(model)
    if resolutions:
        resolution = stable_selectbox(
            tr("useapi.net Resolution"),
            options=list(resolutions),
            default_value=useapi.resolution_for(model, settings),
            key=f"useapi_resolution_select_{model}",
            format_func={
                value: useapi.resolution_label(model, value) for value in resolutions
            }.get,
            help=tr("useapi.net Resolution Help"),
        )
        _set_runtime_config("app", "useapi_resolution", resolution)
        settings["useapi_resolution"] = resolution
    upscales = useapi.upscale_options(model, settings)
    if upscales:
        upscale_labels = {
            "": tr("useapi.net Upscale None"),
            "720p": "720p",
            "1080p": "1080p",
            "4K": "4K",
        }
        upscale = stable_selectbox(
            tr("useapi.net Upscale"),
            options=list(upscales),
            default_value=useapi.upscale_for(model, settings),
            key=f"useapi_upscale_select_{model}",
            format_func=upscale_labels.get,
            help=tr("useapi.net Upscale Help"),
        )
        _set_runtime_config("app", "useapi_upscale", upscale)


def _useapi_selected_image_model():
    """The configured Nano Banana model, or the default when it is not offered."""
    try:
        return useapi.image_model_id(config.snapshot_config_with_pending(config.app))
    except useapi.UseAPIError:
        return useapi.DEFAULT_IMAGE_MODEL


def _useapi_model_label(model):
    """Model label for the UI; a few labels are translated, the rest are names."""
    key = f"useapi_model_label.{model}"
    translated = tr(key)
    return useapi.model_label(model) if translated == key else translated


def _useapi_selected_model():
    """The configured useapi.net model, or the default when it is not offered."""
    try:
        return useapi.model_id(config.snapshot_config_with_pending(config.app))
    except useapi.UseAPIError:
        return useapi.DEFAULT_MODEL


def _render_useapi_video_settings(params, model):
    """Show an estimated clip count and require consent to spend account credits."""
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    if estimated_range := _estimate_voiceover_duration_range(
        str(params.video_script or ""), params.voice_rate
    ):
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("useapi.net Billing Notice").format(
                min=min_clips, max=max_clips, model=model
            )
        )
    else:
        st.warning(tr("useapi.net Billing Notice Without Script").format(model=model))
    st.checkbox(
        tr("Confirm useapi.net Charge"),
        key="useapi_confirm_charge",
        help=tr("Confirm useapi.net Charge Help"),
    )
