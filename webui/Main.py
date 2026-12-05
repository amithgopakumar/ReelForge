"""ReelForge WebUI entry point.

Streamlit runs this script on every interaction. It sets up the page, initialises
the session and lays out the panels; the panels themselves live in
webui/components/.
"""

import os
import sys
from pathlib import Path

import streamlit as st

# When the WebUI runs as a standalone entry point, the project root must take
# precedence over third-party dependencies, so that a same-named `app` package in a
# dependency does not shadow ReelForge's own `app` package.
root_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if root_dir in sys.path:
    sys.path.remove(root_dir)
sys.path.insert(0, root_dir)

from app.models.schema import VideoParams

from webui.components.audio_settings import _render_audio_settings
from webui.components.common import (
    _initialize_session_state,
    _save_runtime_config,
    init_log,
    is_desktop,
    tr,
)
from webui.components.constants import ISSUES_URL
from webui.components.generation import _render_generation_controls
from webui.components.script_settings import _render_script_settings
from webui.components.settings_dialog import _render_settings_dialog
from webui.components.settings_transfer import _apply_pending_settings_preset
from webui.components.sidebar import _render_page_banner, _render_sidebar
from webui.components.subtitle_settings import _render_subtitle_settings
from webui.components.task_restore import (
    _apply_pending_task_restore,
    _render_task_restore_dialog,
)
from webui.components.video_settings import _render_video_settings


st.set_page_config(
    page_title="ReelForge",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={
        "Report a bug": ISSUES_URL,
        "About": "# ReelForge\nSimply provide a topic or keyword for a video, and it will "
        "automatically generate the video copy, video materials, video subtitles, "
        "and video background music before synthesizing a high-definition short "
        "video.\n\nhttps://github.com/amithgopakumar/ReelForge",
    },
)


# Streamlit 1.59 shows platform entry points such as Deploy and the skills nudge in
# the top-right corner by default. ReelForge is a local tool for end users;
# these entry points leave a large blank area at the top and can make new users
# think they need to install extra components. Hide the Streamlit platform toolbar
# here and shrink the top padding of the main container. styles.css also carries the
# dark theme's card, sidebar and button styles that config.toml can't express.
style_file = Path(__file__).with_name("styles.css")
streamlit_style = style_file.read_text(encoding="utf-8")
if is_desktop:
    desktop_style = style_file.with_name("desktop.css")
    streamlit_style += "\n" + desktop_style.read_text(encoding="utf-8")
st.markdown(f"<style>{streamlit_style}</style>", unsafe_allow_html=True)

_initialize_session_state()
init_log()


def _render_application():
    """Render the sidebar, banner, dialogs, generation form and task results in order."""
    _render_sidebar()
    _render_page_banner()

    if st.session_state.get("settings_dialog_open", False):
        _render_settings_dialog()

    if _apply_pending_settings_preset():
        st.success(tr("Settings Preset Imported"))

    restore_applied = _apply_pending_task_restore()
    restore_candidate_id = st.session_state.get("task_restore_candidate_id")
    if restore_candidate_id:
        _render_task_restore_dialog(restore_candidate_id)
    restore_succeeded = st.session_state.pop("task_restore_succeeded", False)
    if restore_applied or restore_succeeded:
        st.success(tr("Task Configuration Loaded"))

    with st.container(key="main_settings_grid"):
        panel = st.columns(4)
    left_panel = panel[0]
    middle_panel = panel[1]
    audio_panel = panel[2]
    right_panel = panel[3]

    params = VideoParams(video_subject="")
    params.match_materials_to_script = bool(
        st.session_state.get("match_materials_to_script", False)
    )
    _render_script_settings(left_panel, params)

    uploaded_files = _render_video_settings(middle_panel, params)
    uploaded_audio_file, uploaded_bgm_file, voice_mode = _render_audio_settings(
        audio_panel, params
    )

    _render_subtitle_settings(right_panel, params)

    generation_submitted = _render_generation_controls(
        params,
        uploaded_files,
        uploaded_audio_file,
        uploaded_bgm_file,
        voice_mode,
    )

    # The generation branch already requested a save before starting the background
    # thread. Ordinary widget interactions keep requesting non-blocking saves; if a
    # background task is using the config, the config layer applies and persists the
    # latest values automatically when the task ends.
    if not generation_submitted:
        _save_runtime_config()


_render_application()
if is_desktop:
    # Pure styles are sent through Streamlit's event container and take up no extra
    # page space.
    st.html('<style id="reelforge-desktop-ready"></style>')
