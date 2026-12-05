"""Desktop storage folder actions and the storage section of the settings dialog."""

from pathlib import Path

import streamlit as st

from app import desktop_storage, paths
from app.services import webui_task

from webui.components.common import tr


def _open_desktop_storage_folder(path: Path):
    try:
        desktop_storage.open_directory(path)
    except OSError:
        st.error(tr("Storage Folder Open Failed"))


def _choose_desktop_storage_folder(current: Path):
    try:
        selected = desktop_storage.pick_directory(current)
        if selected:
            st.session_state["desktop_storage_folder"] = selected
    except (OSError, UnicodeError):
        st.session_state["desktop_storage_picker_failed"] = True


def _render_desktop_storage_settings():
    current = paths.storage_root()
    configured = desktop_storage.configured_directory()
    saved = str(configured or current)
    busy = webui_task.has_active_generations()
    invalid = False
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        path = st.text_input(
            tr("Storage Folder"), value=saved, key="desktop_storage_folder", disabled=busy,
        )
        if desktop_storage.can_pick_directory():
            st.button(
                tr("Choose Storage Folder"), key="choose_desktop_storage", disabled=busy,
                on_click=_choose_desktop_storage_folder, args=(current,),
            )
        if st.button(tr("Open Storage Folder Short"), key="open_desktop_storage_settings"):
            _open_desktop_storage_folder(current)
        if path.strip() != saved and st.button(
            tr("Save Storage Folder"), key="save_desktop_storage", disabled=busy
        ):
            try:
                configured = desktop_storage.save_directory(path)
            except (OSError, ValueError):
                invalid = True
            else:
                st.rerun()
    if invalid:
        st.error(tr("Storage Folder Invalid"))
    if st.session_state.pop("desktop_storage_picker_failed", False):
        st.error(tr("Storage Folder Open Failed"))
    if busy:
        st.caption(tr("Storage Folder Busy"))
    if configured and configured != current:
        st.caption(tr("Storage Folder Restart"))
