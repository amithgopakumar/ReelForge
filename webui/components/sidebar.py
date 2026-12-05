"""The sidebar (brand, navigation, settings, help, language) and the page banner."""

import html

import streamlit as st
from loguru import logger

from app.config import config
from app.services import version_checker

from webui.components.common import (
    locales,
    _open_settings_dialog,
    _save_runtime_config,
    _set_runtime_config,
    tr,
)
from webui.components.constants import ISSUES_URL
from webui.components.task_manager import _render_task_manager_entry


def _render_brand(available_update: str | None = None):
    """Render the project name, the current version and an optional update link."""
    update_link = ""
    if available_update:
        update_label = html.escape(
            tr("Update Available").format(version=available_update)
        )
        # Streamlit still parses the given HTML as Markdown. Keep the link on a single
        # line, so the indentation of a multi-line string isn't treated as a code block
        # and the page doesn't show the raw HTML source.
        update_link = (
            '<a class="reelforge-brand__update" '
            f'href="{version_checker.LATEST_RELEASE_PAGE_URL}" '
            'target="_blank" rel="noopener noreferrer" '
            f'aria-label="{update_label}" title="{update_label}">'
            f"{update_label}</a>"
        )
    # The letter-spaced, uppercase brand is pure CSS; the heading text stays
    # "ReelForge" for screen readers.
    st.markdown(
        f"""
        <h1 class="reelforge-brand">
            <span class="reelforge-brand__name">ReelForge</span>
        </h1>
        <p class="reelforge-brand__meta">
            <a class="reelforge-brand__version"
               href="https://github.com/amithgopakumar/ReelForge"
               target="_blank"
               rel="noopener noreferrer"
               aria-label="Open ReelForge on GitHub"
               title="Open project on GitHub">v{html.escape(str(config.project_version))}</a>
            {update_link}
        </p>
        """,
        unsafe_allow_html=True,
    )


@st.fragment(run_every="1s")
def _render_pending_version_check():
    """
    Refresh only the brand area until the check finishes, to avoid blocking or
    re-running the whole page form.
    """
    snapshot = version_checker.poll_available_update(config.project_version)
    if snapshot.complete:
        # Once the check completes, refresh the whole page once so the sidebar
        # switches to static rendering and stops fragment polling. The refresh
        # happens after the background request finishes, so it doesn't delay the
        # rest of the initial page.
        st.rerun(scope="app")
    _render_brand()


def _render_sidebar():
    """
    Render the sidebar: brand, navigation (create video, task manager, settings),
    the help link and, when several translations exist, the language switcher.
    """
    with st.sidebar:
        update_snapshot = version_checker.poll_available_update(config.project_version)
        if update_snapshot.complete:
            _render_brand(update_snapshot.available_version)
        else:
            _render_pending_version_check()

        _render_nav_heading(tr("Navigation"))
        with st.container(key="sidebar_nav", gap="small"):
            # The generation form is the app's only page, so this entry marks where
            # the user is and jumps back to the top of the form.
            st.markdown(
                '<a class="reelforge-nav-link reelforge-nav-link--active" '
                'href="#reelforge-create" aria-current="page">'
                '<span class="reelforge-nav-link__icon" aria-hidden="true">movie</span>'
                f'<span class="reelforge-nav-link__label">{html.escape(tr("Create Video"))}</span>'
                "</a>",
                unsafe_allow_html=True,
            )

            _render_task_manager_entry()

            st.button(
                tr("Settings"),
                key="open_settings_dialog_button",
                type="secondary",
                icon=":material/settings:",
                width="stretch",
                on_click=_open_settings_dialog,
            )

        _render_nav_heading(tr("More"))
        with st.container(key="sidebar_more", gap="small"):
            st.link_button(
                tr("Help & Feedback"),
                ISSUES_URL,
                key="sidebar_help_link",
                type="secondary",
                icon=":material/help:",
                width="stretch",
            )

        language_codes = list(locales.keys())
        # Only English ships today, so the picker appears again automatically
        # if another translation is added to webui/i18n.
        if len(language_codes) > 1:
            selected_index = 0
            for i, code in enumerate(language_codes):
                if code == st.session_state.get("ui_language", ""):
                    selected_index = i

            selected_language_code = st.selectbox(
                "Language",
                options=language_codes,
                index=selected_index,
                format_func=lambda code: locales[code].get("Language", code),
                key="top_language_code_selector",
                label_visibility="collapsed",
                width="stretch",
            )
            if selected_language_code:
                previous_language = st.session_state.get("ui_language", "")
                if selected_language_code != previous_language:
                    logger.info(
                        "UI language changed by user: "
                        f"previous_language={previous_language or '<empty>'}, "
                        f"selected_language={selected_language_code}"
                    )
                    st.session_state["ui_language"] = selected_language_code
                    # Browser auto-detection only affects the current session. Only
                    # when the user changes the dropdown is it written to config.toml,
                    # and later new sessions then prefer that explicit choice.
                    _set_runtime_config("ui", "language", selected_language_code)
                    _save_runtime_config()
                    # Switching language re-runs the sidebar first, triggering a rerun
                    # before the body widgets are rendered. Explicitly keep the
                    # current content, so that after Streamlit cleans up old widget
                    # state the page in the new language doesn't reset the subject,
                    # script and keywords already entered to empty.
                    for content_key in ("video_subject", "video_script", "video_terms"):
                        if content_key in st.session_state:
                            st.session_state[content_key] = st.session_state[content_key]
                    # Force a refresh after switching language, so the selectbox
                    # doesn't keep showing text in the old language.
                    st.rerun()


def _render_nav_heading(text):
    st.markdown(
        f'<p class="reelforge-nav-heading">{html.escape(text)}</p>',
        unsafe_allow_html=True,
    )


def _render_page_banner():
    """
    Render the slim gradient banner at the top of the main page with the product
    tagline. It is also the target of the sidebar's "Create Video" entry.
    """
    st.markdown(
        '<div class="reelforge-banner" id="reelforge-create">'
        f'<p class="reelforge-banner__title">{html.escape(tr("Page Banner Title"))}</p>'
        f'<p class="reelforge-banner__text">{html.escape(tr("Page Banner Tagline"))}</p>'
        "</div>",
        unsafe_allow_html=True,
    )
