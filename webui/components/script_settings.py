"""The script panel: subject, language, script generation and prompt preview."""

import hashlib

import streamlit as st

from app.config import config
from app.models.schema import YOUTUBE_MAX_MINUTES, YOUTUBE_MIN_MINUTES, VideoFormat
from app.services import llm
from app.utils import utils

from webui.components.common import (
    _open_settings_dialog,
    _run_llm_read_operation,
    _saved_ui_choice,
    _set_runtime_config,
    tr,
)
from webui.components.constants import SCRIPT_LANGUAGE_NAMES, support_locales
from webui.components.loomloom_panel import _render_loomloom_script_generation
from webui.components.widgets import (
    localized_widget_key,
    stable_segmented_control,
    stable_selectbox,
)


def reset_script_system_prompt():
    """Reset the advanced script settings' system prompt to the current default."""
    st.session_state["custom_system_prompt"] = llm.DEFAULT_SCRIPT_SYSTEM_PROMPT


def render_script_prompt_preview(prompt):
    # st.dialog reads its title when it decorates the function. Main.py used to
    # define this dialog on every rerun; decorating it on every call keeps the
    # title in the current UI language.
    dialog = st.dialog(tr("Final Prompt Preview"), width="large")
    dialog(_render_script_prompt_preview_content)(prompt)


def _render_script_prompt_preview_content(prompt):
    """Show the full script generation prompt that will be sent to the LLM."""
    st.code(prompt, language="markdown", wrap_lines=True)


def _effective_script_generation_backend():
    """Read the script generation method, including pending WebUI changes."""
    app_config_snapshot = config.snapshot_config_with_pending(config.app)
    backend = str(
        app_config_snapshot.get("script_generation_backend", "local") or "local"
    ).strip()
    return backend if backend in {"local", "loomloom"} else "local"


def _script_generation_method_help(selected_backend):
    """Keep the "script generation method" help tooltip in sync with the selection."""
    if selected_backend != "loomloom":
        return tr("Script Generation Method Help")

    app_config_snapshot = config.snapshot_config_with_pending(config.app)
    guidance = [tr("LoomLoom Batch Script Generation Help")]
    if (
        str(app_config_snapshot.get("llm_provider", "") or "").strip().lower()
        == "shengsuanyun"
    ):
        guidance.append(tr("Shengsuan Cloud API Key Reused"))
    guidance.append(tr("Shengsuan Cloud API Key Link"))
    return "\n\n".join(guidance)


def _render_local_script_generation(params):
    """Keep ReelForge's original local LLM script generation path."""
    if not st.button(
        tr("Generate Video Script and Keywords"),
        key="auto_generate_script",
        use_container_width=True,
        type="secondary",
        icon=":material/auto_awesome:",
    ):
        return

    if not params.video_subject:
        st.toast(tr("Please Enter the Video Subject First"))
        st.warning(tr("Please Enter the Video Subject First"))
        return

    is_youtube = params.video_format == VideoFormat.youtube
    with st.spinner(tr("Generating Video Script and Keywords")):

        def generate_script_and_terms(app_config_snapshot):
            sections = []
            if is_youtube:
                script, sections = llm.generate_long_script(
                    video_subject=params.video_subject,
                    language=params.video_language,
                    target_minutes=params.target_duration_minutes,
                    video_script_prompt=params.video_script_prompt,
                    custom_system_prompt=params.custom_system_prompt,
                    app_config=app_config_snapshot,
                )
            else:
                script = llm.generate_script(
                    video_subject=params.video_subject,
                    language=params.video_language,
                    paragraph_number=params.paragraph_number,
                    video_script_prompt=params.video_script_prompt,
                    custom_system_prompt=params.custom_system_prompt,
                    app_config=app_config_snapshot,
                )
            if not script:
                # No keyword request for a script that was not generated.
                return "", [], []
            terms = llm.generate_terms(
                params.video_subject,
                script,
                amount=(
                    min(20, max(8, params.target_duration_minutes * 2))
                    if is_youtube
                    else 8 if params.match_materials_to_script else 5
                ),
                match_script_order=params.match_materials_to_script,
                app_config=app_config_snapshot,
            )
            return script, terms, sections

        script, terms, sections = _run_llm_read_operation(
            "generate_script_and_terms",
            generate_script_and_terms,
        )
        # generate_script() and generate_terms() log the provider error and
        # return "" or [] when the model fails. A generated script may itself
        # quote "Error: ", so only an empty result is a failure.
        if not script:
            st.error(tr("Video Script Generation Failed"))
        else:
            st.session_state["video_script"] = script
            st.session_state["video_terms"] = ", ".join(terms)
            # Chapters keep the outline titles while the script is left unchanged.
            st.session_state["video_script_sections"] = sections or None
            st.session_state["loomloom_video_scene_autofill_digest"] = (
                hashlib.sha256(script.strip().encode("utf-8")).hexdigest()
            )
            if not terms:
                # The generated script is kept; blank keywords are generated
                # from it when the video is made.
                st.error(tr("Video Keywords Generation Failed"))


VIDEO_FORMAT_LABELS = {
    VideoFormat.short.value: "Reel / Short",
    VideoFormat.youtube.value: "YouTube Video",
}


def _on_video_format_change():
    """YouTube videos are landscape: switch the aspect pickers to 16:9 with the format."""
    selected = st.session_state.get(localized_widget_key("video_format_select"))
    if selected != VideoFormat.youtube.value:
        return
    for key in list(st.session_state.keys()):
        if str(key).startswith("video_aspect_for_"):
            st.session_state[key] = "16:9"
    for key in list(config.ui.keys()):
        if str(key).startswith("video_aspect_"):
            _set_runtime_config("ui", key, "16:9")


def _render_video_format(params):
    """Reel/Short or YouTube video, plus the target length for YouTube videos."""
    options = list(VIDEO_FORMAT_LABELS)
    selected = stable_segmented_control(
        tr("Video Format"),
        options=options,
        default_value=_saved_ui_choice("video_format", options, VideoFormat.short.value),
        key="video_format_select",
        format_func=lambda value: tr(VIDEO_FORMAT_LABELS[value]),
        on_change=_on_video_format_change,
        help=tr("Video Format Help"),
        width="stretch",
    ) or VideoFormat.short.value
    params.video_format = VideoFormat(selected)
    _set_runtime_config("ui", "video_format", selected)
    if params.video_format != VideoFormat.youtube:
        return
    if "target_duration_minutes_input" not in st.session_state:
        st.session_state["target_duration_minutes_input"] = _saved_ui_choice(
            "target_duration_minutes",
            list(range(YOUTUBE_MIN_MINUTES, YOUTUBE_MAX_MINUTES + 1)),
            5,
        )
    params.target_duration_minutes = st.slider(
        tr("Target Length (minutes)"),
        min_value=YOUTUBE_MIN_MINUTES,
        max_value=YOUTUBE_MAX_MINUTES,
        key="target_duration_minutes_input",
        help=tr("Target Length Help"),
    )
    _set_runtime_config("ui", "target_duration_minutes", params.target_duration_minutes)


def _render_script_settings(panel, params):
    """Render the script settings and update the generation parameters."""
    with panel:
        with st.container(border=True, key="script_panel"):
            st.write(tr("Video Script Settings"))
            # The label row has to hold the "Configure LLM" link, so the built-in
            # text_area label can't be used. Putting the label and input in one field
            # container allows overriding the inner spacing, while keeping this
            # field's outer rhythm consistent with the other form controls on the
            # page.
            with st.container(key="video_subject_field"):
                with st.container(
                    key="video_subject_label_row",
                    horizontal=True,
                    vertical_alignment="center",
                    gap="small",
                ):
                    st.markdown(
                        tr("Video Subject"),
                        help=tr("Video Subject Help"),
                        width="content",
                    )
                    st.button(
                        tr("Configure LLM"),
                        key="open_llm_settings_from_subject",
                        type="tertiary",
                        on_click=_open_settings_dialog,
                        args=("llm",),
                    )
                params.video_subject = st.text_area(
                    tr("Video Subject"),
                    placeholder=tr("Video Subject Placeholder"),
                    height=96,
                    key="video_subject",
                    label_visibility="collapsed",
                ).strip()

            video_languages = [
                (tr("Auto Detect"), ""),
            ]
            for code in support_locales:
                video_languages.append((f"{SCRIPT_LANGUAGE_NAMES[code]} ({code})", code))

            selected_language_code = stable_selectbox(
                tr("Script Language"),
                options=[value for _, value in video_languages],
                default_value=_saved_ui_choice(
                    "video_language",
                    [value for _, value in video_languages],
                    "",
                ),
                key="script_language_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in video_languages
                )[value],
            )
            params.video_language = selected_language_code
            _set_runtime_config("ui", "video_language", params.video_language)

            _render_video_format(params)

            # Use a keyed local container to scope the expander toggle styles,
            # keeping the expander's native interaction while preventing the styles
            # from affecting other collapsible areas such as "Basic Settings" at the
            # top of the page.
            with st.container(key="advanced_settings_script"):
                with st.expander(tr("Advanced Script Settings"), expanded=False):
                    script_backend_options = ["local", "loomloom"]
                    script_backend_labels = {
                        "local": tr("Local LLM Script Generation"),
                        "loomloom": tr("Shengsuan Cloud Batch Script Generation"),
                    }
                    script_backend_widget_key = localized_widget_key(
                        "script_generation_backend_select"
                    )
                    current_script_backend = st.session_state.get(
                        script_backend_widget_key,
                        _effective_script_generation_backend(),
                    )
                    script_generation_backend = stable_selectbox(
                        tr("Script Generation Method"),
                        options=script_backend_options,
                        default_value=_effective_script_generation_backend(),
                        key="script_generation_backend_select",
                        format_func=lambda value: script_backend_labels[value],
                        help=_script_generation_method_help(current_script_backend),
                    )
                    _set_runtime_config(
                        "app", "script_generation_backend", script_generation_backend
                    )

                    if params.video_format != VideoFormat.youtube:
                        # YouTube scripts are sized by their target length instead.
                        params.paragraph_number = st.slider(
                            tr("Script Paragraph Number"),
                            min_value=llm.MIN_SCRIPT_PARAGRAPH_NUMBER,
                            max_value=llm.MAX_SCRIPT_PARAGRAPH_NUMBER,
                            key="paragraph_number_input",
                        )
                        _set_runtime_config(
                            "ui", "paragraph_number", params.paragraph_number
                        )
                    params.video_script_prompt = st.text_area(
                        tr("Custom Script Requirements"),
                        height=100,
                        max_chars=llm.MAX_SCRIPT_PROMPT_LENGTH,
                        placeholder=tr("Custom Script Requirements Placeholder"),
                        key="video_script_prompt",
                    ).strip()
                    _set_runtime_config(
                        "ui", "video_script_prompt", params.video_script_prompt
                    )

                    system_prompt = st.text_area(
                        tr("Custom System Prompt"),
                        height=240,
                        max_chars=llm.MAX_SCRIPT_SYSTEM_PROMPT_LENGTH,
                        key="custom_system_prompt",
                    ).strip()
                    # The default content is maintained by the service layer. Although
                    # the UI shows the default prompt directly, it is only sent with
                    # the task after the user actually edits it, so past tasks don't
                    # freeze an old version's default rules.
                    params.custom_system_prompt = (
                        ""
                        if system_prompt == llm.DEFAULT_SCRIPT_SYSTEM_PROMPT.strip()
                        else system_prompt
                    )
                    _set_runtime_config(
                        "ui", "custom_system_prompt", params.custom_system_prompt
                    )

                    restore_prompt_col, preview_prompt_col = st.columns(2)
                    if restore_prompt_col.button(
                        tr("Restore Default System Prompt"),
                        key="restore_default_system_prompt",
                        icon=":material/restart_alt:",
                        on_click=reset_script_system_prompt,
                        use_container_width=True,
                    ):
                        st.toast(tr("Default System Prompt Restored"))
                    if preview_prompt_col.button(
                        tr("Preview Final Prompt"),
                        key="preview_final_script_prompt",
                        icon=":material/preview:",
                        use_container_width=True,
                    ):
                        render_script_prompt_preview(
                            llm.build_script_prompt(
                                video_subject=params.video_subject,
                                language=params.video_language,
                                paragraph_number=params.paragraph_number,
                                video_script_prompt=params.video_script_prompt,
                                custom_system_prompt=params.custom_system_prompt,
                            )
                        )

            # Model discovery only enhances video materials and doesn't change the
            # script provider the user explicitly selected.
            if _effective_script_generation_backend() == "loomloom":
                _render_loomloom_script_generation(params)
            else:
                _render_local_script_generation(params)
            params.video_script = st.text_area(
                tr("Video Script"),
                help=tr("Video Script Help"),
                height=180,
                key="video_script",
            )
            # The task keeps the outline's section titles only while they still
            # match the script; an edited script falls back to paragraph sections.
            params.script_sections = st.session_state.get("video_script_sections")
            video_source = st.session_state.get(
                localized_widget_key("video_source_select"),
                config.snapshot_config_with_pending(config.app).get("video_source"),
            )
            is_aigei = video_source == "aigei"
            generate_keywords = False
            if _effective_script_generation_backend() == "loomloom":
                st.caption(tr("LoomLoom Video Terms Reuse Help"))
            else:
                generate_keywords = st.button(
                    tr("Generate Video Keywords"),
                    key="auto_generate_terms",
                    use_container_width=True,
                    type="secondary",
                    icon=":material/auto_awesome:",
                )
            if generate_keywords:
                if not utils.remove_pause_tags(params.video_script):
                    # Pause tags alone leave no script to extract keywords from.
                    st.toast(tr("Please Enter the Video Subject"))
                    st.warning(tr("Please Enter the Video Subject"))
                else:
                    with st.spinner(tr("Generating Video Keywords")):
                        terms = _run_llm_read_operation(
                            "generate_terms",
                            lambda app_config_snapshot: llm.generate_terms(
                                params.video_subject,
                                params.video_script,
                                amount=8 if params.match_materials_to_script else 5,
                                match_script_order=params.match_materials_to_script,
                                app_config=app_config_snapshot,
                            ),
                        )
                        if not terms:
                            st.error(tr("Video Keywords Generation Failed"))
                        else:
                            st.session_state["video_terms"] = ", ".join(terms)

            params.video_terms = st.text_area(
                tr("Aigei Video Keywords" if is_aigei else "Video Keywords"),
                help=tr("Aigei Video Keywords Help" if is_aigei else "Video Keywords Help"),
                key="video_terms",
            )
