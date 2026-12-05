"""Widgets whose value survives UI language changes, the grouped select box and
the segmented control used across the WebUI."""

import streamlit as st

from app.config import config


def _set_stable_widget_value(key, value):
    if value is not None:
        st.session_state[localized_widget_key(key)] = value


def localized_widget_key(name, *parts):
    # Some Streamlit selectboxes use a stable key to remember the selection, but the
    # displayed text comes from the locale. Including the language in the key forces
    # the widget to be rebuilt on a language switch, so the selected item doesn't
    # keep showing the old language.
    language = st.session_state.get("ui_language", config.ui.get("language", ""))
    suffix_parts = [name, language, *[str(part) for part in parts if part]]
    return "_".join(suffix_parts)


def stable_selectbox(label, options, default_value, key, format_func=None, **kwargs):
    # Streamlit 1.59 is more sensitive about reusing selectbox state: if a widget has
    # no fixed key, or its real options are just temporary indexes, a recomputed
    # index can easily overwrite the selection after a rerun, so the user's first
    # choice doesn't take effect and they have to select again. This helper uses
    # stable business values as the real options and stores that value in
    # session_state; display text is only converted via format_func, so changes in
    # translations, option order or upstream config don't affect the selection.
    options = list(options)
    if not options:
        raise ValueError(f"selectbox options cannot be empty: {key}")

    if default_value not in options:
        default_value = options[0]

    widget_key = localized_widget_key(key)
    selected_value = st.session_state.get(widget_key)
    accepts_custom_value = bool(kwargs.get("accept_new_options"))
    has_valid_custom_value = (
        accepts_custom_value
        and isinstance(selected_value, str)
        and bool(selected_value.strip())
    )
    if selected_value not in options and not has_valid_custom_value:
        # If the upstream options changed (e.g. the voice list changed after
        # switching TTS provider), the old value is no longer valid. Initialize
        # session_state directly before the widget is created, and from then on let
        # only the key manage the state, without also passing index. This prevents
        # Streamlit from overwriting the value the user just selected with a
        # recomputed index on rerun, which would make the first selection not stick.
        st.session_state[widget_key] = default_value

    if format_func is None:
        format_func = str

    return st.selectbox(
        label,
        options=options,
        format_func=format_func,
        key=widget_key,
        **kwargs,
    )


# Streamlit's native selectbox doesn't support HTML optgroup yet. Use the Components
# v2 bundled with 1.59 to wrap a native <select>/<optgroup>: no frontend dependency
# is needed, and the browser's native keyboard navigation, accessibility semantics
# and mobile picker experience are preserved. The component only passes fixed
# business values and translated text and never accepts arbitrary HTML, which keeps
# config content out of innerHTML by design.
_GROUPED_SELECT_DEFINITION = dict(
    html="""
        <div class="reelforge-grouped-select">
            <div class="reelforge-grouped-select__label-row">
                <label class="reelforge-grouped-select__label"></label>
                <button class="reelforge-grouped-select__settings" type="button"></button>
            </div>
            <div class="reelforge-grouped-select__control">
                <select></select>
            </div>
        </div>
    """,
    css="""
        .reelforge-grouped-select {
            width: 100%;
            color: var(--st-text-color);
            font-family: var(--st-font);
        }

        .reelforge-grouped-select__label-row {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            gap: 0.45rem;
            margin-bottom: 0.35rem;
        }

        .reelforge-grouped-select__label {
            font-size: 0.875rem;
            line-height: 1.25rem;
        }

        .reelforge-grouped-select__settings {
            padding: 0;
            border: 0;
            background: transparent;
            color: var(--st-link-color);
            font: inherit;
            font-size: 0.8rem;
            line-height: 1.25rem;
            cursor: pointer;
        }

        .reelforge-grouped-select__settings:hover {
            text-decoration: underline;
            text-underline-offset: 0.15rem;
        }

        .reelforge-grouped-select__settings:focus-visible {
            border-radius: 0.2rem;
            outline: 2px solid var(--st-primary-color);
            outline-offset: 2px;
        }

        .reelforge-grouped-select__control {
            position: relative;
        }

        .reelforge-grouped-select__control::after {
            position: absolute;
            top: 50%;
            right: 1rem;
            width: 0.55rem;
            height: 0.55rem;
            border-right: 2px solid currentColor;
            border-bottom: 2px solid currentColor;
            content: "";
            pointer-events: none;
            transform: translateY(-70%) rotate(45deg);
        }

        .reelforge-grouped-select select {
            width: 100%;
            min-height: 2.5rem;
            padding: 0.45rem 2.75rem 0.45rem 0.75rem;
            border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
            border-radius: 0.5rem;
            outline: none;
            appearance: none;
            background: var(--st-secondary-background-color);
            color: inherit;
            font: inherit;
            cursor: pointer;
        }

        .reelforge-grouped-select select:hover {
            border-color: color-mix(in srgb, currentColor 36%, transparent);
        }

        .reelforge-grouped-select select:focus-visible {
            border-color: var(--st-primary-color);
            box-shadow: 0 0 0 1px var(--st-primary-color);
        }
    """,
    js="""
        export default function(component) {
            const { data, parentElement, setTriggerValue } = component;
            const label = parentElement.querySelector("label");
            const settings = parentElement.querySelector(".reelforge-grouped-select__settings");
            const select = parentElement.querySelector("select");

            label.textContent = data.label;
            settings.textContent = data.settingsLabel;
            settings.hidden = !data.settingsLabel;
            select.id = data.controlId;
            label.htmlFor = data.controlId;
            select.setAttribute("aria-label", data.label);
            select.replaceChildren();

            for (const groupData of data.groups) {
                const group = document.createElement("optgroup");
                group.label = groupData.label;
                for (const optionData of groupData.options) {
                    const option = document.createElement("option");
                    option.value = optionData.value;
                    option.textContent = optionData.label;
                    group.appendChild(option);
                }
                select.appendChild(group);
            }

            select.value = data.value;
            const handleChange = () => {
                setTriggerValue("selected", select.value);
            };
            const handleSettings = () => {
                setTriggerValue("settings", true);
            };
            select.addEventListener("change", handleChange);
            settings.addEventListener("click", handleSettings);

            return () => {
                select.removeEventListener("change", handleChange);
                settings.removeEventListener("click", handleSettings);
            };
        }
    """,
)


def _grouped_select_component():
    """
    Declare the grouped select component and return its mount function.

    Main.py used to declare the component on every rerun. This module is imported
    once per process, so the declaration happens when the component is rendered;
    the current script run's runtime then always has the definition.
    """
    return st.components.v2.component(
        "reelforge_grouped_select", **_GROUPED_SELECT_DEFINITION
    )


def grouped_selectbox(
    label,
    groups,
    default_value,
    key,
    format_func=None,
    settings_label="",
    on_settings=None,
):
    """Render a dropdown with unselectable group headers and return its stable value."""
    if format_func is None:
        format_func = str

    normalized_groups = []
    valid_values = []
    for group_label, options in groups:
        normalized_options = []
        for option in options:
            valid_values.append(option)
            normalized_options.append(
                {"value": option, "label": str(format_func(option))}
            )
        if normalized_options:
            normalized_groups.append(
                {"label": str(group_label), "options": normalized_options}
            )

    if not valid_values:
        raise ValueError(f"grouped selectbox options cannot be empty: {key}")
    if len(set(valid_values)) != len(valid_values):
        raise ValueError(f"grouped selectbox options must be unique: {key}")
    if default_value not in valid_values:
        default_value = valid_values[0]

    # The business selection is stored in the same session key as the old selectbox,
    # so settings preset restore and language switching need no separate code path;
    # the component itself uses its own key, to avoid clashing with business state.
    widget_key = localized_widget_key(key)
    if widget_key not in st.session_state:
        st.session_state[widget_key] = default_value
    selected_value = st.session_state[widget_key]
    if selected_value not in valid_values:
        selected_value = default_value
        st.session_state[widget_key] = selected_value

    result = _grouped_select_component()(
        key=f"{widget_key}_component",
        data={
            "label": label,
            "settingsLabel": settings_label,
            # Explicitly associate the visible label with the native select. The
            # component key consists of the fixed business name and the language
            # code and is unique on the page, so clicking the label focuses the
            # control, without introducing a random ID that would rebuild the
            # frontend state on every rerun.
            "controlId": f"{widget_key}_control",
            "value": selected_value,
            "groups": normalized_groups,
        },
        on_selected_change=lambda: None,
        on_settings_change=on_settings or (lambda: None),
    )
    changed_value = getattr(result, "selected", None)
    if changed_value in valid_values and changed_value != selected_value:
        st.session_state[widget_key] = changed_value
        # When Components v2 returns an event in the current script run, the data
        # passed to the frontend in this run is still the old value from before the
        # event. Rerun immediately so the component and the widgets that depend on
        # video_source receive the new value together; otherwise the dropdown is
        # briefly overwritten by the old data and the user has to select again.
        st.rerun()

    return selected_value


def stable_segmented_control(
    label, options, default_value, key, format_func=None, **kwargs
):
    """
    Create a single-select segmented control backed by stable business values, so
    display text can't overwrite its state after a language switch.
    """
    options = list(options)
    if not options:
        raise ValueError(f"segmented control options cannot be empty: {key}")

    if default_value not in options:
        default_value = options[0]

    widget_key = localized_widget_key(key)
    if st.session_state.get(widget_key) not in options:
        st.session_state[widget_key] = default_value

    return st.segmented_control(
        label,
        options=options,
        selection_mode="single",
        required=True,
        format_func=format_func or str,
        key=widget_key,
        **kwargs,
    )
