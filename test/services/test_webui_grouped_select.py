from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import llm, voice


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


class _GroupedSelectHarness:
    """Replace only the video source component and keep the real implementation of
    the page's other Components v2."""

    def __init__(self):
        self.selected = None
        self.calls = []
        self.declaration = None
        self._original_component = st.components.v2.component

    def declare(self, name, *args, **kwargs):
        # Third-party components such as the onboarding tour also use Components v2.
        # Passing their declarations through keeps the test stub from changing other
        # page features and only controls the video source selection this test cares
        # about.
        if name != "reelforge_grouped_select":
            return self._original_component(name, *args, **kwargs)

        self.declaration = kwargs

        def render(**render_kwargs):
            self.calls.append(render_kwargs)
            return SimpleNamespace(selected=self.selected)

        return render


@contextmanager
def _running_app(harness, *, saved_video_source="pexels"):
    """Keep the component, config, and external voice lookups isolated for the whole
    test."""
    test_app_config = dict(
        config.app, video_source=saved_video_source, script_generation_backend="local"
    )
    test_ui_config = dict(config.ui, language="en")
    with (
        patch(
            "streamlit.components.v2.component",
            side_effect=harness.declare,
        ),
        patch.object(config, "app", test_app_config),
        patch.object(config, "ui", test_ui_config),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(
            voice,
            "get_all_azure_voices",
            return_value=["en-US-JennyNeural-Female"],
        ),
    ):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.session_state["ui_language"] = "en"
        app.run()
        assert [str(item.value) for item in app.exception] == []
        yield app


def test_grouped_video_source_applies_first_change_and_allows_switching_back():
    """A single change event should update the business state; the user must not
    have to select again."""
    harness = _GroupedSelectHarness()
    with _running_app(harness) as app:
        assert app.session_state["video_source_select_en"] == "pexels"
        assert harness.calls[-1]["data"]["value"] == "pexels"

        harness.selected = "pixabay"
        app.run()
        assert [str(item.value) for item in app.exception] == []
        assert app.session_state["video_source_select_en"] == "pixabay"
        # grouped_selectbox triggers its own rerun in the event round; the last render
        # must send the new value back to the frontend, or the component may still be
        # overwritten by stale data.
        assert harness.calls[-1]["data"]["value"] == "pixabay"

        harness.selected = "pexels"
        app.run()
        assert [str(item.value) for item in app.exception] == []
        assert app.session_state["video_source_select_en"] == "pexels"
        assert harness.calls[-1]["data"]["value"] == "pexels"


def test_grouped_video_source_ignores_unknown_event_and_repairs_saved_value():
    """Neither stale config nor a forged event may put the page into an unknown
    material source state."""
    harness = _GroupedSelectHarness()
    with _running_app(harness, saved_video_source="removed-provider") as app:
        assert app.session_state["video_source_select_en"] == "pexels"
        assert harness.calls[-1]["data"]["value"] == "pexels"

        harness.selected = "unknown-provider"
        app.run()
        assert [str(item.value) for item in app.exception] == []
        assert app.session_state["video_source_select_en"] == "pexels"
        assert harness.calls[-1]["data"]["value"] == "pexels"


def test_aigei_keeps_generated_keywords_when_switching_sources():
    harness = _GroupedSelectHarness()
    original_script = "Commuters use car navigation, and doctors review X-rays."
    original_terms = "car navigation, medical imaging"
    with (
        _running_app(harness) as app,
        patch.object(llm, "generate_script", return_value=original_script),
        patch.object(
            llm,
            "_generate_response",
            return_value='["car navigation", "medical imaging"]',
        ) as model,
    ):
        app.text_area(key="video_subject").set_value("AI in everyday life").run()
        app.button(key="auto_generate_script").click().run()
        assert app.text_area(key="video_terms").value == original_terms

        harness.selected = "aigei"
        app.run()
        assert [str(item.value) for item in app.exception] == []
        assert app.text_area(key="video_terms").value == original_terms
        assert app.text_area(key="video_terms").label == "Video Keywords (Optional)"
        assert app.text_area(key="video_script").value == original_script
        assert model.call_count == 1

        harness.selected = "pexels"
        app.run()
        assert app.text_area(key="video_terms").value == original_terms
        assert model.call_count == 1
        assert not app.exception


def test_grouped_video_source_keeps_groups_and_accessible_label_binding():
    """The component data should keep the group order and provide a stable widget ID
    for the visible label."""
    harness = _GroupedSelectHarness()
    with _running_app(harness):
        data = harness.calls[-1]["data"]
        assert data["controlId"] == "video_source_select_en_control"
        assert [group["label"] for group in data["groups"]] == [
            "Stock Video",
            "AI Video",
            "AI Image",
            "Local Files",
        ]
        assert [
            option["value"] for group in data["groups"] for option in group["options"]
        ] == [
            "pexels",
            "pixabay",
            "coverr",
            "aigei",
            "metaso_minimax",
            "ofox",
            "loomloom",
            "volcengine_seedance",
            "infistar",
            "jalapeno",
            "wavespeed",
            "muapi",
            "useapi",
            "openai_image",
            "codex_image",
            "useapi_image",
            "local",
        ]

        # AppTest does not currently expose the internal DOM of Components v2, so also
        # check that the component declaration really links label/select via controlId
        # and lets the label row wrap naturally on narrow screens.
        assert "label.htmlFor = data.controlId" in harness.declaration["js"]
        assert "select.id = data.controlId" in harness.declaration["js"]
        assert "flex-wrap: wrap" in harness.declaration["css"]


def test_stock_concurrency_only_appears_for_stock_sources():
    """Stock concurrency is shown only for stock sources, and switching sources keeps
    an explicit setting."""
    harness = _GroupedSelectHarness()
    with _running_app(harness) as app:
        stock = next(
            item for item in app.selectbox
            if item.key.startswith("material_concurrency_select_")
        )
        clip = next(
            item for item in app.selectbox
            if item.key.startswith("clip_rendering_concurrency_select_")
        )
        assert stock.value == 1
        assert clip.value == 1

        stock.set_value(4).run()
        clip = next(
            item for item in app.selectbox
            if item.key.startswith("clip_rendering_concurrency_select_")
        )
        clip.set_value(2).run()
        assert config.app["material_concurrency"] == 4
        assert config.app["video_clip_concurrency"] == 2

        for source, show_stock in (
            ("pixabay", True),
            ("coverr", True),
            ("aigei", True),
            ("wavespeed", False),
            ("local", False),
            ("pexels", True),
        ):
            harness.selected = source
            app.run()
            assert [str(item.value) for item in app.exception] == []
            stock_widgets = [
                item for item in app.selectbox
                if item.key.startswith("material_concurrency_select_")
            ]
            assert bool(stock_widgets) is show_stock
            if show_stock:
                assert stock_widgets[0].value == 4
            assert next(
                item for item in app.selectbox
                if item.key.startswith("clip_rendering_concurrency_select_")
            ).value == 2
            assert config.app["material_concurrency"] == 4
