"""Indian-language subtitles: shaping, bundled Noto fallback fonts and rendering."""

from pathlib import Path

import pytest
from khatt.video import TextClip as ShapedTextClip
from loguru import logger

from app.services import video as vd
from app.services.utils import subtitle_shaping
from test.services.test_subtitle_arabic_shaping import (
    FONT_DIR,
    render_subtitled_video,
    subtitle_calls,
)

DEFAULT_FONT = str(FONT_DIR / "NotoSans-Bold.ttf")
REGULAR_FONT = str(FONT_DIR / "NotoSans-Regular.ttf")

SAMPLES = {
    "devanagari": ("नमस्ते दोस्तों, आज हम बात करेंगे।", "NotoSansDevanagari"),
    "tamil": ("வணக்கம் நண்பர்களே", "NotoSansTamil"),
    "telugu": ("నమస్కారం మిత్రులారా", "NotoSansTelugu"),
    "kannada": ("ನಮಸ್ಕಾರ ಸ್ನೇಹಿತರೆ", "NotoSansKannada"),
    "malayalam": ("നമസ്കാരം സുഹൃത്തുക്കളേ", "NotoSansMalayalam"),
}


def _info_and_warnings(render):
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="INFO")
    try:
        render()
    finally:
        logger.remove(sink)
    return messages


@pytest.mark.parametrize("script", sorted(SAMPLES))
def test_each_indian_script_falls_back_to_its_bundled_noto_font(script):
    text, family = SAMPLES[script]
    assert subtitle_shaping.needs_shaping(text)
    font, fell_back = subtitle_shaping.resolve_font(DEFAULT_FONT, text)
    assert fell_back
    assert Path(font).name == f"{family}-Bold.ttf"
    assert vd.subtitle_font_supports_text(DEFAULT_FONT, text)


def test_fallback_weight_follows_the_selected_font():
    font, _ = subtitle_shaping.resolve_font(REGULAR_FONT, SAMPLES["tamil"][0])
    assert Path(font).name == "NotoSansTamil-Regular.ttf"


def test_indic_font_picked_directly_keeps_latin_text_drawable():
    # The Noto Indic fonts have no Latin letters; Noto Sans covers English words.
    indic = str(FONT_DIR / "NotoSansTelugu-Bold.ttf")
    font, fell_back = subtitle_shaping.resolve_font(indic, "నమస్కారం AI")
    assert (font, fell_back) == (indic, False)
    fallbacks = [Path(path).name for path in subtitle_shaping.fallback_fonts(font, indic)]
    assert fallbacks[-1] == "NotoSans-Bold.ttf"
    assert subtitle_shaping.supports_text(indic, "నమస్కారం AI 2026")


def test_script_without_a_bundled_font_is_not_reported_as_supported():
    # Bengali is shaped, but no Noto Sans Bengali font ships with the project.
    assert subtitle_shaping.needs_shaping("নমস্কার")
    assert not vd.subtitle_font_supports_text(DEFAULT_FONT, "নমস্কার")


@pytest.mark.filterwarnings("error::khatt.UnsupportedCharacterWarning")
def test_mixed_hindi_and_english_clip_draws_every_character():
    clip = subtitle_shaping.text_clip(
        None, text="AI बदल रहा है everyday life", font=DEFAULT_FONT,
        font_size=60, color="white",
    )
    assert isinstance(clip, ShapedTextClip)
    assert (clip.mask.get_frame(0) > 0.5).any()


@pytest.mark.filterwarnings("error::khatt.UnsupportedCharacterWarning")
def test_video_with_several_indian_scripts_skips_no_characters():
    subtitles = [SAMPLES[script][0] for script in ("devanagari", "tamil", "malayalam")]
    messages = _info_and_warnings(lambda: render_subtitled_video(subtitles))
    assert not any("skipped" in message for message in messages)
    # Expected for Indian languages, so it is logged as info, not as a warning.
    assert not any(
        "WARNING" in message and "subtitle font" in message for message in messages
    )


def test_indian_subtitles_go_through_khatt_and_english_stays_native():
    subtitles = ["Hello world", SAMPLES["kannada"][0]]
    _, moviepy_renderer, khatt_renderer = render_subtitled_video(subtitles, frame_at=1.5)
    khatt_texts = [call.kwargs["text"] for call in subtitle_calls(khatt_renderer)]
    assert [strip.lstrip(subtitle_shaping.LRM) for strip in khatt_texts] == [
        SAMPLES["kannada"][0]
    ]
    assert [call.kwargs["text"] for call in subtitle_calls(moviepy_renderer)] == [
        "Hello world"
    ]


def test_removed_font_in_saved_settings_falls_back_to_the_default_font():
    # Saved settings and old tasks may still name a font that was removed.
    messages = _info_and_warnings(
        lambda: render_subtitled_video(["Hello world"], font_name="RemovedFont.ttc")
    )
    assert any("subtitle font not found" in message for message in messages)


def test_font_outside_the_font_directory_is_still_rejected():
    with pytest.raises(ValueError):
        render_subtitled_video(["Hello world"], font_name="../../README.md")
