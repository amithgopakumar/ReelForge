"""Regression tests for Arabic-script subtitle shaping.

These tests check the glyphs actually rendered, not just strings: vowel marks must sit
on their letters, letters must join, text must run right to left, and whether or not
Pillow has Raqm, nothing goes through Pillow's text layout (so there is no double
shaping).
"""

import functools
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from khatt.fonts import font_path as khatt_font_path
from khatt.video import TextClip as ShapedTextClip
from loguru import logger
from moviepy import ColorClip, TextClip
from PIL import ImageDraw, ImageFont

from app.services import video as vd
from app.services.utils import subtitle_shaping
from app.services.video import wrap_text

FONT_DIR = Path(__file__).resolve().parents[2] / "resource/fonts"
# The project's default subtitle font has no Arabic glyphs; it covers the font
# fallback path.
DEFAULT_FONT = str(FONT_DIR / "NotoSans-Bold.ttf")
# A selected font that lacks Arabic but draws the other script in a mixed cue
# (originally reproduced in #1698 with Arabic and another script in one cue). The
# Arabic fallback font has Latin letters but no Cyrillic, so Cyrillic exercises the
# selected font.
MIXED_FONT = DEFAULT_FONT
MIXED_TEXT = "Привет"
MIXED_CUE = f"مرحبا بالعالم {MIXED_TEXT}"
ARABIC_FONT = str(khatt_font_path("amiri"))
FALLBACK_FONT = str(khatt_font_path(subtitle_shaping.FALLBACK_FONT))
# Directory of khatt's bundled fonts, so generate_video can pick them directly.
KHATT_FONT_DIR = str(khatt_font_path("amiri").parent)
RLM, LRM = subtitle_shaping.RLM, subtitle_shaping.LRM

# khatt emits TextOverflowWarning when text overflows the canvas and gets clipped;
# treat it as a failure everywhere here.
pytestmark = pytest.mark.filterwarnings("error::khatt.TextOverflowWarning")


def shaped_clip(text, font=DEFAULT_FONT, **kwargs):
    return subtitle_shaping.text_clip(
        TextClip, text=text, font=font, font_size=100, color="white", **kwargs
    )


def ink_box(clip):
    """The area of a subtitle clip that actually has ink (left, top, right, bottom)."""
    ink = clip.mask.get_frame(0) > 0.5
    ys, xs = np.nonzero(ink)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def ink_width(clip):
    left, _, right, _ = ink_box(clip)
    return right - left


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("مرحبا بالعالم", True),
        ("سلام دنیا", True),  # Persian
        ("ٹھیک ہے", True),  # Urdu
        ("Breaking news: عاجل", True),
        ("ﻻ", True),  # Presentation form (lam-alef ligature)
        ("﷽", True),  # Basmala ligature (symbol category)
        ("Hello world", False),
        ("नमस्ते", True),  # Hindi (Devanagari)
        ("வணக்கம்", True),  # Tamil
        ("నమస్కారం", True),  # Telugu
        ("ನಮಸ್ಕಾರ", True),  # Kannada
        ("നമസ്കാരം", True),  # Malayalam
        ("", False),
        (None, False),
        ("\ufeffBOM", False),  # A byte order mark is not an Arabic letter
        ("שלום עולם", False),  # Hebrew
        ("ދިވެހި، ބަސް", False),  # Dhivehi (Thaana) uses the Arabic comma
        ("ܫܠܡܐ؟", False),  # Syriac uses the Arabic question mark
        ("ߒߞߏ؛", False),  # N'Ko uses the Arabic semicolon
        ("١٢٣ ٤٥٦", False),  # Only Arabic-Indic digits
    ],
)
def test_only_arabic_and_indic_script_text_is_shaped(text, expected):
    assert subtitle_shaping.needs_shaping(text) is expected


def test_font_without_arabic_glyphs_falls_back():
    font, fell_back = subtitle_shaping.resolve_font(DEFAULT_FONT, "مرحبا")
    assert fell_back
    assert Path(font).name == "NotoNaskhArabic-Regular.ttf"


def test_font_with_arabic_glyphs_is_kept():
    assert subtitle_shaping.resolve_font(ARABIC_FONT, "مرحبا") == (ARABIC_FONT, False)


def test_missing_emoji_alone_does_not_switch_font():
    # When only an emoji is missing, keep the user's chosen font instead of switching
    # to the fallback font.
    assert subtitle_shaping.resolve_font(ARABIC_FONT, "مرحبا 😀") == (ARABIC_FONT, False)


def test_non_arabic_text_goes_to_moviepy_unchanged():
    calls = []

    def native(**kwargs):
        calls.append(kwargs)
        return "native clip"

    kwargs = dict(text="Hello", font=DEFAULT_FONT, font_size=60, color="white", stroke_width=2)
    assert subtitle_shaping.text_clip(native, **kwargs) == "native clip"
    assert calls == [kwargs]


def test_arabic_text_is_drawn_by_khatt():
    clip = shaped_clip("مرحبا بالعالم", stroke_color="black", stroke_width=3)
    assert isinstance(clip, ShapedTextClip)
    assert ink_width(clip) > 0


def test_never_uses_pillow_text_layout(monkeypatch):
    # Whether or not Pillow has Raqm, Arabic-script subtitles never go through
    # Pillow's text layout, so there is no double shaping and the result does not
    # vary between environments.
    def forbidden(*args, **kwargs):
        raise AssertionError("Pillow text layout must not be used for Arabic subtitles")

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", forbidden)
    monkeypatch.setattr(ImageDraw.ImageDraw, "multiline_text", forbidden)
    assert ink_width(shaped_clip("بِتَ مرحبا")) > 0


@pytest.mark.parametrize("font", [DEFAULT_FONT, ARABIC_FONT])
def test_vowel_marks_stay_on_their_letters(font):
    # Maintainer's repro: unshaped, the Kasra sticks out past the rightmost glyph
    # (width 107 -> 145 at 100px).
    plain = ink_box(shaped_clip("بت", font=font))
    marked = ink_box(shaped_clip("بِتَ", font=font))
    assert abs((marked[2] - marked[0]) - (plain[2] - plain[0])) <= 2
    # Vowel marks sit above and below the letters, so the ink only grows vertically.
    assert marked[1] < plain[1]
    assert marked[3] > plain[3]


def ink_runs(clip):
    """Count the contiguous inked column runs from left to right: a joined word is
    a single run."""
    columns = (clip.mask.get_frame(0) > 0.5).any(axis=0)
    starts = columns & ~np.concatenate(([False], columns[:-1]))
    return int(starts.sum())


@pytest.mark.parametrize("word", ["سسس", "ببب"])
def test_letters_join(word):
    # Unshaped (Pillow without Raqm), these letters are three separate glyphs; once
    # shaped they join into one run.
    assert ink_runs(shaped_clip(word)) == 1
    assert ink_runs(shaped_clip(" ".join(word))) == 3


def test_right_to_left_order():
    # Alef is a tall vertical stroke and Beh a short glyph: in right-to-left order,
    # Alef must be on the right.
    ink = shaped_clip("ا ب").mask.get_frame(0) > 0.5
    ys, xs = np.nonzero(ink)
    middle = (xs.min() + xs.max()) / 2
    right_height = np.ptp(ys[xs > middle])
    left_height = np.ptp(ys[xs <= middle])
    assert right_height > left_height


def strip_marks(line):
    return line.lstrip(RLM + LRM)


ARABIC_PARAGRAPH = "تمنح هذه الشهادة إلى الطالب المتميز تقديرا لجهوده الكبيرة في العام الدراسي"


def test_wrap_text_measures_shaped_arabic():
    wrapped, height = wrap_text(ARABIC_PARAGRAPH, 600, font=DEFAULT_FONT, fontsize=60)
    lines = wrapped.split("\n")
    assert len(lines) > 1
    # Lines break only at spaces; words are never split.
    assert " ".join(strip_marks(line) for line in lines).split() == ARABIC_PARAGRAPH.split()
    font, _ = subtitle_shaping.resolve_font(DEFAULT_FONT, ARABIC_PARAGRAPH)
    assert all(subtitle_shaping.text_width(line, font, 60) <= 600 for line in lines)
    assert height > 0


def test_arabic_wraps_by_shaped_width_even_without_raqm(monkeypatch):
    # Pillow on Windows has no Raqm: the Arabic width Pillow measures is that of
    # disconnected, reversed letters. Wrapping must still use the shaped width: no line
    # exceeds the limit, and each line is filled greedily.
    basic = functools.partial(ImageFont.truetype, layout_engine=ImageFont.Layout.BASIC)
    monkeypatch.setattr(vd.ImageFont, "truetype", basic)
    max_width = 420
    wrapped, height = wrap_text(ARABIC_PARAGRAPH, max_width, font=ARABIC_FONT, fontsize=48)
    lines = wrapped.split("\n")
    assert len(lines) > 1
    assert " ".join(strip_marks(line) for line in lines) == ARABIC_PARAGRAPH
    for line, following in zip(lines, lines[1:] + [None]):
        assert subtitle_shaping.text_width(line, ARABIC_FONT, 48) <= max_width
        if following is not None:
            longer = f"{line} {strip_marks(following).split()[0]}"
            assert subtitle_shaping.text_width(longer, ARABIC_FONT, 48) > max_width
    assert height == len(lines) * sum(ImageFont.truetype(ARABIC_FONT, 48).getmetrics())


def test_wrapped_lines_keep_their_paragraphs_direction():
    # Auto-wrapped lines keep the original paragraph direction: every line of a
    # right-to-left paragraph starts with RLM, and every line of a left-to-right
    # paragraph containing Arabic starts with LRM.
    rtl, _ = wrap_text("مرحبا بالعالم Khatt 2026 جديد " * 4, 300, font=ARABIC_FONT, fontsize=48)
    ltr, _ = wrap_text("Hello مرحبا world بالعالم " * 4, 300, font=ARABIC_FONT, fontsize=48)
    assert len(rtl.split("\n")) > 1 and len(ltr.split("\n")) > 1
    for line in rtl.split("\n"):
        assert line.startswith(RLM) and subtitle_shaping.is_rtl_paragraph(line)
    for line in ltr.split("\n"):
        assert line.startswith(LRM) and not subtitle_shaping.is_rtl_paragraph(line)


def test_hand_broken_lines_keep_their_own_direction():
    # Bilingual subtitles: one Arabic line and one English translation line, each
    # keeping its own direction.
    wrapped, _ = wrap_text("مرحبا بالعالم\nHello, world!", 900, font=ARABIC_FONT, fontsize=48)
    arabic_line, english_line = wrapped.split("\n")
    assert arabic_line == RLM + "مرحبا بالعالم"
    assert strip_marks(english_line) == "Hello, world!"
    assert not subtitle_shaping.is_rtl_paragraph(english_line)


def test_translation_lines_are_measured_as_khatt_draws_them(monkeypatch):
    # A subtitle containing Arabic letters is drawn entirely by khatt, so the English
    # translation line must also be measured with khatt.
    measured = []
    original = subtitle_shaping.text_width

    def spy(text, *args):
        measured.append(strip_marks(text))
        return original(text, *args)

    monkeypatch.setattr(subtitle_shaping, "text_width", spy)
    wrap_text("مرحبا\nHello, world!", 900, font=ARABIC_FONT, fontsize=48)
    assert "Hello, world!" in measured


def test_lines_are_measured_in_the_direction_they_render():
    # The second line wrapped from a right-to-left paragraph starts with English. The
    # width of a mixed line depends on its direction, so it must be measured in the
    # direction it renders in (right to left), not the one implied by the leading
    # English.
    word = "الاستـ" + "ـ" * 16 + "ـقبال"  # Stretched with Kashida to fill line one
    line = "Khatt 1.5 مرحبا بكم"
    rtl_width = subtitle_shaping.text_width(RLM + line, ARABIC_FONT, 48)
    ltr_width = subtitle_shaping.text_width(LRM + line, ARABIC_FONT, 48)
    assert rtl_width < ltr_width  # Precondition: measuring left to right is wider
    wrapped, _ = wrap_text(f"{word} {line}", rtl_width, font=ARABIC_FONT, fontsize=48)
    assert wrapped.split("\n") == [RLM + word, RLM + line]  # Line two fits exactly


def test_arabic_words_are_never_split_across_lines():
    # The line-start punctuation adjustment moves the last character of
    # the previous line to the next one; Arabic words must not be split that way, or
    # the joined letters would break apart.
    text = "مرحبا بالعالم الجميل ! نعم , هذا اختبار . للتأكد ؟ من النتيجة"
    words = set(text.split())
    for max_width in range(120, 600, 15):
        wrapped, _ = wrap_text(text, max_width, font=ARABIC_FONT, fontsize=48)
        assert {w for line in wrapped.split("\n") for w in strip_marks(line).split()} <= words


def test_non_arabic_wrapping_gets_no_direction_marks():
    for text in ("Hello world from ReelForge " * 4, "Good morning, everyone! " * 6):
        wrapped, _ = wrap_text(text, 300, font=DEFAULT_FONT, fontsize=48)
        assert RLM not in wrapped and LRM not in wrapped


def test_webui_font_check_judges_the_font_that_draws_arabic():
    # Pure Arabic: the fallback font supplies the glyphs, so the font is no longer
    # wrongly reported as unsupported.
    assert vd.subtitle_font_supports_text(DEFAULT_FONT, "مرحبا بالعالم")
    # Arabic mixed with another script: the fallback font draws the Arabic and the
    # selected font draws the rest, so both can be drawn.
    assert vd.subtitle_font_supports_text(MIXED_FONT, f"مرحبا {MIXED_TEXT}")
    # Indic text: the bundled Noto font for the script supplies the glyphs.
    assert vd.subtitle_font_supports_text(DEFAULT_FONT, "नमस्ते दुनिया")
    # A script with no bundled fallback font (Bengali) is still reported.
    vietnamese_only = str(FONT_DIR / "BeVietnamPro-Medium.ttf")
    assert not vd.subtitle_font_supports_text(vietnamese_only, "নমস্কার")


class FakeAudio:
    duration = 3

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def close(self):
        pass

    def with_effects(self, _effects):
        return self


def render_subtitled_video(subtitles, frame_at=None, font_dir=None, **param_overrides):
    """Run generate_video's subtitle flow with a real ColorClip and return the frame
    at the given time plus the renderer calls."""
    params = vd.VideoParams(
        video_subject="test",
        video_aspect="9:16",
        subtitle_enabled=True,
        font_name=param_overrides.pop("font_name", "NotoSans-Bold.ttf"),
        font_size=60,
        stroke_width=2,
        bgm_type="",
        **param_overrides,
    )
    srt = "".join(
        f"{index}\n00:00:0{index - 1},000 --> 00:00:0{index},000\n{text}\n\n"
        for index, text in enumerate(subtitles, start=1)
    )
    frames = []

    def write(clip, *_args, **_kwargs):
        # generate_video closes the composite video after returning, so grab the
        # frame while it is being written.
        if frame_at is not None:
            frames.append(clip.get_frame(frame_at))

    with tempfile.TemporaryDirectory() as tmp_dir:
        subtitle_path = Path(tmp_dir) / "subtitle.srt"
        subtitle_path.write_text(srt, encoding="utf-8")
        source = ColorClip((1080, 1920), color=(20, 30, 60), duration=len(subtitles))
        with (
            patch.object(vd, "_open_video_clip_quietly", return_value=source),
            patch.object(vd, "AudioFileClip", return_value=FakeAudio()),
            patch.object(vd, "TextClip", wraps=TextClip) as moviepy_renderer,
            patch.object(
                subtitle_shaping, "ShapedTextClip", wraps=ShapedTextClip
            ) as khatt_renderer,
            patch.object(vd, "_write_videofile_with_codec_fallback", side_effect=write),
            patch.object(vd, "_get_configured_video_codec", return_value="libx264"),
            patch.object(vd.utils, "font_dir", return_value=font_dir or str(FONT_DIR)),
        ):
            vd.generate_video(
                video_path="combined.mp4",
                audio_path="voice.mp3",
                subtitle_path=str(subtitle_path),
                output_file=str(Path(tmp_dir) / "final.mp4"),
                params=params,
            )
    return (frames[0] if frames else None), moviepy_renderer, khatt_renderer


def subtitle_calls(renderer):
    """The create_text_clip calls that actually draw subtitles (with color and size).

    Excludes SubtitlesClip's probe calls through make_textclip, and the measuring calls
    the no-background style makes to get the natural height of Arabic subtitles.
    """
    return [
        call for call in renderer.call_args_list if "size" in call.kwargs and "color" in call.kwargs
    ]


STYLES = [
    {},
    {"text_background_color": "#000000"},
    {"text_background_color": "#000000", "rounded_subtitle_background": True},
]
STYLE_IDS = ["no-background", "background", "rounded-background"]


@pytest.mark.parametrize("overrides", STYLES, ids=STYLE_IDS)
def test_only_arabic_subtitles_go_through_khatt(overrides):
    subtitles = ["Hello world", "مرحبا بالعالم", "Good morning"]
    frame, moviepy_renderer, khatt_renderer = render_subtitled_video(
        subtitles, frame_at=1.5, **overrides
    )
    khatt_calls = subtitle_calls(khatt_renderer)
    moviepy_calls = subtitle_calls(moviepy_renderer)
    assert [call.kwargs["text"] for call in khatt_calls] == [RLM + "مرحبا بالعالم"]
    assert all(call.kwargs["font"] == FALLBACK_FONT for call in khatt_calls)
    # Calls for other languages are exactly as before: original font, original text,
    # no direction marks. (On Windows, generate_video replaces backslashes in the font
    # path with forward slashes, so compare as Path.)
    assert [call.kwargs["text"] for call in moviepy_calls] == ["Hello world", "Good morning"]
    assert all(Path(call.kwargs["font"]) == FONT_DIR / "NotoSans-Bold.ttf" for call in moviepy_calls)
    assert (frame >= 250).all(axis=2).any()  # White text drawn during the Arabic cue


def test_rounded_background_fits_the_shaped_arabic_text():
    _, _, khatt_renderer = render_subtitled_video(
        ["مرحبا بالعالم"], text_background_color="#000000", rounded_subtitle_background=True
    )
    (call,) = subtitle_calls(khatt_renderer)
    pad_x = int(60 * 0.4)
    expected = subtitle_shaping.text_width(call.kwargs["text"], FALLBACK_FONT, 60) + 2 * pad_x
    assert call.kwargs["size"][0] == expected  # Shaped width, not the missing-glyph width


@pytest.mark.parametrize("overrides", STYLES, ids=STYLE_IDS)
def test_quranic_pause_marks_are_not_clipped(overrides):
    # Amiri's pause marks rise above the font's ascender; the fixed height of the
    # no-background style must not clip them (khatt emits TextOverflowWarning when
    # clipping, which this file treats as a failure).
    # This verse needs 152px of height at 60px with a 2px stroke, but the formula
    # gives only 147px.
    render_subtitled_video(
        ["وَٱلضُّحَىٰ ۖ وَٱلَّيْلِ إِذَا سَجَىٰ ۗ"],
        font_dir=KHATT_FONT_DIR,
        font_name="Amiri-Regular.ttf",
        **overrides,
    )


def test_make_textclip_routes_arabic_through_khatt():
    # SubtitlesClip probes the first subtitle with make_textclip.
    _, moviepy_renderer, khatt_renderer = render_subtitled_video(["مرحبا", "Hello"])
    probes = [call for call in khatt_renderer.call_args_list if "size" not in call.kwargs]
    assert probes and all(call.kwargs["font"] == FALLBACK_FONT for call in probes)
    # MoviePy itself probes with "T" for a transparent mask; apart from that, no
    # Arabic text may be handed to MoviePy.
    moviepy_probes = [c for c in moviepy_renderer.call_args_list if "size" not in c.kwargs]
    assert {call.kwargs["text"] for call in moviepy_probes} <= {"T"}


def test_one_arabic_font_for_the_whole_video(monkeypatch):
    # Rubik has Arabic letters but not the Urdu ے: all Arabic subtitles in the video
    # switch to the fallback font instead of alternating between two fonts per cue,
    # and wrapping is measured with that font too.
    measured_fonts = set()
    original = subtitle_shaping.text_width

    def spy(text, font, size, *args):
        measured_fonts.add(font)
        return original(text, font, size, *args)

    monkeypatch.setattr(subtitle_shaping, "text_width", spy)
    _, _, khatt_renderer = render_subtitled_video(
        ["مرحبا", "پاکستان ے"], font_dir=KHATT_FONT_DIR, font_name="Rubik-Regular.ttf"
    )
    calls = subtitle_calls(khatt_renderer)
    assert len(calls) == 2
    assert {call.kwargs["font"] for call in calls} == {FALLBACK_FONT}
    assert measured_fonts == {FALLBACK_FONT}


def test_user_font_with_arabic_glyphs_is_used():
    _, _, khatt_renderer = render_subtitled_video(
        ["مرحبا", "سلام"], font_dir=KHATT_FONT_DIR, font_name="Rubik-Regular.ttf"
    )
    assert {Path(call.kwargs["font"]) for call in subtitle_calls(khatt_renderer)} == {
        Path(KHATT_FONT_DIR) / "Rubik-Regular.ttf"
    }


def warnings_while(render):
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        render()
    finally:
        logger.remove(sink)
    return messages


def test_font_fallback_is_logged_once_per_video():
    messages = warnings_while(
        lambda: [render_subtitled_video(["مرحبا", "بالعالم", "سلام"]) for _ in range(2)]
    )
    fallback = f"using {subtitle_shaping.FALLBACK_FONT}"
    assert sum(fallback in message for message in messages) == 2  # Once per video


@pytest.mark.filterwarnings("ignore::khatt.UnsupportedCharacterWarning")
def test_characters_no_font_can_draw_are_reported():
    # Characters that neither the fallback nor the selected font has (an emoji here)
    # are skipped, and the log must say so.
    messages = warnings_while(lambda: render_subtitled_video(["مرحبا 😀 Hello"]))
    skipped = [message for message in messages if "skipped" in message]
    assert skipped and all("😀" in message and "H" not in message for message in skipped)


@pytest.mark.filterwarnings("error::khatt.UnsupportedCharacterWarning")
def test_mixed_arabic_cue_keeps_the_other_script():
    # Reported by the maintainer in #1698: another script in the same cue was skipped
    # by the fallback font. Now it is drawn by the selected font, and it renders
    # exactly the same as when drawn with that font alone.
    clip = shaped_clip(MIXED_CUE, font=MIXED_FONT)
    other = ShapedTextClip(text=MIXED_TEXT, font=MIXED_FONT, font_size=100, color="white")
    other_width = ink_width(other)
    # In a right-to-left paragraph the other script sits left of the Arabic, so these
    # characters are at the far left of the frame.
    left = clip.mask.get_frame(0)[:, :other_width] > 0.5
    alone = other.mask.get_frame(0) > 0.5
    rows = np.nonzero(left.any(axis=1))[0]
    alone_rows = np.nonzero(alone.any(axis=1))[0]
    assert np.array_equal(
        left[rows.min() : rows.max() + 1],
        alone[alone_rows.min() : alone_rows.max() + 1, :other_width],
    )
    # The Arabic is still shaped by the fallback font, with unchanged width, right
    # after the other script.
    arabic = shaped_clip("مرحبا بالعالم", font=MIXED_FONT)
    assert ink_width(clip) > other_width + ink_width(arabic)


@pytest.mark.filterwarnings("error::khatt.UnsupportedCharacterWarning")
@pytest.mark.parametrize("overrides", STYLES, ids=STYLE_IDS)
def test_mixed_cue_in_a_video_draws_the_other_script_with_the_selected_font(overrides):
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        frame, _, khatt_renderer = render_subtitled_video(
            [MIXED_CUE], frame_at=0.5, font_name="NotoSans-Bold.ttf", **overrides
        )
    finally:
        logger.remove(sink)
    (call,) = subtitle_calls(khatt_renderer)
    assert call.kwargs["font"] == FALLBACK_FONT
    assert [Path(font) for font in call.kwargs["fallback_fonts"]] == [Path(MIXED_FONT)]
    assert not any("skipped" in message for message in messages)
    assert (frame >= 250).all(axis=2).any()
    if overrides.get("rounded_subtitle_background"):
        # The rounded background width includes the other script too.
        text_w = subtitle_shaping.text_width(
            call.kwargs["text"], FALLBACK_FONT, 60, call.kwargs["fallback_fonts"]
        )
        assert call.kwargs["size"][0] == text_w + 2 * int(60 * 0.4)


def test_wrapping_a_mixed_cue_measures_the_other_script():
    wrapped, _ = wrap_text(MIXED_CUE * 3, 500, font=MIXED_FONT, fontsize=60)
    for line in wrapped.split("\n"):
        width = subtitle_shaping.text_width(line, FALLBACK_FONT, 60, [MIXED_FONT])
        assert width <= 500


def test_wrap_text_leaves_other_languages_alone(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("non-Arabic subtitles must be measured as before")

    monkeypatch.setattr(subtitle_shaping, "text_width", forbidden)
    wrapped, _ = wrap_text("Hello world " * 20, 600, font=DEFAULT_FONT, fontsize=60)
    assert len(wrapped.split("\n")) > 1
