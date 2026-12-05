"""Shaping adapter for Arabic-script and Indic-script subtitles.

Arabic-script languages such as Arabic, Persian and Urdu only display correctly when
glyphs are first chosen by context and joined, then laid out right to left; vowel marks
must also be positioned on their base letters by OpenType rules. Pillow only shapes
text when built with Raqm, and common installs such as on Windows lack Raqm, so letters
come out disconnected, in reversed order, with misplaced vowel marks.

Indic scripts (Devanagari for Hindi and Marathi, Tamil, Telugu, Kannada, Malayalam
and their relatives) have the same problem without Raqm: vowel signs land on the wrong
side of their consonant and conjuncts fall apart into separate letters.

Here, subtitles containing Arabic or Indic script are measured and drawn by khatt
(HarfBuzz shaping + FreeType rasterization, bundled in the wheel with no system library
dependency); khatt never calls Pillow's text layout, so the result is the same whether
or not Pillow has Raqm, and text is never shaped twice. Other languages still go
through MoviePy's native TextClip, so their rendering is unchanged.
"""

from __future__ import annotations

import os
import unicodedata
from collections.abc import Iterable

import khatt
from khatt.fonts import font_path as khatt_font_path
from khatt.video import TextClip as ShapedTextClip
from loguru import logger

from app.utils import utils

# Unicode blocks for the Arabic script: Arabic, Supplement, Extended-A/B and
# Presentation Forms-A/B (excluding the U+FEFF byte order mark).
_ARABIC_SCRIPT_RANGES = (
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x0870, 0x089F),
    (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFC),
)

# Direction marks: invisible, they only set the paragraph direction of a line of text.
RLM = "\u200f"
LRM = "\u200e"

# None of the project's bundled fonts contain Arabic glyphs. When the selected font
# lacks them, fall back to khatt's bundled Noto Naskh Arabic (SIL OFL 1.1), which
# covers Arabic, Persian and Urdu.
FALLBACK_FONT = "noto-naskh"

# Unicode blocks of the Indic (Brahmic) scripts, all written left to right.
_INDIC_SCRIPT_RANGES = {
    "devanagari": ((0x0900, 0x097F), (0xA8E0, 0xA8FF)),
    "bengali": ((0x0980, 0x09FF),),
    "gurmukhi": ((0x0A00, 0x0A7F),),
    "gujarati": ((0x0A80, 0x0AFF),),
    "oriya": ((0x0B00, 0x0B7F),),
    "tamil": ((0x0B80, 0x0BFF),),
    "telugu": ((0x0C00, 0x0C7F),),
    "kannada": ((0x0C80, 0x0CFF),),
    "malayalam": ((0x0D00, 0x0D7F),),
}

# Noto Sans fallback families for Indic scripts, looked up in resource/fonts as
# "<family>-Regular.ttf" / "<family>-Bold.ttf" (SIL OFL 1.1, see Noto-OFL.txt). Only
# fonts that are present are used, so another script's font can simply be dropped in.
_INDIC_FALLBACK_FAMILIES = {
    "devanagari": "NotoSansDevanagari",
    "bengali": "NotoSansBengali",
    "gurmukhi": "NotoSansGurmukhi",
    "gujarati": "NotoSansGujarati",
    "oriya": "NotoSansOriya",
    "tamil": "NotoSansTamil",
    "telugu": "NotoSansTelugu",
    "kannada": "NotoSansKannada",
    "malayalam": "NotoSansMalayalam",
}

# The Noto Indic fonts contain no Latin letters, so English words inside an Indic
# subtitle are drawn with the selected font, or with Noto Sans as a last resort.
_LATIN_FALLBACK_FAMILY = "NotoSans"
_BOLD_NAME_HINTS = ("bold", "black", "heavy", "medium", "semibold")


def _is_arabic_char(char: str) -> bool:
    # Only consider letters, marks and symbols (L/M/S categories): the Arabic comma,
    # question mark and Arabic-Indic digits are also shared by Dhivehi (Thaana),
    # Syriac and N'Ko, so they cannot be used to identify Arabic script.
    return unicodedata.category(char)[0] in "LMS" and any(
        start <= ord(char) <= end for start, end in _ARABIC_SCRIPT_RANGES
    )


def _indic_script(char: str) -> str | None:
    """The Indic script of a letter, mark or digit, or None."""
    if unicodedata.category(char)[0] not in "LMN":
        return None
    code = ord(char)
    for script, ranges in _INDIC_SCRIPT_RANGES.items():
        if any(start <= code <= end for start, end in ranges):
            return script
    return None


def _shaping_script(char: str) -> str | None:
    """Return "arabic", an Indic script name, or None if Pillow can draw it."""
    if _is_arabic_char(char):
        return "arabic"
    return _indic_script(char)


def _shaping_scripts(text: str) -> list[str]:
    """Scripts in ``text`` that need shaping, in order of first appearance."""
    return list(dict.fromkeys(filter(None, map(_shaping_script, text or ""))))


def needs_shaping(text: str | None) -> bool:
    """Whether the text contains Arabic-script or Indic-script letters that need
    shaping."""
    return any(_shaping_script(char) for char in text or "")


def _bundled_font(family: str, font_path: str) -> str | None:
    """Path of a bundled ``family`` font whose weight matches the selected font."""
    name = os.path.basename(font_path or "").lower()
    bold = any(hint in name for hint in _BOLD_NAME_HINTS)
    weights = ("Bold", "Regular") if bold else ("Regular", "Bold")
    for weight in weights:
        candidate = os.path.join(utils.font_dir(), f"{family}-{weight}.ttf")
        if os.path.isfile(candidate):
            return candidate
    return None


def _script_fallback_font(script: str, font_path: str) -> str | None:
    """Fallback font that can draw ``script``, or None if none is installed."""
    if script == "arabic":
        return str(khatt_font_path(FALLBACK_FONT))
    family = _INDIC_FALLBACK_FAMILIES.get(script)
    return _bundled_font(family, font_path) if family else None


def is_rtl_paragraph(text: str) -> bool:
    """Paragraph direction from its first strong character (Unicode bidi P2/P3)."""
    for char in text:
        direction = unicodedata.bidirectional(char)
        if direction in ("R", "AL"):
            return True
        if direction == "L":
            return False
    return False


def direction_mark(text: str) -> str:
    """Direction mark matching the paragraph direction of ``text``.

    khatt treats each line as a separate paragraph and determines its direction from
    the first strong directional character of the line. Automatically wrapped lines
    must keep the direction of the original paragraph, otherwise lines starting with
    English or digits get their word order reversed, so this mark is prepended to
    every line.
    """
    return RLM if is_rtl_paragraph(text) else LRM


def resolve_font(font_path: str, text: str) -> tuple[str, bool]:
    """Return the font file actually used to draw ``text`` and whether it fell back.

    Fall back only when the selected font lacks the glyphs of a script that needs
    shaping (Arabic or Indic); if it only lacks other characters such as emoji, keep
    the user's chosen font and let khatt skip them as usual and log a warning.
    """
    try:
        missing = khatt.missing_characters(text, font_path)
    except (KeyError, ValueError) as exc:
        # Keep subtitles readable even if the font file is missing or khatt cannot
        # read it.
        scripts = _shaping_scripts(text) or ["arabic"]
        fallback = _script_fallback_font(scripts[0], font_path) or str(
            khatt_font_path(FALLBACK_FONT)
        )
        logger.warning(f"cannot check subtitle font glyphs, using {fallback}: {exc}")
        return fallback, True
    for script in _shaping_scripts("".join(missing)):
        fallback = _script_fallback_font(script, font_path)
        if fallback:
            return fallback, True
    return font_path, False


def fallback_fonts(shaped_font: str, font_path: str) -> list[str]:
    """Fonts used for characters ``shaped_font`` cannot draw in shaped subtitles.

    When a fallback font is used, characters in the same subtitle that it lacks
    (e.g. English words inside a Hindi subtitle) are still drawn with the user's
    chosen font; khatt falls back run by run per character, so no characters are lost.
    When an Indic font draws the subtitles, the other installed Indic fonts follow,
    because one font is chosen per video (see :func:`video_font`) and a video may mix
    scripts, e.g. Hindi and Tamil subtitles. Noto Sans comes last for Latin text,
    because the Noto Indic fonts have no Latin letters and the user may have picked
    one of them as the subtitle font.
    """
    fonts = []
    if font_path and shaped_font != font_path:
        try:
            khatt_font_path(font_path)
        except (KeyError, ValueError):
            pass  # selected font is unreadable; resolve_font already warned
        else:
            fonts.append(font_path)
    if _indic_family(shaped_font):
        extras = [
            _bundled_font(family, font_path)
            for family in _INDIC_FALLBACK_FAMILIES.values()
        ]
        extras.append(_bundled_font(_LATIN_FALLBACK_FAMILY, font_path))
        for extra in extras:
            if extra and extra != shaped_font and extra not in fonts:
                fonts.append(extra)
    return fonts


def _indic_family(font_path: str) -> bool:
    """Whether ``font_path`` is one of the bundled Noto Indic fonts (no Latin glyphs)."""
    name = os.path.basename(font_path or "")
    return any(
        name.startswith(f"{family}-") for family in _INDIC_FALLBACK_FAMILIES.values()
    )


def video_font(font_path: str, subtitles: Iterable[str]) -> str:
    """Pick one font for all shaped (Arabic or Indic script) subtitles of a video.

    If each subtitle chose its own font, subtitles in the same video could switch back
    and forth between two fonts, so the font is chosen once from all subtitles; the
    font fallback and undrawable characters are each reported only once.
    """
    text = "".join(subtitle for subtitle in subtitles if needs_shaping(subtitle))
    if not text:
        return font_path
    font, fell_back = resolve_font(font_path, text)
    if fell_back:
        scripts = _shaping_scripts(text)
        if "arabic" in scripts:
            logger.warning(
                f"subtitle font has no Arabic-script glyphs, using {FALLBACK_FONT} "
                f"for Arabic-script subtitles: {font_path}"
            )
        else:
            # Expected for Indian-language videos: the default font is Latin-only
            # and the bundled Noto font for the script takes over.
            logger.info(
                f"using {os.path.basename(font)} for {', '.join(scripts)} subtitles"
            )
    skipped = khatt.missing_characters(
        text, font, fallback_fonts=fallback_fonts(font, font_path)
    )
    if skipped:
        # E.g. emoji: neither the fallback font nor the selected font has these
        # glyphs, so they are skipped when drawing.
        logger.warning(
            "characters in shaped subtitles that the subtitle fonts cannot "
            f"draw are skipped: {''.join(skipped[:20])}"
        )
    return font


def supports_text(font_path: str, text: str) -> bool:
    """Whether the font(s) drawing ``text`` (fallback plus selected font if needed) can
    draw all of its characters."""
    font, _ = resolve_font(font_path, text)
    return not khatt.missing_characters(
        text, font, fallback_fonts=fallback_fonts(font, font_path)
    )


def text_width(
    text: str, font_path: str, font_size: int, fallbacks: Iterable[str] = ()
) -> int:
    """Measure single-line text width in pixels from the actual shaped glyphs.

    For ``fallbacks`` see :func:`fallback_fonts`.
    """
    left, _, right, _ = khatt.text_bbox(
        text, font=font_path, size_px=int(font_size), fallback_fonts=list(fallbacks)
    )
    return right - left


def text_clip(native, *, shaped_font: str | None = None, **kwargs):
    """Create a subtitle TextClip: khatt draws Arabic/Indic text, ``native`` the rest.

    ``native`` is the MoviePy ``TextClip`` used by the caller; text without Arabic or
    Indic script is passed to it unchanged, exactly as before this change. The other parameters
    match MoviePy 2.2's ``TextClip``. ``shaped_font`` is the font used to draw
    shaped text (see :func:`video_font`); if omitted it is determined from
    ``font`` and this text, and characters it cannot draw are drawn with ``font``.
    """
    text = kwargs.get("text")
    if not needs_shaping(text):
        return native(**kwargs)
    font = kwargs.get("font") or ""
    if shaped_font is None:
        shaped_font, _ = resolve_font(font, text)
    return ShapedTextClip(
        **{**kwargs, "font": shaped_font},
        fallback_fonts=fallback_fonts(shaped_font, font),
    )
