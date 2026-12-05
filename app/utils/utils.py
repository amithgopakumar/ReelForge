import json
import math
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from loguru import logger

from app import paths
from app.models import const


def get_response(status: int, data: Any = None, message: str = ""):
    obj = {
        "status": status,
    }
    if data is not None:
        obj["data"] = data
    if message:
        obj["message"] = message
    return obj


def to_json(obj):
    try:
        # Define a helper function to handle different types of objects
        def serialize(o):
            # If the object is a serializable type, return it directly
            if isinstance(o, (int, float, bool, str)) or o is None:
                return o
            # If the object is binary data, convert it to a base64-encoded string
            elif isinstance(o, bytes):
                return "*** binary data ***"
            # If the object is a dictionary, recursively process each key-value pair
            elif isinstance(o, dict):
                return {k: serialize(v) for k, v in o.items()}
            # If the object is a list or tuple, recursively process each element
            elif isinstance(o, (list, tuple)):
                return [serialize(item) for item in o]
            # If the object is a custom type, attempt to return its __dict__ attribute
            elif hasattr(o, "__dict__"):
                return serialize(o.__dict__)
            # Return None for other cases (or choose to raise an exception)
            else:
                return None

        # Use the serialize function to process the input object
        serialized_obj = serialize(obj)

        # Serialize the processed object into a JSON string
        return json.dumps(serialized_obj, ensure_ascii=False, indent=4)
    except Exception as e:
        logger.error(f"failed to serialize object to json: {str(e)}")
        return None


def get_uuid(remove_hyphen: bool = False):
    u = str(uuid4())
    if remove_hyphen:
        u = u.replace("-", "")
    return u


_CLIP_SPEED_MIN = 0.5
_CLIP_SPEED_MAX = 2.0


def normalize_clip_speed(value, default: float = 1.0) -> float:
    """Normalize clip playback speed into the safe range the WebUI supports."""
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return default

    # NaN slips past ordinary comparisons and propagates when MoviePy computes the
    # duration; infinity is not valid user input either. Both fall back to the
    # default, so neither the API nor direct internal calls can produce an invalid
    # timeline. Zero and negative values cannot represent a normal playback speed
    # either.
    if not math.isfinite(speed) or speed <= 0:
        return default

    return min(max(speed, _CLIP_SPEED_MIN), _CLIP_SPEED_MAX)


def root_dir():
    return str(paths.runtime_root())


def storage_dir(sub_dir: str = "", create: bool = False):
    d = str(paths.storage_root())
    if sub_dir:
        d = os.path.join(d, sub_dir)
    if create:
        os.makedirs(d, exist_ok=True)

    return d


def resource_dir(sub_dir: str = ""):
    return str(paths.resource_directory(sub_dir))


def task_dir(sub_dir: str = ""):
    d = os.path.join(storage_dir(), "tasks")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    os.makedirs(d, exist_ok=True)
    return d


def font_dir(sub_dir: str = ""):
    d = resource_dir("fonts")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    os.makedirs(d, exist_ok=True)
    return d


def song_dir(sub_dir: str = ""):
    d = resource_dir("songs")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    os.makedirs(d, exist_ok=True)
    return d


def public_dir(sub_dir: str = ""):
    d = resource_dir("public")
    if sub_dir:
        d = os.path.join(d, sub_dir)
    os.makedirs(d, exist_ok=True)
    return d


def get_ffmpeg_binary() -> str:
    """
    Resolve the FFmpeg executable the current process should use.

    Why this exists:
    1. Video encoding, silent audio generation and pydub audio transcoding all depend
       on FFmpeg;
    2. Windows portable packages, Docker and custom install directories often have
       inconsistent PATHs;
    3. Resolving it in one place gives every caller the same priority order, reducing
       field issues where one code path works and another cannot find FFmpeg.

    Priority:
    1. IMAGEIO_FFMPEG_EXE: the explicit setting defined by MoviePy/imageio;
    2. ffmpeg on the system PATH;
    3. the bundled binary provided by the imageio-ffmpeg dependency;
    4. the string "ffmpeg" as a last resort, letting subprocess surface a more specific
       error at runtime.
    """
    configured_ffmpeg = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if configured_ffmpeg:
        # Expand the home-directory shorthand ("~") and any
        # environment-variable references ("$VAR" / "${VAR}") before
        # handing the value to subprocess. The check_ffmpeg_ready
        # probe and every FFmpeg call would otherwise fail on the
        # first run for any user who set the variable to a path
        # under their home directory. Absolute paths are unaffected.
        expanded_ffmpeg = os.path.expanduser(os.path.expandvars(configured_ffmpeg))
        if expanded_ffmpeg != configured_ffmpeg:
            # MoviePy/imageio-ffmpeg read IMAGEIO_FFMPEG_EXE directly
            # from os.environ, so write the expanded path back before
            # MoviePy resolves it; otherwise the pre-check passes but
            # ColorClip.write_videofile() still fails with
            # FileNotFoundError on the raw value (issue #1662).
            os.environ["IMAGEIO_FFMPEG_EXE"] = expanded_ffmpeg
        return expanded_ffmpeg

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled_ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled_ffmpeg:
            return bundled_ffmpeg
    except Exception as exc:
        logger.warning(f"failed to resolve bundled ffmpeg binary: {str(exc)}")

    return "ffmpeg"


_FFMPEG_INSTALL_HINT = (
    "Install FFmpeg on your system, or set app.ffmpeg_path in config.toml to "
    "the full path of an ffmpeg executable (e.g. downloaded from "
    "https://www.gyan.dev/ffmpeg/builds/)."
)


def check_ffmpeg_ready(timeout: int = 10) -> bool:
    """
    Probe whether FFmpeg is usable before video generation actually starts.

    Why this exists:
    Previously a missing or broken FFmpeg only surfaced during steps such as video
    composition or silent audio track generation, as
    ``RuntimeError: No ffmpeg exe could be found`` or a subprocess error. Users often
    saw this error for the first time only after the task had run more than halfway,
    and the error itself pointed to no solution. This probe runs once, early, in the
    shared task pipeline (``_run_pipeline`` in app/services/task.py) and gives an
    actionable English message as soon as possible (matching the wording of other
    logger.warning calls in the project). The API, CLI and WebUI all go through this
    pipeline, so the check applies to all three paths.

    It makes a single lightweight ``-version`` call and never triggers a download or
    changes the main flow. Callers must treat the return value as a hard precondition:
    the pinned imageio-ffmpeg==0.6.0 does not download a working binary on demand, so
    a failed check must stop the stages that need FFmpeg right away instead of letting
    them run until video composition fails.
    """
    ffmpeg_bin = get_ffmpeg_binary()
    try:
        completed = subprocess.run(
            [ffmpeg_bin, "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
    except FileNotFoundError:
        logger.warning(
            f"no usable ffmpeg executable found (tried: {ffmpeg_bin}). "
            f"{_FFMPEG_INSTALL_HINT}"
        )
        return False
    except Exception as exc:
        logger.warning(
            f"failed to probe ffmpeg ({ffmpeg_bin}): {exc}. {_FFMPEG_INSTALL_HINT}"
        )
        return False

    if completed.returncode != 0:
        logger.warning(
            f"ffmpeg ({ffmpeg_bin}) probe exited with status {completed.returncode}; "
            f"video generation may fail later. {_FFMPEG_INSTALL_HINT}"
        )
        return False

    logger.info(f"ffmpeg check passed, using: {ffmpeg_bin}")
    return True


def time_convert_seconds_to_hmsm(seconds) -> str:
    # Round once to whole milliseconds and derive every field from that value.
    # Truncating float products such as 2.01 * 1000 == 2009.999... wrote cue
    # boundaries one millisecond early.
    total_milliseconds = int(round(seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return "{:02d}:{:02d}:{:02d},{:03d}".format(hours, minutes, seconds, milliseconds)


def text_to_srt(idx: int, msg: str, start_time: float, end_time: float) -> str:
    start_time = time_convert_seconds_to_hmsm(start_time)
    end_time = time_convert_seconds_to_hmsm(end_time)
    srt = """%d
%s --> %s
%s
        """ % (
        idx,
        start_time,
        end_time,
        msg,
    )
    return srt


# Thai and Lao letters, vowel signs and tone marks. The repetition marks ๆ and ໆ
# and the abbreviation marks ฯ and ຯ are left out: a space next to them is inside
# a sentence, as in "เด็ก ๆ ชอบ" and "กรุงเทพฯ เป็น".
_THAI_OR_LAO_LETTER = (
    r"[\u0E01-\u0E2E\u0E30-\u0E3A\u0E40-\u0E45\u0E47-\u0E4E"
    r"\u0E81-\u0EAE\u0EB0-\u0EBD\u0EC0-\u0EC4\u0EC8-\u0ECE\u0EDC-\u0EDF]"
)
# Thai and Lao separate sentences with a space instead of a full stop. A space
# next to a number or a word in Latin letters is part of the sentence.
_THAI_OR_LAO_SENTENCE_SPACE = re.compile(
    rf"(?<={_THAI_OR_LAO_LETTER})\s+(?={_THAI_OR_LAO_LETTER})"
)
# Titles that stand before a name, as in "Mr. Smith", "Dr. Walker" and "Mt. Everest". "St." and
# "Jr." are left out: they can end a sentence, as in "Our shop is on Main St. We open at 9."
_TITLE_BEFORE_NAME = re.compile(r"(?<!\w)(?:Mr|Mrs|Ms|Dr|Prof|Mt)$")
# Brackets that close text before them wherever they stand.
_CLOSING_BRACKETS = ")]}"
# The mark that opens the quotation a closing quote mark closes. A straight quote mark opens
# and closes with the same character. « and », “ and „ and ‘ and ‚ can each close the other:
# French opens with « and German with », and English opens with “ and German with „.
_QUOTE_OPENERS = {
    '"': '"', "'": "'", "”": "“", "’": "‘", "»": "«", "«": "»", "“": "„", "‘": "‚",
}
_BOTH_WAYS_QUOTE_MARKS = "«»“‘"
_TRACKED_QUOTE_MARKS = frozenset(_QUOTE_OPENERS) | frozenset(_QUOTE_OPENERS.values())
_SPACES_BEFORE_GUILLEMET = " \u00a0\u202f"
_SINGLE_CHARACTER_PUNCTUATIONS = frozenset(p for p in const.PUNCTUATIONS if len(p) == 1)


def _is_word_character(char):
    return char.isalnum() or char == "_"


def _track_quote(open_quotes, s, index):
    """
    Note the quote mark at ``s[index]``: ``open_quotes`` counts the quotations still open.

    An apostrophe inside a word, as in "don't" and "it’s", is no quote mark, and neither is
    one after a word when no quotation is open, as in "the dogs' toys". A curly closing mark
    with no quotation open for it opens nothing and closes nothing.
    """
    char = s[index]
    after_word = index > 0 and _is_word_character(s[index - 1])
    if char in ("'", "’") and after_word:
        if index < len(s) - 1 and _is_word_character(s[index + 1]):
            return
        if char == "'" and not open_quotes.get("'", 0):
            return
    opener = _QUOTE_OPENERS.get(char)
    if opener is None:
        open_quotes[char] = open_quotes.get(char, 0) + 1
    elif opener == char:
        open_quotes[char] = 1 - open_quotes.get(char, 0)
    elif open_quotes.get(opener, 0):
        open_quotes[opener] -= 1
    elif char in _BOTH_WAYS_QUOTE_MARKS:
        open_quotes[char] = open_quotes.get(char, 0) + 1


def _end_of_closing_marks(s, start, open_quotes):
    """
    Return the index after the closing brackets and quote marks that start at ``start``.

    A quote mark closes a quotation only when one is open for it, wherever the quotation
    began: in ``He said:" Go now!" Then left.`` the first quote mark opens the quotation, and
    the second closes it. The quotations that these marks close are closed in ``open_quotes``.
    """
    end = start
    while end < len(s):
        char = s[end]
        if char in _CLOSING_BRACKETS:
            end += 1
            continue
        if (
            char in _SPACES_BEFORE_GUILLEMET
            and s[end + 1 : end + 2] == "»"
            and open_quotes.get("«", 0)
        ):
            # French sets a space before the closing guillemet: « Pas de panique. »
            end += 1
            continue
        opener = _QUOTE_OPENERS.get(char)
        if opener is None or not open_quotes.get(opener, 0):
            break
        open_quotes[opener] -= 1
        end += 1
    return end


def split_string_by_punctuations(s, *, split_thai_and_lao_sentences=True):
    result = []
    txt = ""
    if split_thai_and_lao_sentences:
        # A space that ends a Thai or Lao sentence ends the line like a line break.
        s = _THAI_OR_LAO_SENTENCE_SPACE.sub("\n", s)

    previous_char = ""
    next_char = ""
    skip_until = 0
    # The quotations still open, so that a quote mark closes the quotation that a comma or a
    # stop split into several lines. A line break ends them.
    open_quotes = {}
    for i in range(len(s)):
        if i < skip_until:
            continue
        char = s[i]
        if char == "\n":
            result.append(txt.strip())
            txt = ""
            open_quotes.clear()
            continue

        if i > 0:
            previous_char = s[i - 1]
        if i < len(s) - 1:
            next_char = s[i + 1]

        if char == "." and previous_char.isdigit() and next_char.isdigit():
            # # In the case of "withdraw 10,000, charged at 2.5% fee", the dot in "2.5" should not be treated as a line break marker
            txt += char
            continue

        if char == "." and previous_char.isalpha() and next_char.isalpha():
            # Edge TTS reads "U.S.", "e.g.", "9 a.m." and "example.com" as one word each.
            txt += char
            continue

        if char == "." and previous_char.isalpha() and next_char.isdigit():
            # Edge TTS usually returns "No.1", "Vol.2" and "Fig.3" as one word.
            txt += char
            continue

        if char == "." and next_char == " " and _TITLE_BEFORE_NAME.search(txt):
            # "Dr. Smith" and "Mt. Everest" stay in one line: the dot of a title before a name
            # ends no sentence, and a line break there showed "Dr" or "Mt" alone as a subtitle.
            txt += char
            continue

        if char == ":" and previous_char.isdigit() and next_char.isdigit():
            # Edge TTS returns a clock time such as "10:30" as one word, so it is no line break.
            txt += char
            continue

        if char == "," and previous_char.isdigit() and next_char.isdigit():
            # A comma between digits is not a sentence break, as in "1,000 years" or
            # "1,299 rupees". Edge TTS word boundaries usually return such a number as
            # one continuous item; splitting it here into "1" and "000 years" would
            # stop subtitle aggregation from matching the original script, and no
            # subtitles would be generated for the whole passage.
            txt += char
            continue

        if char not in const.PUNCTUATIONS:
            txt += char
            if char in _TRACKED_QUOTE_MARKS:
                _track_quote(open_quotes, s, i)
        else:
            # A quotation or bracket that closes right after the full stop, as in
            # `"Hello." She left` and `(He left.) Then`, stays on the line it closes. The
            # line keeps its stop, so that it stays a part of the script, in order. The
            # whole run of stops is read once: the marks after its first stop add nothing.
            run_end = i + 1
            while run_end < len(s) and s[run_end] in _SINGLE_CHARACTER_PUNCTUATIONS:
                run_end += 1
            closing_end = _end_of_closing_marks(s, run_end, open_quotes)
            if closing_end > run_end:
                txt += s[i:closing_end]
            result.append(txt.strip())
            txt = ""
            skip_until = closing_end
    result.append(txt.strip())
    # filter empty string
    result = list(filter(None, result))
    return result


def split_comma_separated_terms(text: str) -> list[str]:
    terms = [term.strip() for term in text.split(",")]
    return [term for term in terms if term]


PAUSE_TAG_KEYWORDS = (
    r"pause|pausa|silence|silencio|silêncio|silenzio|stille|"
    r"пауза|тишина"
)
# Match every tag (in square brackets or parentheses) containing a pause keyword,
# whether or not its argument is valid, so invalid tags (such as [pause: -2s],
# [pause: nope] or [pause: 0s]) are fully removed before synthesis and never leak to
# TTS.
# `\b` cannot be used after the keyword: letters and digits are both `\w`, so a
# form with neither a colon nor a space, such as `[pause3s]`, would miss the match
# for lack of a word boundary and the raw tag would be read aloud. Instead, only a
# letter directly after the keyword is forbidden (digits are allowed), so ordinary
# text such as `[paused]` is still not misdetected.
PAUSE_TAG_PATTERN = re.compile(
    rf"[\[\(]\s*(?:{PAUSE_TAG_KEYWORDS})(?![^\W\d])"
    rf"(?:\s*:?\s*([^\]\)]*?))?\s*[\]\)]",
    re.IGNORECASE,
)

# Safety limits for pause duration (in seconds):
# the minimum effective pause is 0.1 s (100 ms); shorter requests are validated and
# raised to 0.1 s;
# pause tags of 0 s or less, or with an invalid non-numeric value, are treated as
# invalid and removed outright, neither read aloud nor turned into silence;
# the maximum pause is 10.0 s, and anything longer is safely truncated.
MIN_PAUSE_DURATION_SECONDS = 0.1
MAX_PAUSE_DURATION_SECONDS = 10.0


def has_pause_tags(text: str) -> bool:
    """Check whether the text contains pause tags."""
    if not text:
        return False
    return bool(PAUSE_TAG_PATTERN.search(text))


def remove_pause_tags(text: str) -> str:
    """
    Remove all pause tags (valid and invalid) from script text.

    These non-spoken markers must be removed for subtitle sentence splitting, LLM
    keyword extraction, or when passing text to TTS for speech, so invalid or
    unhandled tags are not read aloud or used as visual search terms.
    """
    if not text:
        return ""
    cleaned = PAUSE_TAG_PATTERN.sub(" ", text)
    # Collapse runs of horizontal whitespace, keeping line breaks
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def parse_script_with_pauses(text: str) -> list[tuple[str, Any]]:
    """
    Parse script text and pause tags.

    Consecutive pause tags are merged into a single pause segment;
    invalid tags (such as non-numeric arguments or durations of 0 or less) are removed
    and ignored, and are never passed to TTS as spoken lines;
    pauses shorter than MIN_PAUSE_DURATION_SECONDS (0.1s/100ms) are validated and
    raised to 0.1s;
    pauses longer than MAX_PAUSE_DURATION_SECONDS (10.0s) are capped at the safety
    limit.

    Returns:
        An ordered list of tuples, such as [("speech", "text"), ("pause", 2.0), ...]
    """
    if not text:
        return []

    segments: list[tuple[str, Any]] = []
    last_idx = 0

    for match in PAUSE_TAG_PATTERN.finditer(text):
        start, end = match.span()
        if start > last_idx:
            speech_text = text[last_idx:start].strip()
            if speech_text:
                segments.append(("speech", speech_text))

        raw_arg = match.group(1)
        if raw_arg is None or not raw_arg.strip():
            # With no argument, pause for 1.0 second by default
            duration = 1.0
        else:
            raw_arg_str = raw_arg.strip()
            num_match = re.match(
                r"^([+-]?\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|ms|msec|msecs)?$",
                raw_arg_str,
                re.IGNORECASE,
            )
            if not num_match:
                logger.warning(
                    f"invalid pause tag value '{raw_arg_str}', tag removed and ignored"
                )
                last_idx = end
                continue

            val = float(num_match.group(1))
            unit = (num_match.group(2) or "s").lower()
            duration = val / 1000.0 if "ms" in unit else val

        if duration <= 0:
            logger.warning(
                f"invalid non-positive pause duration {duration}s, tag removed and ignored"
            )
            last_idx = end
            continue

        if duration < MIN_PAUSE_DURATION_SECONDS:
            logger.warning(
                f"pause duration {duration:.3f}s is below minimum limit of {MIN_PAUSE_DURATION_SECONDS}s (100ms), "
                f"clamped to {MIN_PAUSE_DURATION_SECONDS}s"
            )
            duration = MIN_PAUSE_DURATION_SECONDS

        if duration > MAX_PAUSE_DURATION_SECONDS:
            logger.warning(
                f"pause duration {duration}s exceeds maximum limit of {MAX_PAUSE_DURATION_SECONDS}s, "
                f"clamped to {MAX_PAUSE_DURATION_SECONDS}s"
            )
            duration = MAX_PAUSE_DURATION_SECONDS

        # Merge consecutive pause tags into one pause segment to avoid generating
        # fragmented silence files
        if segments and segments[-1][0] == "pause":
            merged_duration = min(
                segments[-1][1] + duration, MAX_PAUSE_DURATION_SECONDS
            )
            segments[-1] = ("pause", merged_duration)
        else:
            segments.append(("pause", duration))

        last_idx = end

    if last_idx < len(text):
        speech_text = text[last_idx:].strip()
        if speech_text:
            segments.append(("speech", speech_text))

    return segments


# Emoji are pictures, not words: Edge TTS reads their names aloud ("chart
# increasing") and the subtitle fonts draw them as boxes. These are the code
# points drawn as emoji even without U+FE0F (Emoji_Presentation in Unicode's
# emoji-data.txt), with whole pictograph blocks so that new emoji are covered.
_EMOJI_CHARACTERS = (
    r"\U0001F1E6-\U0001F1FF"  # regional indicators: two of them make a flag
    r"\U0001F300-\U0001F64F"  # pictographs, skin tones and smileys
    r"\U0001F680-\U0001F6FF\U0001F7E0-\U0001F7EB\U0001F7F0"
    r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF"
    r"\U0001F004\U0001F0CF\U0001F18E\U0001F191-\U0001F19A\U0001F201\U0001F21A"
    r"\U0001F22F\U0001F232-\U0001F236\U0001F238-\U0001F23A\U0001F250\U0001F251"
    r"\u231A\u231B\u23E9-\u23EC\u23F0\u23F3\u25FD\u25FE\u2614\u2615\u2648-\u2653"
    r"\u267F\u2693\u26A1\u26AA\u26AB\u26BD\u26BE\u26C4\u26C5\u26CE\u26D4\u26EA"
    r"\u26F2\u26F3\u26F5\u26FA\u26FD\u2705\u270A\u270B\u2728\u274C\u274E"
    r"\u2753-\u2755\u2757\u2795-\u2797\u27B0\u27BF\u2B1B\u2B1C\u2B50\u2B55"
)
# One emoji: an emoji character, a symbol followed by the emoji variation
# selector U+FE0F (a heart or an arrow drawn as emoji; Unicode counts the
# information sign U+2139 as a letter), or a symbol such as a hand sign joined
# to a skin tone or to another emoji. Then come its skin tone, selectors, flag
# tags and zero-width-joined parts. A digit, # or * followed by U+FE0F is plain
# text or a keycap, and a keycap keeps its digit: "1" + U+FE0F + U+20E3 is "1".
_EMOJI = (
    rf"(?:[{_EMOJI_CHARACTERS}]|(?:[^\w\s#*]|\u2139)\uFE0F"
    rf"|[\u2600-\u27BF](?=[\u200D\U0001F3FB-\U0001F3FF]))"
    rf"(?:[{_EMOJI_CHARACTERS}\uFE0E\uFE0F\U000E0020-\U000E007F]|\u200D[^\w\s]\uFE0F?)*"
)
# A row of emoji, spaces between them included, and the space or tab on each
# side of it.
_EMOJI_PATTERN = re.compile(rf"([ \t]?)(?:{_EMOJI})+(?:[ \t]+(?:{_EMOJI})+)*([ \t]?)")
_EMOJI_KEYCAP_PATTERN = re.compile(r"([0-9#*])\uFE0F?\u20E3")
# No space is left after an opening mark or before a closing mark.
_OPENING_MARKS = "([{«¡¿"
_CLOSING_MARKS = ".,!?;:)]}”’»…"
# Straight quotes open and close a quotation, and so do “ and ‘: they close a
# German one, which opens with „ or ‚ („So gut“), and open an English one.
_QUOTE_MARKS = "\"'„“‚‘"
# A quote mark or a line break. An apostrophe in a word, as in don't, is not a
# quote mark.
_QUOTE_MARK_PATTERN = re.compile(r"[\n\"„“‚‘]|(?<!\w)'(?!(?i:s|t|m|d|ll|re|ve)\b)|'(?!\w)")
_CLOSING_QUOTE = {'"': '"', "'": "'", "„": "“", "‚": "‘"}


def _replace_keycap(match: re.Match) -> str:
    # A keycap keeps its digit, and a letter or digit right after it stays
    # apart: three keycaps in a row become "3 2 1", not "321".
    following = match.string[match.end() : match.end() + 1]
    if following.isalnum():
        return match.group(1) + " "
    return match.group(1)


def _find_opening_quotes(text: str) -> set[int]:
    # The positions of the quote marks that open a quotation, pairing the quotes
    # of each line from its start.
    opening = set()
    awaited = set()  # the marks that close the quotations still open
    for match in _QUOTE_MARK_PATTERN.finditer(text):
        mark, index = match.group(), match.start()
        if mark == "\n":
            awaited.clear()
        elif mark in awaited:
            awaited.remove(mark)
        elif mark == "'" and text[index - 1 : index].isalnum():
            continue  # an apostrophe after a word: "the dogs' toys"
        else:
            opening.add(index)
            if mark in _CLOSING_QUOTE:
                awaited.add(_CLOSING_QUOTE[mark])
    return opening


def _replace_emoji(match: re.Match, opening_quotes: set[int]) -> str:
    # The words on each side of an emoji stay apart: "Let's go 👉 now",
    # "Big news 🚀Launching" and "I love🍕pizza" keep one space where the emoji
    # was. No space is left at the start or end of a line, after an opening
    # mark or before a closing mark ("Ready to grow 📈?" becomes "Ready to
    # grow?"). A quote mark is an opening or a closing mark depending on how the
    # quotes of its line pair up.
    text = match.string
    previous = text[match.start() - 1] if match.start() else "\n"
    following = text[match.end()] if match.end() < len(text) else "\n"
    space_before, space_after = match.groups()
    if space_before and space_after:
        return space_after
    after_opening = (
        previous.isspace()
        or previous in _OPENING_MARKS
        or match.start() - 1 in opening_quotes
    )
    before_closing = (
        following.isspace()
        or following in _CLOSING_MARKS
        or (following in _QUOTE_MARKS and match.end() not in opening_quotes)
    )
    if space_before:
        return "" if before_closing else space_before
    if space_after:
        return "" if after_opening else space_after
    if after_opening or before_closing:
        return ""
    return " "


def remove_emoji(text: str) -> str:
    """
    Remove emoji from a script before it is spoken or turned into subtitles.

    Symbols that are text by default, such as ★ ♪ → © ™, are kept.
    """
    if not text:
        return ""
    text = _EMOJI_KEYCAP_PATTERN.sub(_replace_keycap, text)
    opening_quotes = _find_opening_quotes(text)
    return _EMOJI_PATTERN.sub(lambda match: _replace_emoji(match, opening_quotes), text)


def normalize_script_for_subtitle_matching(video_script: str) -> str:
    """
    Clean up script text before subtitle matching.

    Users may type formatting symbols by hand, such as Markdown separators, heading
    emphasis or `_`. These characters usually do not appear in TTS/Whisper recognition
    results; if they kept taking part in line-by-line subtitle matching, the script
    would have more lines than the real subtitles, which could end up padding with
    `00:00:00,000 --> 00:00:00,000` and make the SRT impossible to import into video
    editors.
    Emoji are left out as well: tts() does not speak them.
    """
    video_script = remove_emoji(remove_pause_tags(video_script or ""))
    underscore_count = video_script.count("_")
    video_script = video_script.replace("_", "")
    cleaned_lines = []
    removed_separator_lines = 0
    for line in video_script.splitlines():
        line = line.strip()
        # A Markdown separator or emphasis marker on its own line is not read aloud by
        # TTS, so it must be removed from the script lines; otherwise subtitle
        # aggregation gets stuck on such "unspeakable" target lines.
        # Neither is a line without a letter or digit: "* * *", "———", "• • •".
        if line and not re.sub(r"[_\W]+", "", line):
            removed_separator_lines += 1
            continue
        cleaned_lines.append(line)

    normalized_script = "\n".join(cleaned_lines).strip()
    if underscore_count or removed_separator_lines:
        logger.debug(
            "normalized script for subtitle matching, "
            f"removed underscores: {underscore_count}, "
            f"removed markdown separator lines: {removed_separator_lines}"
        )
    return normalized_script


def md5(text):
    import hashlib

    return hashlib.md5(text.encode("utf-8")).hexdigest()


def resolve_ui_language(
    saved_language: str | None,
    browser_locale: str | None,
    supported_languages: Iterable[str],
    default_language: str = "en",
) -> str:
    """
    Choose the UI language by priority: saved setting, browser language, then default
    language.

    Browsers usually return a locale with a region, such as ``hi-IN`` or ``pt-BR``.
    Language files use base codes such as ``hi`` and ``pt``, so a full match is tried
    first, then the language code before the hyphen. The function stays pure logic so
    browser context and config writes are not coupled into the utility layer, which
    keeps it easy to test.
    """
    supported = [str(language).strip() for language in supported_languages]
    supported_by_lower = {
        language.lower(): language for language in supported if language
    }

    def match_language(value: str | None) -> str | None:
        normalized = str(value or "").strip().replace("_", "-").lower()
        if not normalized:
            return None
        if normalized in supported_by_lower:
            return supported_by_lower[normalized]
        base_language = normalized.split("-", 1)[0]
        return supported_by_lower.get(base_language)

    saved_match = match_language(saved_language)
    if saved_match:
        return saved_match

    browser_match = match_language(browser_locale)
    if browser_match:
        return browser_match

    default_match = match_language(default_language)
    if default_match:
        return default_match

    # A normal project always includes English. The empty-language-set fallback is
    # kept so a corrupted language directory does not make page initialization raise;
    # the translation functions then keep showing raw keys to aid diagnosis.
    return supported[0] if supported else default_language


@lru_cache(maxsize=8)
def load_locales(i18n_dir):
    # Every WebUI interaction makes Streamlit rerun the script, and the language files
    # do not change at runtime, so the parsed result is cached to avoid repeatedly
    # reading and parsing every i18n JSON file.
    _locales = {}
    for root, dirs, files in os.walk(i18n_dir):
        for file in files:
            # macOS archives unpacked on other systems may leave AppleDouble metadata.
            if file.endswith(".json") and not file.startswith("._"):
                lang = file.split(".")[0]
                with open(os.path.join(root, file), "r", encoding="utf-8-sig") as f:
                    _locales[lang] = json.loads(f.read())
    return _locales


def parse_extension(filename):
    return Path(filename).suffix.lower().lstrip('.')


def remove_file_quietly(file_path: str, description: str) -> None:
    """Best-effort removal of a temporary or staged file that never masks the
    exception the caller is handling; a failure is only logged as a warning."""
    if not file_path or not os.path.exists(file_path):
        return
    try:
        os.remove(file_path)
    except OSError as exc:
        logger.warning(f"failed to remove {description}: path={file_path}, error={exc}")


def safe_public_url(value: Any) -> str | None:
    """
    Keep only HTTP(S) page URLs that are safe to show publicly, stripping query
    parameters and credentials.

    Material download URLs may carry API keys, signed JWTs or temporary tokens. The
    task manifest only needs to help users get back to the provider's public
    material page, so it must not store auth parameters. URLs with user info are
    rejected too, so things like ``https://user:pass@example.com`` never hit disk.
    """
    if not isinstance(value, str) or not value.strip():
        return None

    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))

