PUNCTUATIONS = [
    "?",
    ",",
    ".",
    ";",
    ":",
    "!",
    "…",
    "...",
    # Common Arabic punctuation should also count as natural sentence breaks, so the
    # script text and the subtitle pause boundaries returned by edge-tts don't
    # disagree and break the later line-by-line matching.
    "،",
    "؛",
    "؟",
    # Full stops of scripts that do not use ".": Devanagari and Bengali danda,
    # Urdu, Burmese, Khmer and Ethiopic. Edge TTS word boundaries leave these
    # out or attach them to the last word, so they must end script lines too.
    "।",
    "॥",
    "۔",
    "။",
    "។",
    "።",
]

TASK_STATE_FAILED = -1
TASK_STATE_COMPLETE = 1
TASK_STATE_PROCESSING = 4

CROSS_POST_STATE_PENDING = "pending"
CROSS_POST_STATE_PROCESSING = "processing"
CROSS_POST_STATE_COMPLETE = "complete"
CROSS_POST_STATE_FAILED = "failed"

FILE_TYPE_VIDEOS = ["mp4", "mov", "mkv", "webm"]
FILE_TYPE_IMAGES = ["jpg", "jpeg", "png", "bmp"]

# Default subtitle font: Noto Sans covers Latin text; Indic-script subtitles fall back
# to the bundled Noto Sans <Script> fonts (see app/services/utils/subtitle_shaping.py).
DEFAULT_FONT_NAME = "NotoSans-Bold.ttf"
