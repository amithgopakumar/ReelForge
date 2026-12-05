"""YouTube video extras: chapters, the metadata package and a thumbnail.

A YouTube video (``VideoFormat.youtube``) is written in sections. After the
narration and subtitles exist, the section starts become chapters, the title,
description and tags are saved next to the video, and a 1280x720 thumbnail is
made from a frame of the final video with the title on top.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unicodedata

import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageFont

from app.services.utils import subtitle_shaping
from app.utils import utils
from app.utils.subtitle_reader import file_to_subtitles

THUMBNAIL_SIZE = (1280, 720)
# YouTube only shows chapters when there are at least three, the first starts at
# 0:00 and each is at least ten seconds long.
MIN_CHAPTERS = 3
MIN_CHAPTER_SECONDS = 10
PACKAGE_FILE = "youtube.json"
DESCRIPTION_FILE = "youtube-description.txt"

_SRT_TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")


def _srt_seconds(stamp: str) -> float:
    match = _SRT_TIME_RE.search(stamp or "")
    if not match:
        return 0.0
    hours, minutes, seconds, millis = (int(part) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def _normalize(text: str) -> str:
    """Lower-case letters, marks and digits only, so script and subtitles compare."""
    kept = [
        char.lower()
        for char in unicodedata.normalize("NFC", text or "")
        if unicodedata.category(char)[0] in "LMN"
    ]
    return "".join(kept)


def _subtitle_cues(subtitle_path: str) -> list[tuple[float, str]]:
    cues = []
    for _index, times, text in file_to_subtitles(subtitle_path):
        cues.append((_srt_seconds(times.split("-->")[0]), _normalize(text)))
    return cues


def compute_chapters(
    sections: list[dict], subtitle_path: str, audio_duration: float
) -> list[dict]:
    """
    Chapter start times for the script's sections, as ``[{"start", "title"}]``.

    Each start is first estimated from the section's share of the script text, then
    snapped to the subtitle cue where the section's first words are spoken. Returns
    an empty list when the result cannot meet YouTube's chapter rules.
    """
    if len(sections) < MIN_CHAPTERS or not audio_duration or audio_duration <= 0:
        return []
    lengths = [max(1, len(_normalize(section.get("text", "")))) for section in sections]
    total = sum(lengths)
    starts, consumed = [], 0
    for length in lengths:
        starts.append(audio_duration * consumed / total)
        consumed += length

    cues = _subtitle_cues(subtitle_path)
    window = max(20.0, audio_duration * 0.15)
    for index in range(1, len(sections)):
        head = _normalize(sections[index].get("text", ""))[:16]
        if len(head) < 4:
            continue
        candidates = [
            start
            for start, text in cues
            if text and (text.startswith(head[: len(text)]) or head in text)
            and abs(start - starts[index]) <= window
        ]
        if candidates:
            starts[index] = min(candidates, key=lambda start: abs(start - starts[index]))

    chapters: list[dict] = []
    for start, section in zip([0.0] + starts[1:], sections):
        title = re.sub(r"\s+", " ", str(section.get("title") or "")).strip() or "Part"
        if chapters and start - chapters[-1]["start"] < MIN_CHAPTER_SECONDS:
            continue  # too close to the previous chapter: fold it into that one
        chapters.append({"start": int(round(start)), "title": title})
    while len(chapters) > 1 and audio_duration - chapters[-1]["start"] < MIN_CHAPTER_SECONDS:
        chapters.pop()
    return chapters if len(chapters) >= MIN_CHAPTERS else []


def format_timestamp(seconds: float) -> str:
    seconds = int(round(max(0, seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def format_chapters(chapters: list[dict]) -> str:
    return "\n".join(f"{format_timestamp(c['start'])} {c['title']}" for c in chapters)


def write_package(task_dir: str, metadata: dict, chapters: list[dict], thumbnails: list[str]) -> str:
    """Save title/description/tags/chapters/thumbnails as JSON and the description as text."""
    package = {
        "title": metadata.get("title", ""),
        "description": metadata.get("description", ""),
        "tags": list(metadata.get("tags") or []),
        "chapters": chapters,
        "thumbnails": [os.path.basename(path) for path in thumbnails],
    }
    package_path = os.path.join(task_dir, PACKAGE_FILE)
    with open(package_path, "w", encoding="utf-8") as fh:
        json.dump(package, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(task_dir, DESCRIPTION_FILE), "w", encoding="utf-8") as fh:
        fh.write(package["description"] + "\n")
    return package_path


# ---------------------------------------------------------------------------
# Thumbnail
# ---------------------------------------------------------------------------


def _video_duration(video_path: str) -> float:
    ffprobe = os.path.join(os.path.dirname(utils.get_ffmpeg_binary()), "ffprobe")
    for binary in (ffprobe, "ffprobe"):
        try:
            out = subprocess.run(
                [binary, "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=nw=1:nk=1", video_path],
                capture_output=True, text=True, timeout=30, check=True,
            ).stdout.strip()
            return float(out)
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    return 0.0


def _grab_frame(video_path: str, at_seconds: float, out_png: str) -> bool:
    width, height = THUMBNAIL_SIZE
    command = [
        utils.get_ffmpeg_binary(), "-y", "-loglevel", "error",
        "-ss", f"{max(0.0, at_seconds):.2f}", "-i", video_path, "-frames:v", "1",
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}",
        out_png,
    ]
    try:
        subprocess.run(command, capture_output=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"could not grab a thumbnail frame: {exc}")
        return False
    return os.path.isfile(out_png)


def _wrap_title(title: str, font_path: str, size: int, max_width: int, max_lines: int = 3):
    words = re.sub(r"\s+", " ", title).strip().split(" ")
    font = ImageFont.truetype(font_path, size)
    shaped = subtitle_shaping.needs_shaping(title)
    shaped_font = subtitle_shaping.resolve_font(font_path, title)[0] if shaped else font_path
    fallbacks = subtitle_shaping.fallback_fonts(shaped_font, font_path) if shaped else []

    def width(text: str) -> int:
        if shaped:
            return subtitle_shaping.text_width(text, shaped_font, size, fallbacks)
        return int(font.getlength(text))

    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and width(candidate) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    truncated = len(lines) > max_lines
    if truncated:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".,;:!?") + "..."
    return lines, shaped_font, fallbacks, shaped, truncated


def _draw_text_line(canvas: Image.Image, text: str, xy, font_path, size, shaped, shaped_font, fallbacks):
    if not shaped:
        draw = ImageDraw.Draw(canvas)
        draw.text(xy, text, font=ImageFont.truetype(font_path, size), fill="white",
                  stroke_width=max(2, size // 18), stroke_fill=(0, 0, 0))
        return
    # Indic/Arabic titles need HarfBuzz shaping, which Pillow lacks here: draw with khatt.
    clip = subtitle_shaping.text_clip(
        None, text=text, font=font_path, font_size=size, color="white",
        stroke_color="black", stroke_width=max(2, size // 18), shaped_font=shaped_font,
    )
    try:
        rgb = Image.fromarray(clip.get_frame(0).astype("uint8"))
        alpha = Image.fromarray((np.asarray(clip.mask.get_frame(0)) * 255).astype("uint8"))
        canvas.paste(rgb, xy, alpha)
    finally:
        clip.close()


def make_thumbnail(video_path: str, title: str, out_path: str, at_fraction: float = 0.35) -> str | None:
    """Create a 1280x720 JPEG thumbnail: a frame of the video, a dark fade and the title."""
    width, height = THUMBNAIL_SIZE
    try:
        duration = _video_duration(video_path)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(out_path) or None) as tmp:
            frame_png = os.path.join(tmp, "frame.png")
            if _grab_frame(video_path, duration * at_fraction if duration else 1.0, frame_png):
                base = Image.open(frame_png).convert("RGB")
            else:
                base = Image.new("RGB", THUMBNAIL_SIZE, (25, 28, 36))

        # Left-to-right dark fade keeps the title readable on any frame.
        fade = np.linspace(0.82, 0.15, width, dtype=np.float32)[np.newaxis, :, np.newaxis]
        pixels = np.asarray(base, dtype=np.float32) * (1 - fade)
        canvas = Image.fromarray(pixels.clip(0, 255).astype("uint8")).convert("RGBA")

        # Accent bar in the app's pink-to-violet gradient.
        bar = np.zeros((14, width, 4), dtype=np.uint8)
        start, end = np.array([233, 30, 99]), np.array([143, 95, 232])
        ramp = np.linspace(0, 1, width)[:, np.newaxis]
        bar[:, :, :3] = (start + (end - start) * ramp).astype("uint8")
        bar[:, :, 3] = 255
        canvas.alpha_composite(Image.fromarray(bar, "RGBA"), (0, height - 14))

        font_path = os.path.join(utils.font_dir(), "NotoSans-Bold.ttf")
        # Largest size at which the whole title fits in three lines.
        for size in (96, 84, 74, 64, 56):
            lines, shaped_font, fallbacks, shaped, truncated = _wrap_title(
                title, font_path, size, int(width * 0.72)
            )
            if not truncated:
                break
        line_height = int(size * 1.18)
        y = (height - line_height * len(lines)) // 2
        for line in lines:
            _draw_text_line(canvas, line, (64, y), font_path, size, shaped, shaped_font, fallbacks)
            y += line_height

        canvas.convert("RGB").save(out_path, "JPEG", quality=90)
        return out_path
    except Exception as exc:  # a missing thumbnail must never fail the video
        logger.warning(f"failed to create thumbnail for {video_path}: {exc}")
        return None
