import itertools
import hashlib
from concurrent.futures import Executor, ThreadPoolExecutor
import io
import math
import os
import random
import gc
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from contextlib import ExitStack, contextmanager, redirect_stdout
from functools import lru_cache
from typing import Callable, List, NamedTuple
from loguru import logger
import numpy as np
from moviepy import (
    AudioFileClip,
    CompositeAudioClip,
    CompositeVideoClip,
    ImageClip,
    TextClip,
    VideoClip,
    VideoFileClip,
    afx,
)
from moviepy.tools import ffmpeg_escape_filename
from moviepy.video.tools.subtitles import SubtitlesClip
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps

from app.config import config
from app.models import const
from app.models.schema import (
    ImageMotion,
    MaterialInfo,
    VideoAspect,
    VideoConcatMode,
    VideoFitMode,
    VideoParams,
    VideoTransitionMode,
)
from app.services import bgm as bgm_service
from app.services.utils import subtitle_shaping, video_effects
from app.utils import file_security, logging_utils, utils
from app.utils.subtitle_reader import moviepy_subtitles

class SubClippedVideoClip:
    def __init__(
        self,
        file_path,
        start_time=None,
        end_time=None,
        width=None,
        height=None,
        duration=None,
        source_file_path=None,
    ):
        self.file_path = file_path
        self.start_time = start_time
        self.end_time = end_time
        self.width = width
        self.height = height
        self.source_file_path = source_file_path or file_path
        if duration is None:
            self.duration = end_time - start_time
        else:
            self.duration = duration

    def __str__(self):
        return f"SubClippedVideoClip(file_path={self.file_path}, start_time={self.start_time}, end_time={self.end_time}, duration={self.duration}, width={self.width}, height={self.height})"


audio_codec = "aac"
# The ffmpeg/AAC combination in Docker is more prone to audio quality fluctuations
# with the default settings, so the audio bitrate is raised explicitly here to avoid
# noticeable distortion from an overly low default during final rendering.
audio_bitrate = "192k"
fps = 30
# When FFmpeg concatenates/transcodes by frame rate, the final duration can be a few
# tens of milliseconds shorter than the theoretical duration MoviePy reads. Leave a
# very small safety margin on the video material so frame rounding does not cause a
# black screen, stutter, or the last bit of narration having no picture at the end
# of the audio.
_VIDEO_DURATION_SAFETY_MARGIN = 0.1
_MIN_MATERIAL_DIMENSION = 480
# Messaging apps and some encoders round frame dimensions down; for example WhatsApp
# compresses 9:16 materials to 478x850, two pixels short of 480. A hard cutoff at
# 480 would discard all such materials and the whole task would fail with "no valid
# materials found". A very small tolerance lets through materials that fall just
# below the threshold only because of rounding, while still blocking genuinely
# low-resolution materials.
_MIN_DIMENSION_TOLERANCE = 10
# Process clips serially by default so existing users do not see a sudden jump in
# CPU and memory usage after upgrading. Raise the concurrency to speed things up,
# but note that each worker starts its own encoding job.
_CLIP_PROCESSING_CONCURRENCY = 1


def _get_clip_processing_concurrency() -> int:
    try:
        concurrency = int(config.app.get("video_clip_concurrency", _CLIP_PROCESSING_CONCURRENCY))
    except (TypeError, ValueError):
        concurrency = _CLIP_PROCESSING_CONCURRENCY
    return max(1, min(8, concurrency))
_DEFAULT_VIDEO_CODEC = "libx264"
# ffmpeg logs no stage output while concatenating clips, and `subprocess.run` blocks
# until the process exits, so a long concatenation shows up in the logs as "no
# output". Log a liveness message at intervals to tell encoding apart from a hang.
_FFMPEG_CONCAT_HEARTBEAT_SECONDS = 30.0
# MoviePy also logs nothing while writing the final video, and a one-minute portrait
# video takes several minutes to encode on the CPU. Following the concatenation
# stage, log a liveness message at intervals.
_STAGE_HEARTBEAT_SECONDS = 30.0
_DEFAULT_FFMPEG_CONCAT_TIMEOUT_SECONDS = 3600
_SUBTITLE_SPRING_DURATION_SECONDS = 0.18
_MIN_SUBTITLE_SPRING_SCALE = 0.05
_MAX_SUBTITLE_SPRING_SCALE = 1.35
_SUPPORTED_VIDEO_CODECS = (
    "libx264",
    "h264_nvenc",
    "h264_amf",
    "h264_qsv",
    "h264_mf",
    "h264_videotoolbox",
)
_runtime_disabled_video_codecs = set()
# MoviePy pipes sRGB frames, and ffmpeg's default RGB→YUV matrix is BT.601 with no color tags,
# while players and YouTube decode untagged HD as BT.709 and shift the colors. Convert with the
# BT.709 matrix and tag the stream; setparams writes the tags the -color_* flags alone do not.
# The pixel format stays the encoder's choice: MoviePy leaves odd-sized frames to libx264.
_BT709_VIDEO_FILTER = (
    "scale=out_color_matrix=bt709:out_range=tv,"
    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
)
_BT709_FFMPEG_PARAMS = ["-vf", _BT709_VIDEO_FILTER]
# libx264 settings for intermediate videos: image clips, processed clips and their
# concatenation. Later stages re-encode them, so they favor speed while staying
# close to lossless.
_INTERMEDIATE_X264_PRESET = "veryfast"
_INTERMEDIATE_X264_CRF = "18"
_INTERMEDIATE_X264_PARAMS = [
    "-preset", _INTERMEDIATE_X264_PRESET, "-crf", _INTERMEDIATE_X264_CRF
]
# The FFmpeg clip renderer draws fade transitions with its fade filter, and a
# clip without a transition needs none. These transitions need MoviePy.
_MOVIEPY_CLIP_TRANSITIONS = frozenset(
    {
        VideoTransitionMode.slide_in.value,
        VideoTransitionMode.slide_out.value,
        VideoTransitionMode.zoom_in.value,
        VideoTransitionMode.zoom_out.value,
        VideoTransitionMode.shuffle.value,
    }
)
_FFMPEG_CLIP_FADE_TYPES = {
    VideoTransitionMode.fade_in.value: "in",
    VideoTransitionMode.fade_out.value: "out",
}


def _get_subtitle_spring_scale(time_seconds: float, duration_seconds: float) -> float:
    """Return the scale factor the subtitle bounce animation uses at a given time."""
    if duration_seconds <= 0 or time_seconds >= duration_seconds:
        return 1.0

    progress = max(0.0, min(time_seconds / duration_seconds, 1.0))
    scale = 1.0 - math.exp(-6.0 * progress) * math.cos(2.5 * math.pi * progress)
    return max(
        _MIN_SUBTITLE_SPRING_SCALE,
        min(scale, _MAX_SUBTITLE_SPRING_SCALE),
    )


def _scale_subtitle_frame_on_canvas(frame: np.ndarray, scale: float) -> np.ndarray:
    """
    Scale a subtitle frame or alpha mask around its center while keeping the canvas
    size unchanged.

    MoviePy stores the subtitle color frames and the alpha mask separately. The
    bounce animation must apply exactly the same scaling and cropping to both;
    otherwise the first animation frame composites the transparent area onto the
    video as a black text outline. A 2-D array is a mask with values from 0 to 1; a
    3-D array is an RGB/RGBA color frame.
    """
    if frame.ndim not in (2, 3):
        raise ValueError("subtitle frame must be a 2D mask or 3D color frame")

    height, width = frame.shape[:2]
    scaled_width = max(1, int(round(width * scale)))
    scaled_height = max(1, int(round(height * scale)))
    offset = ((width - scaled_width) // 2, (height - scaled_height) // 2)

    if frame.ndim == 2:
        # MoviePy masks use 0-1 floats while Pillow's L mode uses 0-255; convert, then
        # restore the original dtype and range so CompositeVideoClip's transparency
        # semantics stay unchanged.
        mask_image = Image.fromarray(
            np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        )
        resized_mask = mask_image.resize(
            (scaled_width, scaled_height),
            Image.Resampling.BILINEAR,
        )
        mask_canvas = Image.new("L", (width, height), 0)
        mask_canvas.paste(resized_mask, offset)
        return (np.asarray(mask_canvas) / 255.0).astype(frame.dtype, copy=False)

    if frame.shape[2] not in (3, 4):
        raise ValueError("subtitle color frame must use RGB or RGBA channels")
    color_image = Image.fromarray(frame)
    resized_color = color_image.resize(
        (scaled_width, scaled_height),
        Image.Resampling.BILINEAR,
    )
    background = (0, 0, 0, 0) if frame.shape[2] == 4 else (0, 0, 0)
    color_canvas = Image.new(color_image.mode, (width, height), background)
    color_canvas.paste(resized_color, offset)
    return np.asarray(color_canvas).astype(frame.dtype, copy=False)


def _apply_subtitle_spring_animation(clip, subtitle_duration: float):
    """Scale subtitle color frames and mask together to avoid a black first frame."""
    animation_duration = min(
        _SUBTITLE_SPRING_DURATION_SECONDS,
        max(0.0, subtitle_duration),
    )
    if animation_duration <= 0:
        return clip

    def transform_frame(get_frame, time_seconds):
        frame = get_frame(time_seconds)
        scale = _get_subtitle_spring_scale(time_seconds, animation_duration)
        if scale == 1.0:
            return frame
        return _scale_subtitle_frame_on_canvas(frame, scale)

    # apply_to=["mask"] is the key to the fix: MoviePy only transforms color frames
    # by default, so the old implementation briefly kept the original-size mask
    # whenever a subtitle appeared, showing a black text outline.
    return clip.transform(transform_frame, apply_to=["mask"])


def _get_required_video_duration(audio_duration: float) -> float:
    """
    Return the target duration for concatenating video materials.

    Use case: when composing the video, the material duration must cover the
    narration audio. If it only "exactly equals" the audio duration, FFmpeg frame
    rate rounding may make the final video slightly shorter, so a small margin is
    always added. This is a separate function to make it easy to test and to tune
    the margin later based on real feedback.
    """
    return max(0.0, float(audio_duration) + _VIDEO_DURATION_SAFETY_MARGIN)


def is_material_resolution_acceptable(width: int, height: int) -> bool:
    """
    Check whether a material's resolution is good enough for composition.

    The nominal minimum is 480x480, but sizes up to `_MIN_DIMENSION_TOLERANCE`
    pixels below it are allowed, to accept dimensions rounded down by encoders or
    messaging apps (e.g. WhatsApp's 478x850).
    """
    min_dimension = _MIN_MATERIAL_DIMENSION - _MIN_DIMENSION_TOLERANCE
    return width >= min_dimension and height >= min_dimension


def _prioritize_unique_source_clips(
    subclipped_items: List[SubClippedVideoClip],
    concat_mode: VideoConcatMode,
    source_usage: dict[str, int] | None = None,
    source_groups: dict[str, str] | None = None,
) -> List[SubClippedVideoClip]:
    """
    Prefer showing each source material only once, lowering the chance of the same
    material repeating in the video.

    Online materials are often "one long video cut into several short clips". In
    random mode the old logic shuffled all short clips directly, so several slices
    of the same source video could be spread across the beginning and the middle,
    which users perceive as repeated material. This function only changes the clip
    order: the longest clip from each source file goes first, and the remaining
    clips act as a fallback; when the total material duration is not enough, later
    clips are still allowed to fill the audio length so the video generation
    success rate is not hurt. The longest clip is preferred so that random picks
    of scrappy short clips from the end of a video do not cause early reuse even
    though there is enough material.
    """
    if not subclipped_items:
        return []

    concat_mode_value = getattr(concat_mode, "value", concat_mode)
    if concat_mode_value != VideoConcatMode.random.value:
        if source_usage is None:
            return subclipped_items
        if not source_groups:
            return sorted(
                subclipped_items,
                key=lambda item: source_usage.get(item.source_file_path, 0),
            )
        # Keep keyword rounds in order while rotating candidates within each keyword.
        groups = {}
        for item in subclipped_items:
            key = source_groups.get(item.source_file_path, item.source_file_path)
            groups.setdefault(key, []).append(item)
        for items in groups.values():
            items.sort(key=lambda item: source_usage.get(item.source_file_path, 0))
        return [
            item
            for row in itertools.zip_longest(*groups.values())
            for item in row
            if item is not None
        ]

    grouped_items: dict[str, list[SubClippedVideoClip]] = {}
    for item in subclipped_items:
        grouped_items.setdefault(item.source_file_path, []).append(item)

    primary_items = []
    overflow_items = []
    for items in grouped_items.values():
        primary_item = max(items, key=lambda item: item.duration)
        primary_items.append(primary_item)
        overflow_items.extend(item for item in items if item is not primary_item)

    random.shuffle(primary_items)
    random.shuffle(overflow_items)
    if source_usage is not None:
        # Stable sorting retains randomness among equally used sources.
        primary_items.sort(key=lambda item: source_usage.get(item.source_file_path, 0))
        overflow_items.sort(key=lambda item: source_usage.get(item.source_file_path, 0))
    logger.info(
        "prioritized unique video materials, "
        f"sources: {len(grouped_items)}, "
        f"primary clips: {len(primary_items)}, "
        f"fallback clips: {len(overflow_items)}"
    )
    return primary_items + overflow_items


def get_ffmpeg_binary():
    """
    Compatibility shim for callers that historically read the FFmpeg path from the
    video service.

    The actual resolution logic now lives in `app.utils.utils.get_ffmpeg_binary()`,
    and video, voice and any future pipelines should all reuse the same priority
    order. This thin wrapper stays so that external scripts or old tests importing
    `app.services.video.get_ffmpeg_binary` directly do not hit an AttributeError.
    """
    return utils.get_ffmpeg_binary()


def _get_configured_video_codec() -> str:
    """
    Read the video encoder configured by the user.

    This setting is for advanced users who want to try hardware encoding such as
    NVENC/AMF/QSV/VideoToolbox. Only a fixed allowlist is accepted on purpose:
    exposing arbitrary FFmpeg parameters would let a mistyped parameter make the
    output format unpredictable, or even make the task fail only at a late stage.
    """
    configured_codec = str(
        config.app.get("video_codec", _DEFAULT_VIDEO_CODEC) or _DEFAULT_VIDEO_CODEC
    ).strip()
    if configured_codec not in _SUPPORTED_VIDEO_CODECS:
        logger.warning(
            f"unsupported video codec configured: {configured_codec}, "
            f"fallback to {_DEFAULT_VIDEO_CODEC}"
        )
        return _DEFAULT_VIDEO_CODEC
    return configured_codec


@lru_cache(maxsize=16)
def _ffmpeg_encoder_exists(ffmpeg_binary: str, codec: str) -> bool:
    """
    Check whether the current FFmpeg declares support for the given encoder.

    This only proves that FFmpeg was compiled with the encoder, not that the
    current machine's hardware and drivers can actually use it. So an actual
    encoding failure still falls back to libx264.
    """
    try:
        result = subprocess.run(
            [ffmpeg_binary, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning(
            "failed to inspect ffmpeg encoders, "
            f"fallback to {_DEFAULT_VIDEO_CODEC}: {str(exc)}"
        )
        return False

    if result.returncode != 0:
        logger.warning(
            "failed to inspect ffmpeg encoders, "
            f"fallback to {_DEFAULT_VIDEO_CODEC}: {(result.stderr or result.stdout or '').strip()}"
        )
        return False
    return codec in result.stdout


def _get_effective_video_codec(preferred_codec: str | None = None) -> str:
    """
    Return the video encoder actually used for this run.

    When the user picks a hardware encoder, the FFmpeg encoder list is checked
    first; if encoding has already failed for real in this process, fall back
    directly so every clip in a task does not fail the same way again.
    """
    selected_codec = preferred_codec or _get_configured_video_codec()
    if selected_codec == _DEFAULT_VIDEO_CODEC:
        return _DEFAULT_VIDEO_CODEC

    if selected_codec in _runtime_disabled_video_codecs:
        logger.warning(
            f"video codec {selected_codec} was disabled after a runtime failure, "
            f"fallback to {_DEFAULT_VIDEO_CODEC}"
        )
        return _DEFAULT_VIDEO_CODEC

    ffmpeg_binary = utils.get_ffmpeg_binary()
    if not _ffmpeg_encoder_exists(ffmpeg_binary, selected_codec):
        logger.warning(
            f"ffmpeg encoder {selected_codec} is not available, "
            f"fallback to {_DEFAULT_VIDEO_CODEC}"
        )
        return _DEFAULT_VIDEO_CODEC

    return selected_codec


def _disable_runtime_video_codec(codec: str, reason: str):
    if codec == _DEFAULT_VIDEO_CODEC:
        return
    _runtime_disabled_video_codecs.add(codec)
    logger.warning(
        f"video codec {codec} failed, fallback to {_DEFAULT_VIDEO_CODEC}. "
        f"reason: {reason}"
    )


def _get_temp_audio_dir(output_dir: str) -> str:
    """
    Return the directory to use for MoviePy's temporary audio file.

    On Windows, Windows Defender can lock files written to the task output
    directory while scanning them, causing MoviePy to fail with a
    PermissionError (WinError 32) on the TEMP_MPY_wvf_snd temp file and
    leaving the final MP4 at 0 bytes.  Using the system temp directory
    sidesteps the scan without changing behaviour on other platforms.

    On Linux/macOS/Docker the output directory is returned unchanged so
    existing behaviour is preserved.
    """
    if sys.platform == "win32":
        return tempfile.gettempdir()
    return output_dir


def _fallback_write_videofile(clip, output_file: str, failed_codec: str, reason: str, **kwargs):
    """
    Retry with libx264 after a hardware encoding failure, and disable the hardware
    encoder only if the retry succeeds.

    FFmpeg failures on Windows have many possible causes: the GPU/driver may not
    support it, or it may be a generic IO problem such as the output file being
    locked, directory permissions, or antivirus interference. Only when libx264
    can write the file successfully is the original failure most likely caused by
    the hardware encoder itself, so later tasks are not wrongly penalized.
    """
    clip.write_videofile(output_file, codec=_DEFAULT_VIDEO_CODEC, **kwargs)
    _disable_runtime_video_codec(failed_codec, reason)
    return _DEFAULT_VIDEO_CODEC


def _write_videofile_with_codec_fallback(
    clip, output_file: str, codec: str, atomic_output: bool = False, **kwargs
):
    """
    Write the video with the given encoder, automatically retrying once with
    libx264 on failure.

    Whether a hardware encoder works depends not only on FFmpeg but also on the GPU,
    drivers and current runtime environment. A task must not fail entirely because
    an advanced encoder is unavailable, so the fallback is handled centrally here.
    """
    kwargs.setdefault("ffmpeg_params", _BT709_FFMPEG_PARAMS)
    if atomic_output:
        # Final videos can be downloaded by path while they are being rendered.
        # Keep both failed encodes and in-progress writes away from that path.
        output_dir = os.path.dirname(os.path.abspath(output_file))
        descriptor, temp_output = tempfile.mkstemp(
            prefix=f".{os.path.basename(output_file)}.",
            suffix=os.path.splitext(output_file)[1] or ".mp4",
            dir=output_dir,
        )
        os.close(descriptor)
        os.unlink(temp_output)
        try:
            used_codec = _write_videofile_with_codec_fallback(
                clip, temp_output, codec, **kwargs
            )
            os.replace(temp_output, output_file)
            return used_codec
        finally:
            try:
                os.unlink(temp_output)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning(
                    f"failed to remove temporary final video: {temp_output}, "
                    f"error: {exc}"
                )

    effective_codec = _get_effective_video_codec(codec)
    try:
        clip.write_videofile(output_file, codec=effective_codec, **kwargs)
        return effective_codec
    except Exception as exc:
        if effective_codec == _DEFAULT_VIDEO_CODEC:
            raise
        return _fallback_write_videofile(
            clip,
            output_file,
            failed_codec=effective_codec,
            reason=str(exc),
            **kwargs,
        )


def _escape_ffmpeg_concat_path(file_path: str) -> str:
    # The concat demuxer wraps paths in single quotes, so single quotes inside the
    # path must be escaped first.
    return file_path.replace("'", "'\\''")


def _format_ffmpeg_concat_path(file_path: str) -> str:
    """
    Build the path for an entry in the concat demuxer file list.

    The official FFmpeg docs require special characters and spaces in a concat list
    to be escaped, and backslashes in Windows absolute paths are easily parsed as
    escape characters. Paths are converted to forward slashes here, turning
    `C:\\Users\\...` into `C:/Users/...`, and then single quotes are handled; this
    stays compatible with macOS/Linux.
    """
    absolute_path = os.path.abspath(file_path)
    # Normalize the native separator only. A backslash can be a literal
    # component of a valid POSIX path and must still identify the same file.
    return _escape_ffmpeg_concat_path(absolute_path.replace(os.sep, "/"))


def _describe_concat_output_progress(output_file: str) -> str:
    """Describe the output file's current size for the concat heartbeat log."""
    try:
        size = os.path.getsize(output_file)
    except OSError:
        # Degrade safely when the output file has not been created yet; this must
        # not affect the concatenation itself.
        return "output size not available"
    return f"output size: {size / (1024 * 1024):.2f} MB"


@contextmanager
def _stage_heartbeat(description: str):
    """
    Log liveness messages at intervals during a long stage that logs nothing on its
    own.

    The heartbeat thread is bound to the thread that entered the stage, so its logs
    show up in the owning task's WebUI panel. When the stage ends or raises, the
    heartbeat is stopped and its thread joined, so "still running" is never written
    after the stage has already finished.
    """
    started_at = time.monotonic()
    stop_event = threading.Event()

    def log_heartbeat() -> None:
        while not stop_event.wait(_STAGE_HEARTBEAT_SECONDS):
            logger.info(
                f"{description} still running: "
                f"elapsed={time.monotonic() - started_at:.0f}s"
            )

    reporter = threading.Thread(
        target=logging_utils.bind_log_scope(log_heartbeat), daemon=True
    )
    reporter.start()
    try:
        yield
    finally:
        stop_event.set()
        reporter.join(timeout=1)


def _report_clip_progress(
    progress_callback: Callable[[float], None] | None,
    covered_duration: float,
    required_duration: float,
) -> None:
    """Convert the covered video duration into a 0~1 ratio and notify the caller."""
    if progress_callback is None:
        return
    fraction = 1.0
    if required_duration > 0:
        fraction = min(1.0, covered_duration / required_duration)
    try:
        progress_callback(fraction)
    except Exception as exc:
        # Progress is display-only. A failing callback (e.g. the state backend is
        # temporarily unavailable) must not invalidate clips already processed.
        logger.warning(
            "failed to report clip processing progress: "
            f"error={type(exc).__name__}, detail={exc}"
        )


def _get_ffmpeg_timeout_seconds() -> float:
    """Return how long one FFmpeg encode of the clip stage may run before it counts as stalled."""
    configured_timeout = config.app.get(
        "ffmpeg_concat_timeout_seconds", _DEFAULT_FFMPEG_CONCAT_TIMEOUT_SECONDS
    )
    try:
        timeout_seconds = float(configured_timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError("ffmpeg_concat_timeout_seconds must be positive") from exc
    if (
        isinstance(configured_timeout, bool)
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("ffmpeg_concat_timeout_seconds must be positive")
    return timeout_seconds


def _run_concat_with_heartbeat(command: list[str], output_file: str):
    """
    Block until ffmpeg finishes, logging liveness messages at intervals meanwhile.

    ffmpeg logs no stage output while concatenating clips, and `subprocess.run`
    buffers the output until the process exits, so a long concatenation shows up in
    the logs as "no output". Logging the time waited and the output file size helps
    tell ongoing encoding apart from a hang.
    """
    started_at = time.monotonic()
    stop_event = threading.Event()

    def log_heartbeat() -> None:
        while not stop_event.wait(_FFMPEG_CONCAT_HEARTBEAT_SECONDS):
            logger.info(
                "ffmpeg concat still running: "
                f"elapsed={time.monotonic() - started_at:.0f}s, "
                f"{_describe_concat_output_progress(output_file)}"
            )

    reporter = threading.Thread(
        target=logging_utils.bind_log_scope(log_heartbeat), daemon=True
    )
    reporter.start()
    try:
        timeout_seconds = _get_ffmpeg_timeout_seconds()
        try:
            # subprocess.run kills and waits for FFmpeg on timeout, so a stalled
            # encoder cannot leave an orphaned child or a permanently active task.
            return subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"ffmpeg concat exceeded {timeout_seconds:g} seconds"
            ) from exc
    finally:
        stop_event.set()


def concat_video_clips_with_ffmpeg(
    clip_files: List[str],
    output_file: str,
    threads: int,
    output_dir: str,
    max_duration: float | None = None,
):
    # Separate renders may share a directory. Each FFmpeg process must keep its
    # own manifest until all codec attempts finish, without overwriting or
    # deleting another render's list.
    concat_list_file = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="ffmpeg-concat-", suffix=".txt",
            dir=output_dir, delete=False,
        ) as fp:
            concat_list_file = fp.name
            for clip_file in clip_files:
                fp.write(f"file '{_format_ffmpeg_concat_path(clip_file)}'\n")
    except Exception:
        if concat_list_file:
            delete_files(concat_list_file)
        raise

    staged_output = None

    def build_command(codec: str) -> list[str]:
        command = [
            utils.get_ffmpeg_binary(),
            # Otherwise FFmpeg reads keys from the console it inherits: "q"
            # ends the video early and "c" waits for Enter.
            "-nostdin",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list_file,
            "-c:v",
            codec,
            *(_INTERMEDIATE_X264_PARAMS if codec == _DEFAULT_VIDEO_CODEC else []),
            "-threads",
            str(threads or 2),
            "-vf",
            _BT709_VIDEO_FILTER,
            "-pix_fmt",
            "yuv420p",
        ]
        if max_duration is not None and max_duration > 0:
            command.extend(["-t", f"{max_duration:.3f}"])
        command.append(staged_output)
        return command

    def run_concat(codec: str):
        command = build_command(codec)
        # Use ffmpeg to concatenate and encode in a single pass, avoiding the
        # repeated re-encoding of MoviePy's clip-by-clip merging and thereby
        # lowering the risk of quality loss and color shifts. While blocked waiting,
        # heartbeat logs show that the task is still running.
        result = _run_concat_with_heartbeat(command, staged_output)
        if result.returncode != 0:
            error_message = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(error_message or "ffmpeg concat failed")
        return codec

    try:
        descriptor, staged_output = tempfile.mkstemp(
            prefix=".ffmpeg-concat-",
            suffix=os.path.splitext(output_file)[1] or ".mp4",
            dir=os.path.dirname(os.path.abspath(output_file)),
        )
        os.close(descriptor)
        effective_codec = _get_effective_video_codec()
        try:
            result_codec = run_concat(effective_codec)
        except TimeoutError:
            # A hung encoder is not evidence that another codec will work. Do
            # not spend a second timeout period retrying the same input.
            raise
        except Exception as exc:
            if effective_codec == _DEFAULT_VIDEO_CODEC:
                raise
            result_codec = run_concat(_DEFAULT_VIDEO_CODEC)
            _disable_runtime_video_codec(effective_codec, str(exc))
        # Failed attempts and in-progress output stay private until FFmpeg has
        # finished. Publication errors must not trigger another codec attempt.
        if os.path.getsize(staged_output) == 0:
            raise RuntimeError("ffmpeg concat produced no output")
        os.replace(staged_output, output_file)
        return result_codec
    finally:
        delete_files([concat_list_file, staged_output])


def _build_clip_video_filter(
    *,
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    fit_mode: VideoFitMode | str,
    clip_speed: float,
    frame_count: int,
    fade_type: str | None = None,
    fade_start: float = 0.0,
    fade_duration: float = 0.0,
) -> str:
    """
    Build the FFmpeg filter chain that draws the frames the MoviePy clip path
    writes: speed change, canvas fit, fade, BT.709 conversion.
    """
    filters = []
    if clip_speed != 1.0:
        # As MoviePy's with_speed_scaled: output time t shows source time t * speed.
        filters.append(f"setpts=PTS/{clip_speed!r}")
    # MoviePy writes, for each output time i / fps, the last source frame shown
    # at or before it; round=up picks the same frame. start_time=0 keeps the
    # first output frame at the cut when the footage's first frame after an
    # off-grid cut comes slightly later.
    filters.append(f"fps={fps}:round=up:start_time=0")
    # Like MoviePy's reader, repeat the last frame when the footage ends before
    # its reported duration, so the clip still has frame_count frames.
    filters.append(f"tpad=stop_mode=clone:stop={frame_count}")

    fit = _get_canvas_fit(source_size, canvas_size, fit_mode)
    if fit is not None:
        canvas_width, canvas_height = (int(value) for value in canvas_size)
        # MoviePy resizes with Pillow's Lanczos filter.
        filters.append(f"scale={fit.width}:{fit.height}:flags=lanczos")
        if (fit.width, fit.height) != (canvas_width, canvas_height):
            if fit.mode == VideoFitMode.cover:
                # exact=1 keeps an odd crop offset, which 4:2:0 frames would
                # otherwise round down by a pixel.
                filters.append(
                    f"crop={canvas_width}:{canvas_height}:{fit.x}:{fit.y}:exact=1"
                )
            else:
                # pad rounds odd sizes and offsets down to whole 4:2:0 chroma
                # samples; full-resolution chroma keeps every row and column
                # where MoviePy draws them.
                filters.append("format=yuv444p")
                filters.append(
                    f"pad={canvas_width}:{canvas_height}:{fit.x}:{fit.y}:color=black"
                )

    filters.append(_BT709_VIDEO_FILTER)
    if fade_type:
        # MoviePy fades the RGB frame to black, which the encoder writes as
        # Y=16. The fade runs on the limited-range frames for the same black.
        # Microsecond timestamps give a fractional fade duration MoviePy's
        # exact per-frame steps; the fps time base would round it to frames.
        filters.append("settb=AVTB")
        filters.append(
            f"fade=t={fade_type}:st={fade_start:.6f}:d={fade_duration:.6f}"
        )
        filters.append(f"settb=1/{fps}")
    # Scaling keeps the source's pixel aspect; MoviePy's frames are square.
    filters.append("setsar=1")
    return ",".join(filters)


def _render_clip_with_ffmpeg(
    source_file: str,
    output_file: str,
    *,
    start_time: float,
    end_time: float,
    clip_speed: float,
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    fit_mode: VideoFitMode | str,
    frame_count: int,
    codec: str,
    fade_type: str | None = None,
    fade_start: float = 0.0,
    fade_duration: float = 0.0,
) -> str:
    """
    Cut, speed-adjust, fit, fade and encode one clip with a single FFmpeg
    command, and return the codec used.

    MoviePy pipes every frame through Python and Pillow, about ten times slower.
    The output matches the MoviePy clip path: the same source range and frame
    count, the same canvas geometry, fps, BT.709 tags and codec fallback.
    """
    video_filter = _build_clip_video_filter(
        source_size=source_size,
        canvas_size=canvas_size,
        fit_mode=fit_mode,
        clip_speed=clip_speed,
        frame_count=frame_count,
        fade_type=fade_type,
        fade_start=fade_start,
        fade_duration=fade_duration,
    )
    # Read one output frame more footage than the cut, so microsecond rounding
    # of the times cannot drop the last frame; -frames:v ends the clip.
    read_duration = end_time - start_time + clip_speed / fps
    timeout_seconds = _get_ffmpeg_timeout_seconds()
    # MoviePy starts FFmpeg without a console window on Windows; keep it so.
    window_options = (
        {"creationflags": subprocess.CREATE_NO_WINDOW}
        if sys.platform == "win32"
        else {}
    )

    def build_command(video_codec: str) -> list[str]:
        if video_codec == _DEFAULT_VIDEO_CODEC:
            quality = _INTERMEDIATE_X264_PARAMS
        else:
            # Hardware encoders get the options MoviePy passes them.
            quality = ["-preset", "medium"]
        return [
            utils.get_ffmpeg_binary(),
            # Otherwise FFmpeg reads keys from the console it inherits.
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_time:.6f}",
            "-t",
            f"{read_duration:.6f}",
            "-i",
            ffmpeg_escape_filename(source_file),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            video_filter,
            "-frames:v",
            str(frame_count),
            # A cut with no decodable frame fails, as it does in MoviePy's
            # reader, instead of producing an MP4 without frames.
            "-abort_on",
            "empty_output",
            "-c:v",
            video_codec,
            *quality,
            "-pix_fmt",
            "yuv420p",
            ffmpeg_escape_filename(output_file),
        ]

    def run(video_codec: str) -> None:
        try:
            result = subprocess.run(
                build_command(video_codec),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=timeout_seconds,
                **window_options,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"ffmpeg clip render exceeded {timeout_seconds:g} seconds"
            ) from exc
        if result.returncode != 0:
            error_message = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(error_message or "ffmpeg clip render failed")

    # Same codec fallback as _write_videofile_with_codec_fallback: retry once
    # with libx264, and disable the hardware encoder only if that works.
    effective_codec = _get_effective_video_codec(codec)
    try:
        run(effective_codec)
        return effective_codec
    except TimeoutError:
        # A stalled encoder is not evidence that another codec would work.
        raise
    except Exception as exc:
        if effective_codec == _DEFAULT_VIDEO_CODEC:
            raise
        run(_DEFAULT_VIDEO_CODEC)
        _disable_runtime_video_codec(effective_codec, str(exc))
        return _DEFAULT_VIDEO_CODEC


def _sanitize_image_file(image_path: str) -> str:
    # Some local images can be opened by Pillow, yet corrupted EXIF/eXIf metadata
    # makes ImageClip throw during parsing. Re-export a "clean image" here with the
    # bad metadata stripped.
    # Bound the intermediate basename while retaining complete source identity.
    # Different extensions must not overwrite pixels, and valid long filenames
    # must not exceed the filesystem's component limit after adding a suffix.
    source_digest = hashlib.sha256(os.fsencode(os.path.abspath(image_path)))

    temp_path = ""
    try:
        with Image.open(image_path) as image:
            with ImageOps.exif_transpose(image) as upright:
                upright.load()
                # Strip metadata after applying the camera's orientation.
                # Palette transparency belongs to pixels, not removable metadata.
                mode = "RGBA" if "A" in upright.getbands() or "transparency" in upright.info else "RGB"
                if upright.mode in {"I;16", "I;16B", "I;16L"}:
                    # 16-bit grayscale samples span0..65535; an RGB cast either
                    # clips them to white or wraps when MoviePy encodes them.
                    with upright.convert("I").point(lambda value: value / 257 + 0.5) as byte_range:
                        cleaned_image = byte_range.convert(mode)
                else:
                    cleaned_image = upright.convert(mode)
                cleaned_image.info.clear()
                source_digest.update(str(cleaned_image.size).encode())
                source_digest.update(cleaned_image.mode.encode())
                source_digest.update(cleaned_image.tobytes())
                sanitized_path = os.path.join(
                    os.path.dirname(image_path),
                    f"{source_digest.hexdigest()}.sanitized.png",
                )
                descriptor, temp_path = tempfile.mkstemp(
                    prefix=".image-sanitize-", suffix=".png",
                    dir=os.path.dirname(os.path.abspath(sanitized_path)),
                )
                os.close(descriptor)
                cleaned_image.save(temp_path)
                cleaned_image.close()
        os.replace(temp_path, sanitized_path)
        temp_path = ""
    finally:
        if temp_path:
            delete_files(temp_path)

    return sanitized_path


def _open_image_clip_with_fallback(image_path: str):
    # MoviePy does not apply camera EXIF orientation while decoding an image.
    # CMYK JPEG channels must become RGB; LA must become RGBA so MoviePy
    # creates a proper opacity mask rather than treating alpha as a color band.
    # Bilevel pixels must become byte-range RGB rather than bool values0/1.
    # Ordinary RGB inputs retain the direct path.
    try:
        with Image.open(image_path) as image:
            orientation = image.getexif().get(274, 1)
            image_mode = image.mode
    except Exception:
        orientation = 1
        image_mode = None
    if orientation in range(2, 9) or image_mode in {"CMYK", "LA", "1", "I;16", "I;16B", "I;16L"}:
        sanitized_path = _sanitize_image_file(image_path)
        return ImageClip(sanitized_path), sanitized_path

    # Try opening the original image first; if that fails due to corrupted metadata,
    # try generating a metadata-free copy.
    try:
        return ImageClip(image_path), image_path
    except Exception as exc:
        logger.warning(
            f"failed to open image directly, trying sanitized copy: {image_path}, error: {str(exc)}"
        )
        sanitized_path = _sanitize_image_file(image_path)
        return ImageClip(sanitized_path), sanitized_path


_moviepy_reader_open_lock = threading.Lock()


def _open_video_clip_quietly(video_path: str, audio: bool = False) -> VideoFileClip:
    """
    Open a video file quietly, so MoviePy 2.1.x does not print ffmpeg probe info
    straight to stdout.

    Background:
    In the current dependency version, `FFMPEG_VideoReader` internally calls
    `print(self.infos)` and `print(ffmpeg command)`, which print
    `audio_found: False` when reading intermediate videos without an audio track.
    That is only input material metadata and does not mean the final video has no
    audio, but it misleads WebUI/terminal users into thinking generation failed.

    Implementation:
    1. Redirect stdout only during the short window that opens the VideoFileClip;
    2. Default to `audio=False`, because the project's video material stage does
       not need the materials' original audio; the final audio is attached in the
       `generate_video()` stage;
    3. If the dependency does print something, downgrade it to a debug log for
       troubleshooting when needed.
    """
    captured_stdout = io.StringIO()
    # redirect_stdout changes process-wide state. Overlapping reader opens can
    # restore each other's capture buffers instead of the original stdout.
    # Serialize this short construction window; clip processing stays parallel.
    with _moviepy_reader_open_lock:
        with redirect_stdout(captured_stdout):
            clip = VideoFileClip(video_path, audio=audio)

    moviepy_stdout = captured_stdout.getvalue().strip()
    if moviepy_stdout:
        logger.debug(
            "suppressed MoviePy video reader stdout for "
            f"{video_path}, chars: {len(moviepy_stdout)}"
        )

    return clip


def close_clip(clip):
    if clip is None:
        return
        
    try:
        # close main resources
        if hasattr(clip, 'reader') and clip.reader is not None:
            clip.reader.close()
            
        # close audio resources
        if hasattr(clip, 'audio') and clip.audio is not None:
            if hasattr(clip.audio, 'reader') and clip.audio.reader is not None:
                clip.audio.reader.close()
            del clip.audio
            
        # close mask resources
        if hasattr(clip, 'mask') and clip.mask is not None:
            if hasattr(clip.mask, 'reader') and clip.mask.reader is not None:
                clip.mask.reader.close()
            del clip.mask
            
        # handle child clips in composite clips
        if hasattr(clip, 'clips') and clip.clips:
            for child_clip in clip.clips:
                if child_clip is not clip:  # avoid possible circular references
                    close_clip(child_clip)
            
        # clear clip list
        if hasattr(clip, 'clips'):
            clip.clips = []
            
    except Exception as e:
        logger.error(f"failed to close clip: {str(e)}")
    
    del clip
    gc.collect()

def delete_files(files: List[str] | str):
    if isinstance(files, str):
        files = [files]

    # When looping clips to fill the video, the same temporary clip path appears
    # several times in the FFmpeg concat list. Concatenation must keep the
    # duplicates, but cleanup can only delete each file once; deduplicate here in
    # the original order so every caller gets idempotent behavior, and so repeated
    # FileNotFoundError messages are not logged after the first successful delete.
    unique_files = dict.fromkeys(file for file in files if file)
    for file in unique_files:
        try:
            os.remove(file)
        except FileNotFoundError:
            # Cleanup tolerates files that no longer exist, e.g. on FFmpeg failure
            # paths or when concurrent cleanup already removed them; this is not
            # something the user needs to deal with and should not clutter the
            # generation log.
            continue
        except OSError as e:
            # Permission, read-only filesystem or disk errors leave real temporary
            # files behind, so keep the warning to help locate environment problems
            # from the specific path and system error.
            logger.warning(f"failed to delete temporary file {file}: {str(e)}")


def get_bgm_file(bgm_type: str = "random", bgm_file: str = ""):
    if not bgm_type:
        return ""

    if bgm_file:
        try:
            resolved_bgm_file = bgm_service.resolve_bgm_file(bgm_file)
        except ValueError as exc:
            # bgm_file in an API request comes from user input, so it may only
            # resolve into the user BGM or built-in song directories, preventing
            # MoviePy from reading arbitrary server files such as config or keys.
            logger.warning(
                f"reject unsafe bgm file: {bgm_file}, error: {str(exc)}"
            )
            return ""
        return resolved_bgm_file

    if bgm_type == "random":
        files = bgm_service.list_bgm_files()
        # When the background music directory is empty, fall back to "no BGM" to
        # avoid random.choice([]) raising.
        if not files:
            logger.warning("no background music files found")
            return ""
        return random.choice(files)

    return ""


class _CanvasFit(NamedTuple):
    """How a source frame is resized and placed on the output canvas."""

    mode: VideoFitMode
    # Size of the resized source frame.
    width: int
    height: int
    # cover: top-left corner of the canvas-sized crop of the resized frame.
    # contain: top-left corner of the resized frame on the black canvas.
    x: int
    y: int


def _get_canvas_fit(
    source_size: tuple[int, int],
    target_size: tuple[int, int],
    fit_mode: VideoFitMode | str = VideoFitMode.cover,
) -> _CanvasFit | None:
    """
    Return the resize and crop/letterbox that fit a source onto the canvas, or
    None when the source already has the canvas size.

    The MoviePy and the FFmpeg clip renderers share this geometry, so both draw
    the same part of the footage at the same position.
    """
    source_width, source_height = (int(value) for value in source_size)
    target_width, target_height = (int(value) for value in target_size)
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError(
            "video dimensions must be positive: "
            f"source={source_width}x{source_height}, "
            f"target={target_width}x{target_height}"
        )

    mode = VideoFitMode(fit_mode)
    if (source_width, source_height) == (target_width, target_height):
        return None

    # Exact aspect-ratio matches do not need either a crop or a background.
    if source_width * target_height == source_height * target_width:
        return _CanvasFit(mode, target_width, target_height, 0, 0)

    width_scale = target_width / source_width
    height_scale = target_height / source_height

    if mode == VideoFitMode.cover:
        # ceil guarantees the resized clip covers the complete canvas despite
        # floating-point rounding. Any excess is removed symmetrically.
        scale_factor = max(width_scale, height_scale)
        resized_width = max(target_width, math.ceil(source_width * scale_factor))
        resized_height = max(target_height, math.ceil(source_height * scale_factor))
        return _CanvasFit(
            mode,
            resized_width,
            resized_height,
            max(0, (resized_width - target_width) // 2),
            max(0, (resized_height - target_height) // 2),
        )

    # contain preserves the legacy behavior: show the complete source frame,
    # centered over a black canvas when the aspect ratios differ. The offsets
    # are the ones MoviePy computes for with_position("center").
    scale_factor = min(width_scale, height_scale)
    resized_width = max(1, min(target_width, int(source_width * scale_factor)))
    resized_height = max(1, min(target_height, int(source_height * scale_factor)))
    return _CanvasFit(
        mode,
        resized_width,
        resized_height,
        int((target_width - resized_width) / 2),
        int((target_height - resized_height) / 2),
    )


def _fit_clip_to_canvas(
    clip,
    *,
    target_width: int,
    target_height: int,
    fit_mode: VideoFitMode | str = VideoFitMode.cover,
):
    """Resize a clip to an exact canvas using cover/crop or contain/letterbox."""
    target_width = int(target_width)
    target_height = int(target_height)
    fit = _get_canvas_fit(clip.size, (target_width, target_height), fit_mode)
    if fit is None:
        return clip

    resized_clip = clip.resized(new_size=(fit.width, fit.height))
    if (fit.width, fit.height) == (target_width, target_height):
        return resized_clip

    if fit.mode == VideoFitMode.cover:
        return resized_clip.cropped(
            x1=fit.x,
            y1=fit.y,
            width=target_width,
            height=target_height,
        )

    # The composite's own black background is the letterbox canvas. It is
    # opaque, so MoviePy does not build and encode a full-frame transparency
    # mask for every frame.
    return video_effects.OpaqueCompositeVideoClip(
        [resized_clip.with_position("center")], size=(target_width, target_height)
    ).with_duration(clip.duration)


def combine_videos(
    combined_video_path: str,
    video_paths: List[str],
    audio_file: str,
    video_aspect: VideoAspect = VideoAspect.portrait,
    video_concat_mode: VideoConcatMode = VideoConcatMode.random,
    video_transition_mode: VideoTransitionMode = None,
    max_clip_duration: int = 5,
    threads: int = 2,
    clip_speed: float = 1.0,
    video_fit_mode: VideoFitMode = VideoFitMode.cover,
    source_usage: dict[str, int] | None = None,
    source_groups: dict[str, str] | None = None,
    used_video_paths: List[str] | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> str:
    # Direct callers and persisted tasks can still supply the raw string.
    # Normalize it once for all downstream enum access.
    video_concat_mode = VideoConcatMode(video_concat_mode or VideoConcatMode.random)
    audio_clip = AudioFileClip(audio_file)
    try:
        # Only the narration audio duration is needed here to decide how long the
        # concatenated material video should be; audio_clip is not used afterwards.
        # Close it right after reading so early returns or error paths do not leak
        # the file handle.
        audio_duration = audio_clip.duration
    finally:
        close_clip(audio_clip)
    logger.info(f"audio duration: {audio_duration} seconds")
    logger.info(f"maximum clip duration: {max_clip_duration} seconds")
    required_video_duration = _get_required_video_duration(audio_duration)
    logger.info(
        f"required video duration: {required_video_duration:.2f} seconds "
        f"(audio duration + {_VIDEO_DURATION_SAFETY_MARGIN:.2f}s safety margin)"
    )

    # Handle API callers that do not pass a transition mode, so accessing .value
    # later does not crash.
    transition_value = getattr(video_transition_mode, "value", video_transition_mode)
    normalized_clip_speed = utils.normalize_clip_speed(clip_speed)
    if normalized_clip_speed != 1.0:
        # Log the effective value only once: it helps track down out-of-range API
        # parameters that got normalized, without repeating the same log in the
        # per-clip hot path.
        logger.info(f"clip playback speed: {normalized_clip_speed:.2f}x")
    # max_clip_duration limits the final playback duration in the video, not how
    # much of the source video is read. Playing 1.5 seconds of source footage at
    # 0.5x in MoviePy yields a 3-second clip, and playing 6 seconds at 2x also
    # yields a 3-second clip. So the source duration must be derived from the speed
    # before slicing; if 3 seconds were still read, slowed down and trimmed while
    # the next segment started at second 3 of the source, the 1.5 seconds of
    # footage in between would be skipped. This calculation also keeps the source
    # timeline continuous and non-overlapping at any speed.
    source_clip_duration = max_clip_duration * normalized_clip_speed
    output_dir = os.path.dirname(combined_video_path)

    aspect = VideoAspect(video_aspect)
    fit_mode = VideoFitMode(video_fit_mode)
    video_width, video_height = aspect.to_resolution()

    processed_clips = []
    subclipped_items = []
    # Sequential mode plays the first slice of every source before the others.
    # The other slices wait here and fill only the time that the first slices
    # leave, so footage repeats only after every slice has played.
    later_items: dict[str, list[SubClippedVideoClip]] = {}
    video_duration = 0
    for video_path in video_paths:
        clip = None
        try:
            clip = _open_video_clip_quietly(video_path)
            clip_duration = float(clip.duration)
            clip_w, clip_h = clip.size
            if (
                not math.isfinite(clip_duration)
                or clip_duration <= 0
                or not all(
                    math.isfinite(float(dimension)) and float(dimension) > 0
                    for dimension in (clip_w, clip_h)
                )
            ):
                raise ValueError("invalid video duration or dimensions")
        except Exception as exc:
            logger.warning(
                f"skipping unreadable video source: path={video_path}, error={exc}"
            )
            continue
        finally:
            close_clip(clip)
        
        start_time = 0
        segments = []

        while start_time < clip_duration:
            end_time = min(start_time + source_clip_duration, clip_duration)

            # Keep every valid segment.
            # This neither drops materials where "the whole video is shorter than
            # max_clip_duration" nor swallows the short tail left at the end of a
            # long video.
            if end_time > start_time:
                segments.append(
                    SubClippedVideoClip(
                        file_path=video_path,
                        start_time=start_time,
                        end_time=end_time,
                        width=clip_w,
                        height=clip_h,
                        source_file_path=video_path,
                    )
                )

            start_time = end_time

        if video_concat_mode.value == VideoConcatMode.sequential.value:
            subclipped_items.append(segments[0])
            later_items[video_path] = segments[1:]
        else:
            subclipped_items.extend(segments)

    subclipped_items = _prioritize_unique_source_clips(
        subclipped_items=subclipped_items,
        concat_mode=video_concat_mode,
        **({"source_usage": source_usage, "source_groups": source_groups}
           if source_usage is not None else {}),
    )
    # Sequential mode appends its later slices after this index. They only fill
    # narration that the first slices leave uncovered.
    first_item_count = len(subclipped_items)
    if later_items:
        # One more slice of each source per round, in the order the first slices play.
        sources = dict.fromkeys(item.source_file_path for item in subclipped_items)
        rounds = itertools.zip_longest(*(later_items[source] for source in sources))
        subclipped_items += [item for row in rounds for item in row if item is not None]
        
    logger.debug(f"total subclipped items: {len(subclipped_items)}")
    
    def reserve_clip_file() -> str:
        # Write each candidate clip to a unique temporary file. Threads must not
        # share the same output path. Distinct combinations can share a
        # task/output directory. Reserve an owned path so their encoders and
        # cleanup never share a clip.
        with tempfile.NamedTemporaryFile(
            dir=output_dir or ".", prefix="temp-clip-", suffix=".mp4", delete=False
        ) as temporary_clip:
            return temporary_clip.name

    def render_clip_with_ffmpeg(index, subclipped_item):
        """
        Render one clip with a single FFmpeg command. Returns None for a slice
        shorter than one frame and raises when FFmpeg fails.

        The timeline mirrors the MoviePy path step by step: speed change, then
        the transition over min(1 s, clip duration), then the max-duration trim.
        """
        clip_duration = subclipped_item.end_time - subclipped_item.start_time
        if normalized_clip_speed != 1.0:
            # As MoviePy's with_speed_scaled computes it.
            clip_duration = 1.0 * clip_duration / normalized_clip_speed
        transition_duration = min(1.0, clip_duration)
        fade_type = _FFMPEG_CLIP_FADE_TYPES.get(transition_value)
        # FadeOut ends at the end of the clip before the max-duration trim.
        fade_start = clip_duration - transition_duration if fade_type == "out" else 0.0
        if clip_duration > max_clip_duration:
            clip_duration = max_clip_duration
        # The frame count MoviePy writes for this duration; see the MoviePy path.
        frame_count = int(clip_duration * fps)
        if not frame_count:
            logger.debug(
                f"skipping clip {index + 1}: {clip_duration:.3f}s is shorter "
                "than one frame"
            )
            return None

        clip_file = reserve_clip_file()
        try:
            _render_clip_with_ffmpeg(
                subclipped_item.file_path,
                clip_file,
                start_time=subclipped_item.start_time,
                end_time=subclipped_item.end_time,
                clip_speed=normalized_clip_speed,
                source_size=(subclipped_item.width, subclipped_item.height),
                canvas_size=(video_width, video_height),
                fit_mode=fit_mode,
                frame_count=frame_count,
                codec=_get_configured_video_codec(),
                fade_type=fade_type,
                fade_start=fade_start,
                fade_duration=transition_duration,
            )
        except BaseException:
            # FFmpeg may leave a truncated MP4 behind when it fails.
            delete_files(clip_file)
            raise
        return SubClippedVideoClip(
            file_path=clip_file,
            duration=frame_count / fps,
            width=subclipped_item.width,
            height=subclipped_item.height,
            source_file_path=subclipped_item.source_file_path,
        )

    # Add downloaded clips over and over until the duration of the audio (max_duration) has been reached
    def process_one_clip(indexed_item):
        """
        Trim, speed-adjust and transition one source clip, then write it out.
        Returns None on failure.

        Clips without a transition or with a fade are rendered by FFmpeg alone;
        the other transitions, and any clip FFmpeg fails to render, use MoviePy.
        """
        index, subclipped_item = indexed_item
        logger.debug(
            f"processing clip {index + 1}: {subclipped_item.width}x{subclipped_item.height}, "
            f"source: {os.path.basename(subclipped_item.source_file_path)}"
        )
        if transition_value not in _MOVIEPY_CLIP_TRANSITIONS:
            try:
                return render_clip_with_ffmpeg(index, subclipped_item)
            except TimeoutError as exc:
                # MoviePy would stall on the same encoder.
                logger.error(f"failed to process clip: {str(exc)}")
                return None
            except Exception as exc:
                logger.warning(
                    f"ffmpeg failed to render clip {index + 1}, "
                    f"retrying with MoviePy: {str(exc)}"
                )
        return render_clip_with_moviepy(index, subclipped_item)

    def render_clip_with_moviepy(index, subclipped_item):
        """Trim, speed-adjust, fit and transition one clip with MoviePy."""
        source_clip = None
        clip = None
        clip_file = None
        try:
            source_clip = _open_video_clip_quietly(subclipped_item.file_path)
            clip = source_clip.subclipped(
                subclipped_item.start_time, subclipped_item.end_time
            )
            # Playback speed is a property of the material itself and should be
            # applied before transitions, so one-second transitions like Fade/Slide
            # do not become 0.5 or 2 seconds along with the material speed. The
            # later max-duration trim remains a safety net for floating-point error
            # or abnormal material durations, so final clips never exceed the
            # configured limit.
            if normalized_clip_speed != 1.0:
                clip = clip.with_speed_scaled(normalized_clip_speed)
            # Normalize every source clip before transitions are applied. In cover mode
            # the clip fills the canvas and the excess edges are cropped; contain keeps
            # the complete source frame and uses black bars for the unused area.
            clip_w, clip_h = clip.size
            if clip_w != video_width or clip_h != video_height:
                clip_ratio = clip.w / clip.h
                video_ratio = video_width / video_height
                logger.debug(
                    "resizing clip, "
                    f"source: {clip_w}x{clip_h}, ratio: {clip_ratio:.2f}, "
                    f"target: {video_width}x{video_height}, ratio: {video_ratio:.2f}, "
                    f"fit_mode: {fit_mode.value}"
                )
                clip = _fit_clip_to_canvas(
                    clip,
                    target_width=video_width,
                    target_height=video_height,
                    fit_mode=fit_mode,
                )

            shuffle_side = random.choice(["left", "right", "top", "bottom"])
            # Short footage and faster playback can leave less than one second.
            # Keep the chosen transition inside the rendered clip's timeline.
            transition_duration = min(1.0, clip.duration)
            if transition_value == VideoTransitionMode.fade_in.value:
                clip = video_effects.fadein_transition(clip, transition_duration)
            elif transition_value == VideoTransitionMode.fade_out.value:
                clip = video_effects.fadeout_transition(clip, transition_duration)
            elif transition_value == VideoTransitionMode.slide_in.value:
                clip = video_effects.slidein_transition(clip, transition_duration, shuffle_side)
            elif transition_value == VideoTransitionMode.slide_out.value:
                clip = video_effects.slideout_transition(clip, transition_duration, shuffle_side)
            elif transition_value == VideoTransitionMode.zoom_in.value:
                clip = video_effects.zoomin_transition(clip, 1)
            elif transition_value == VideoTransitionMode.zoom_out.value:
                clip = video_effects.zoomout_transition(clip, 1)
            elif transition_value == VideoTransitionMode.shuffle.value:
                transition_funcs = [
                    lambda c: video_effects.fadein_transition(c, transition_duration),
                    lambda c: video_effects.fadeout_transition(c, transition_duration),
                    lambda c: video_effects.slidein_transition(c, transition_duration, shuffle_side),
                    lambda c: video_effects.slideout_transition(c, transition_duration, shuffle_side),
                    lambda c: video_effects.zoomin_transition(c, 1),
                    lambda c: video_effects.zoomout_transition(c, 1),
                ]
                shuffle_transition = random.choice(transition_funcs)
                clip = shuffle_transition(clip)

            if clip.duration > max_clip_duration:
                clip = clip.subclipped(0, max_clip_duration)

            # MoviePy writes int(duration * fps) frames, so the file can be up to
            # one frame shorter than clip.duration: at 1.1x, the 2 second clip
            # cut from 8.8 to 11.0 seconds of the footage is (11.0 - 8.8) / 1.1 =
            # 1.9999999999999991 seconds, written as 59 frames. Count the frames
            # that are written. Over many clips the difference exceeds the
            # safety margin, and the video ends before the narration.
            frame_count = int(clip.duration * fps)
            if not frame_count:
                # The slice would be an MP4 without frames, and covers nothing.
                logger.debug(
                    f"skipping clip {index + 1}: {clip.duration:.3f}s is shorter "
                    "than one frame"
                )
                return None

            clip_file = reserve_clip_file()
            _write_videofile_with_codec_fallback(
                clip,
                clip_file,
                codec=_get_configured_video_codec(),
                logger=None,
                fps=fps,
            )

            clip_duration_saved = frame_count / fps
            processed_clip = SubClippedVideoClip(
                file_path=clip_file,
                duration=clip_duration_saved,
                width=clip_w,
                height=clip_h,
                source_file_path=subclipped_item.source_file_path,
            )
            clip_file = None
            return processed_clip
        except Exception as exc:
            logger.error(f"failed to process clip: {str(exc)}")
            return None
        finally:
            # The derived clip shares its FFmpeg reader with the source. If
            # subclipping itself failed, close the original source instead.
            close_clip(clip if clip is not None else source_clip)
            # MoviePy may leave a truncated MP4 even when encoding raises. It
            # was never returned, so concat cleanup cannot see it.
            # Close the reader first so Windows can remove the partial file.
            if clip_file:
                delete_files(clip_file)

    # Clips are always processed in a thread pool. Per-clip logs are the only
    # progress info for this stage, and only after binding them to the thread that
    # started composition can the WebUI task log collect them.
    process_clip_in_task_scope = logging_utils.bind_log_scope(process_one_clip)
    clip_processing_workers = 1
    if len(subclipped_items) >= 2:
        clip_processing_workers = min(_get_clip_processing_concurrency(), len(subclipped_items))
    with ThreadPoolExecutor(
        max_workers=clip_processing_workers,
        thread_name_prefix="clip-process",
    ) as executor:
        next_candidate_index = 0
        while (
            next_candidate_index < len(subclipped_items)
            and video_duration < required_video_duration
        ):
            remaining_duration = required_video_duration - video_duration
            batch = []
            batch_duration = 0.0
            candidate_index = next_candidate_index
            while candidate_index < len(subclipped_items) and batch_duration < remaining_duration:
                if (
                    candidate_index >= first_item_count
                    and video_duration + batch_duration >= audio_duration
                ):
                    # The narration is covered, so this slice would start where the
                    # final max_duration cut ends the video. As on main, the loop below
                    # fills the safety margin with a clip that is already encoded.
                    break
                subclipped_item = subclipped_items[candidate_index]
                source_duration = subclipped_item.end_time - subclipped_item.start_time
                output_duration = min(
                    max_clip_duration,
                    source_duration / normalized_clip_speed,
                )
                batch.append((candidate_index, subclipped_item))
                batch_duration += output_duration
                candidate_index += 1
            if not batch:
                break
            for processed_clip in executor.map(process_clip_in_task_scope, batch):
                if processed_clip is None:
                    continue
                processed_clips.append(processed_clip)
                video_duration += processed_clip.duration
                # Each 4K clip takes over ten seconds to process; reporting the
                # covered duration per clip lets the logs and progress bar show
                # that this stage is still moving.
                logger.info(
                    f"processed clip {len(processed_clips)}: "
                    f"{video_duration:.1f} of {required_video_duration:.1f}s covered"
                )
                _report_clip_progress(
                    progress_callback, video_duration, required_video_duration
                )
            next_candidate_index = candidate_index
    
    # loop processed clips until the video duration covers the audio duration and the small safety margin.
    if video_duration < required_video_duration:
        logger.warning(
            f"video duration ({video_duration:.2f}s) is shorter than required duration "
            f"({required_video_duration:.2f}s), looping clips to match audio length."
        )
        base_clips = processed_clips.copy()
        for clip in itertools.cycle(base_clips):
            if video_duration >= required_video_duration:
                break
            processed_clips.append(clip)
            video_duration += clip.duration
        logger.info(
            f"video duration: {video_duration:.2f}s, audio duration: {audio_duration:.2f}s, "
            f"required duration: {required_video_duration:.2f}s, "
            f"looped {len(processed_clips)-len(base_clips)} clips"
        )
     
    # merge video clips progressively, avoid loading all videos at once to avoid memory overflow
    logger.info("starting clip merging process")
    if not processed_clips:
        if video_paths:
            raise RuntimeError("no readable video clips available for merging")
        logger.warning("no clips available for merging")
        return combined_video_path
    
    clip_files = [clip.file_path for clip in processed_clips]
    logger.info(f"concatenating {len(clip_files)} clips with ffmpeg")
    try:
        concat_video_clips_with_ffmpeg(
            clip_files=clip_files,
            output_file=combined_video_path,
            threads=threads,
            output_dir=output_dir,
            max_duration=audio_duration,
        )
        if used_video_paths is not None:
            # Exclude safety-margin clips that FFmpeg trims entirely from the output.
            elapsed = 0.0
            for clip in processed_clips:
                if elapsed >= audio_duration:
                    break
                used_video_paths.append(clip.source_file_path)
                elapsed += clip.duration
    finally:
        # FFmpeg failures and timeouts must not strand one encoded MP4 per clip.
        # Repeated clips share a path; delete_files already deduplicates them.
        delete_files(clip_files)
            
    logger.info("video combining completed")
    return combined_video_path


def wrap_text(text, max_width, font="Arial", fontsize=60, *, shaped=None, fallbacks=None):
    # Subtitle wrapping must happen before the TextClip is actually created;
    # otherwise MoviePy computes the render area from the raw text only. PIL
    # measures the width with the current font and size here so each line stays
    # within the usable video width as far as possible, keeping large font sizes or
    # long sentences and unbroken tokens from overflowing the frame.
    # Subtitles containing Arabic script are shaped and drawn by khatt as a whole
    # (see subtitle_shaping), so every line produced by manual line breaks
    # (including English translation lines among them) must be measured with khatt.
    if shaped is None:
        shaped = subtitle_shaping.needs_shaping(text)
    if "\n" in text:
        # Hard breaks in SRT text are separate layout lines. Measuring a token
        # across a newline makes Pillow count both lines as one wide string,
        # then character wrapping can split an otherwise fitting word.
        wrapped_lines = [
            wrap_text(
                line, max_width, font=font, fontsize=fontsize, shaped=shaped, fallbacks=fallbacks
            )
            for line in text.split("\n")
        ]
        return "\n".join(line for line, _ in wrapped_lines), sum(
            height for _, height in wrapped_lines
        )

    # Arabic-script text must be measured with the shaped glyphs and with the font
    # actually used for drawing (the fallback font for missing glyphs) so wrapping
    # and height match the final subtitle; unshaped, Pillow measures the widths of
    # disconnected standalone glyphs. Each manually broken line is already its own
    # paragraph (e.g. a line of English translation under the Arabic), while
    # automatically wrapped lines carry the original paragraph's direction mark,
    # which is included when measuring too so measurement and rendering direction
    # agree. Characters the fallback font cannot draw (e.g. mixed-in Cyrillic) are
    # drawn with the selected font and are counted the same way when measuring
    # (see subtitle_shaping.fallback_fonts).
    direction_mark = ""
    if shaped:
        selected_font = font
        font, _ = subtitle_shaping.resolve_font(font, text)
        if fallbacks is None:
            fallbacks = subtitle_shaping.fallback_fonts(font, selected_font)
        if text.strip():
            direction_mark = subtitle_shaping.direction_mark(text)
    shaped_font_path = font
    font = ImageFont.truetype(font, fontsize)
    max_width = int(max_width)

    # getbbox() returns "the visible ink height of the current glyphs", not the
    # font's line height. English containing only characters without descenders,
    # such as A, m and n, lacks the descent, and with multiple lines this error
    # accumulates line by line until the TextClip's last line gets clipped by the
    # canvas. ascent + descent come from the font itself, are unaffected by the
    # specific language or character mix, and match MoviePy's baseline drawing model.
    ascent, descent = font.getmetrics()
    line_height = int(ascent + descent)
    if line_height <= 0:
        # Normal TrueType/OpenType fonts never get here; keep a diagnostic log and
        # a font-size fallback so a broken or unusual font returning bad metrics
        # does not produce zero-height subtitles.
        logger.warning(
            "invalid subtitle font metrics, fallback to font size: "
            f"ascent={ascent}, descent={descent}, fontsize={fontsize}"
        )
        line_height = max(1, int(fontsize))

    def get_text_size(inner_text):
        inner_text = inner_text.strip()
        if not inner_text:
            return 0, line_height
        if shaped:
            width = subtitle_shaping.text_width(
                direction_mark + inner_text, shaped_font_path, fontsize, fallbacks
            )
            return width, line_height
        left, top, right, bottom = font.getbbox(inner_text)
        # bbox is still suitable for measuring the actual width needed for wrapping;
        # the height must always use the stable font line height.
        return right - left, line_height

    width, height = get_text_size(text)
    if width <= max_width:
        # SRT entries may contain manual line breaks by the author. Even if the
        # whole text needs no further wrapping by width, the canvas height must
        # still be based on the existing line count, or the second and later lines
        # get clipped.
        return direction_mark + text, (text.count("\n") + 1) * line_height

    def attached_text_units(token):
        units = []
        for char in token:
            if units and unicodedata.category(char).startswith("M"):
                units[-1] += char
            else:
                units.append(char)
        return units

    def split_long_token(token):
        # When a token is too wide on its own (e.g. a very long word, URL or a
        # long run of text without spaces), fall back to splitting by
        # character. The key point: when the candidate becomes too wide, commit
        # the previous still-valid current first, then put the current character
        # on the next line; never stuff the too-wide character back into the
        # previous line.
        lines = []
        current = ""
        for char in attached_text_units(token):
            candidate = f"{current}{char}"
            candidate_width, _ = get_text_size(candidate)
            if candidate_width <= max_width or not current:
                current = candidate
                continue
            lines.append(current)
            current = char
        if current:
            lines.append(current)
        return lines

    lines = []
    current = ""
    words = text.split(" ")
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        candidate_width, _ = get_text_size(candidate)
        if candidate_width <= max_width:
            current = candidate
            continue

        if current:
            lines.append(current)

        word_width, _ = get_text_size(word)
        if word_width <= max_width:
            current = word
        else:
            # The last piece still does not fill a whole line, so following words
            # should keep trying to attach after it; otherwise every overlong word
            # would be followed by an extra line.
            pieces = split_long_token(word)
            lines.extend(pieces[:-1])
            current = pieces[-1] if pieces else ""

    if current:
        lines.append(current)

    line_start_punctuation = ",.!?;:)]}”’"
    # Arabic-script words must not be split (that would break letter joining), so
    # skip the punctuation adjustment below.
    for index in range(1, 1 if shaped else len(lines)):
        # When a long token is split by character, a closing punctuation
        # mark such as a full stop or comma may end up alone on the next line,
        # stretching the subtitle background so it looks like a small dot dropped
        # below the text. Without redesigning the wrapping algorithm, move the last
        # character of the previous line in front of the punctuation line so the
        # punctuation stays with the text; common closing punctuation is
        # supported.
        if not lines[index] or lines[index][0] not in line_start_punctuation:
            continue
        if len(lines[index - 1]) <= 1:
            continue

        previous_units = attached_text_units(lines[index - 1])
        if len(previous_units) <= 1:
            continue
        last_unit = previous_units[-1]
        candidate = f"{last_unit}{lines[index]}"
        candidate_width, _ = get_text_size(candidate)
        if candidate_width <= max_width:
            lines[index] = candidate
            lines[index - 1] = lines[index - 1][:-len(last_unit)]

    result = "\n".join(
        direction_mark + line.strip() for line in lines if line.strip()
    ).strip()
    # The height is based on the final result. Explicit line breaks in the original
    # text may remain inside a token, in which case the length of the temporary
    # lines list does not equal the number of lines MoviePy actually renders.
    height = (result.count("\n") + 1) * line_height
    return result, height


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    # Match the Pillow color syntax accepted by subtitle preflight.
    # The background clip sets opacity separately from the color value.
    if isinstance(color, str):
        try:
            return ImageColor.getcolor(color, "RGB")
        except (ValueError, TypeError):
            pass
    return (0, 0, 0)


def _rounded_subtitle_background_clip(
    width: int,
    height: int,
    color: str,
    alpha: int = 140,
    radius: int = 16,
) -> ImageClip:
    # The new subtitle background is used only when the user explicitly enables it:
    # a rounded, semi-transparent panel is drawn as an RGBA image and handed to
    # MoviePy as a transparent ImageClip for compositing. This leaves the default
    # path completely unchanged while making it cheap to try a softer subtitle look.
    rgb = _hex_to_rgb(color)
    safe_alpha = max(0, min(255, int(alpha)))
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, max(0, width - 1), max(0, height - 1)],
        radius=max(0, int(radius)),
        fill=(rgb[0], rgb[1], rgb[2], safe_alpha),
    )
    return ImageClip(np.array(img), transparent=True)


def _get_visible_center_position(
    text_clip: TextClip,
    container_width: int,
    container_height: int,
) -> tuple[int, int]:
    """
    Center a TextClip in its background container by the text's actual visible pixels.

    MoviePy's TextClip creates a transparent canvas based on the font's line height
    and baseline. In many fonts the visible glyphs are not at the geometric center
    of that canvas, so `with_position("center")` centers the whole transparent
    canvas and the subtitle looks too high or too low. This reads the TextClip's
    transparency mask and computes the offset only from the bbox of pixels that
    are actually drawn, so the text the user sees is visually centered in the
    subtitle background.
    """
    x = int(round((container_width - text_clip.w) / 2))
    y = int(round((container_height - text_clip.h) / 2))

    try:
        if text_clip.mask is None:
            return x, y

        mask_frame = text_clip.mask.get_frame(0)
        ys, _ = np.where(mask_frame > 0.01)
        if len(ys) == 0:
            return x, y

        visible_top = int(ys.min())
        visible_bottom = int(ys.max())
        visible_height = visible_bottom - visible_top + 1
        y = int(round((container_height - visible_height) / 2 - visible_top))
    except Exception as exc:
        logger.debug(f"failed to center subtitle text by visible mask: {str(exc)}")

    return x, y


def validate_subtitle_colors(params: VideoParams) -> None:
    """Reject colors Pillow cannot render, before generation services run."""
    if not params.subtitle_enabled:
        return
    colors = [("text_fore_color", params.text_fore_color)]
    # Rendering truncates the width to an integer; a zero-width stroke is unused.
    if int(params.stroke_width) > 0:
        colors.append(("stroke_color", params.stroke_color))
    if isinstance(params.text_background_color, str):
        colors.append(("text_background_color", params.text_background_color))
    for field, value in colors:
        if value is None:
            continue
        try:
            ImageColor.getcolor(value, "RGBA")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid subtitle color: {field}") from exc


def subtitle_colors_are_indistinguishable(params: VideoParams) -> bool:
    """Detect same-color subtitle text and background, so the user can be warned."""
    if not params.subtitle_enabled or not params.text_background_color:
        return False

    def normalize_color(value):
        if isinstance(value, bool):
            return "#000000" if value else ""
        return str(value or "").strip().lower()

    text_color = normalize_color(params.text_fore_color)
    background_color = normalize_color(params.text_background_color)
    return bool(text_color and text_color == background_color)


@lru_cache(maxsize=64)
def _subtitle_font_supports_sample(font_path: str, sample: str) -> bool:
    """Check the font has the sample text's glyphs, caching repeated checks."""
    try:
        font = ImageFont.truetype(font_path, 30)
        missing_mask = font.getmask("\U0010ffff")
        missing_signature = (
            missing_mask.size,
            missing_mask.getbbox(),
            bytes(missing_mask),
        )
        for char in sample:
            char_mask = font.getmask(char)
            char_signature = (
                char_mask.size,
                char_mask.getbbox(),
                bytes(char_mask),
            )
            if char_mask.getbbox() is None or char_signature == missing_signature:
                return False
        return True
    except Exception as e:
        # A failed font probe should not stop the user from generating; keep the log
        # for troubleshooting environment compatibility issues.
        logger.warning(f"failed to inspect subtitle font glyphs: {font_path}, {e}")
        return True


def subtitle_font_supports_text(font_path: str, text: str) -> bool:
    """
    Check whether the font can draw the letters and digits in the text, ignoring
    whitespace and punctuation.
    """
    sample = "".join(
        dict.fromkeys(
            char
            for char in str(text or "")
            if unicodedata.category(char)[0] in {"L", "N"}
        )
    )[:64]
    if not sample:
        return True
    if subtitle_shaping.needs_shaping(sample):
        # Arabic-script text is drawn by khatt, which switches to a fallback font
        # when the selected font lacks glyphs: check whether the fonts actually used
        # for drawing can render every letter and digit.
        return subtitle_shaping.supports_text(font_path, sample)
    return _subtitle_font_supports_sample(font_path, sample)


def generate_video(
    video_path: str,
    audio_path: str,
    subtitle_path: str,
    output_file: str,
    params: VideoParams,
    bgm_file_override: str | None = None,
) -> bool:
    """
    Compose the final video and return whether background music processing succeeded.

    The return value only describes the BGM status: True when no BGM was requested
    or it was mixed successfully; False when BGM was requested but loading, effects
    or mixing failed. Even when BGM fails, a narration-only video is still produced,
    leaving it to the task orchestration layer to decide whether to show the user a
    degradation warning.
    """
    aspect = VideoAspect(params.video_aspect)
    video_width, video_height = aspect.to_resolution()

    logger.info(f"generating video: {video_width} x {video_height}")
    logger.info(f"  ① video: {video_path}")
    logger.info(f"  ② audio: {audio_path}")
    logger.info(f"  ③ subtitle: {subtitle_path}")
    logger.info(f"  ④ output: {output_file}")

    # Windows file-lock workaround (upstream issue #217):
    # PermissionError: [WinError 32] The process cannot access the file because it is being used by another process: 'final-1.mp4.tempTEMP_MPY_wvf_snd.mp3'
    # write into the same directory as the output file
    output_dir = os.path.dirname(output_file)

    font_path = ""
    if params.subtitle_enabled:
        if not params.font_name:
            params.font_name = const.DEFAULT_FONT_NAME
        # The API entry point already pre-checks this, but the WebUI, CLI and
        # internal calls can still reach the render layer directly. Always verify by
        # real path that the font stays inside resource/fonts, blocking absolute
        # paths, ../ traversal and symlinks pointing outside the directory, before
        # handing it to PIL/MoviePy to open.
        try:
            font_path = file_security.resolve_path_within_directory(
                utils.font_dir(), params.font_name
            )
        except ValueError as exc:
            # Saved settings and restored tasks may still name a font that is no
            # longer installed (such as a font removed in an update). Render with the
            # default font instead of failing the whole video; paths outside the
            # font directory are still rejected.
            if str(exc) != "file does not exist" or params.font_name == const.DEFAULT_FONT_NAME:
                raise
            logger.warning(
                f"subtitle font not found, using {const.DEFAULT_FONT_NAME}: {params.font_name}"
            )
            params.font_name = const.DEFAULT_FONT_NAME
            font_path = file_security.resolve_path_within_directory(
                utils.font_dir(), params.font_name
            )
        if os.name == "nt":
            font_path = font_path.replace("\\", "/")

        logger.info(f"  ⑤ font: {font_path}")

    def resolve_subtitle_background_color():
        # Legacy parameter compatibility: `text_background_color` in the API may be
        # either a boolean or an actual color string. Normalize it here so True/False
        # is never passed straight to TextClip with unpredictable rendering results.
        if isinstance(params.text_background_color, bool):
            return "#000000" if params.text_background_color else None
        return params.text_background_color

    # The font for Arabic-script subtitles is decided once from all subtitles of the
    # whole video (see where subtitles are loaded), so subtitles in the same video do
    # not switch back and forth between two fonts.
    shaped_font = font_path

    def create_text_clip(subtitle_item):
        params.font_size = int(params.font_size)
        params.stroke_width = int(params.stroke_width)
        phrase = subtitle_item[1]
        shaped = subtitle_shaping.needs_shaping(phrase)
        clip_font = shaped_font if shaped else font_path
        clip_fallbacks = subtitle_shaping.fallback_fonts(shaped_font, font_path) if shaped else []
        max_width = video_width * 0.9
        bg_color = resolve_subtitle_background_color()
        rounded_bg_enabled = bool(
            getattr(params, "rounded_subtitle_background", False) and bg_color
        )
        has_subtitle_background = bool(bg_color)
        # The rounded background is sized to the real text width, so its side
        # padding should be more restrained; the old rectangular background keeps
        # larger safety margins so long subtitles from legacy configs do not touch
        # the edges or get clipped.
        padding_ratio = 0.4 if rounded_bg_enabled else 0.6
        pad_x = int(params.font_size * padding_ratio) if has_subtitle_background else 0
        # The subtitle background needs clear horizontal padding around the text.
        # Subtract the padding from the usable width before wrapping, so long
        # English text or large font sizes that exactly fill 90% of the video width
        # do not end up touching the edge of the background box and looking
        # clipped. Both plain rectangular and rounded backgrounds use this logic;
        # subtitles without a background keep the original maximum width.
        text_max_width = max(1, int(max_width) - 2 * pad_x)
        wrapped_txt, txt_height = wrap_text(
            phrase,
            max_width=text_max_width,
            font=clip_font,
            fontsize=params.font_size,
            fallbacks=clip_fallbacks,
        )
        interline = int(params.font_size * 0.25)
        line_count = wrapped_txt.count("\n") + 1
        vertical_padding = int(params.font_size * 0.35)
        # Pillow/MoviePy expand the stroke above and below the glyphs and count that
        # in each line's advance height. Adding stroke padding only once around the
        # whole subtitle block would still let the error accumulate line by line
        # for multi-line text with thick strokes. The stroke space on both sides is
        # counted per actual line here: the default thin stroke adds only a little
        # height, while "small font + thick stroke + multiple lines" still renders
        # completely.
        stroke_padding = int(params.stroke_width * 2 * line_count)
        text_clip_margin_y = max(
            int(params.font_size * 0.3), int(params.stroke_width * 2)
        )
        # With `method=label`, MoviePy shrinks the text box height automatically,
        # and with multi-line subtitles, strokes or background colors it tends to
        # clip the lower half of the last line. Pass a more conservative height
        # explicitly here that includes line spacing and extra top/bottom padding,
        # so both the subtitle background box and the text render completely.
        clip_h = int(
            txt_height
            + vertical_padding
            + (interline * line_count)
            + stroke_padding
        )

        if rounded_bg_enabled:
            # The rounded background should hug the text width instead of using 90%
            # of the video width. Measure the longest line with PIL first, then add
            # horizontal padding, so short subtitles do not get an overly wide panel.
            try:
                if shaped:
                    # Arabic-script text is measured with the shaped glyphs and the
                    # font actually used for drawing.
                    text_w = max(
                        subtitle_shaping.text_width(
                            line, clip_font, params.font_size, clip_fallbacks
                        )
                        for line in wrapped_txt.split("\n")
                    )
                else:
                    font = ImageFont.truetype(font_path, params.font_size)
                    text_w = max(
                        int(font.getbbox(line)[2] - font.getbbox(line)[0])
                        for line in wrapped_txt.split("\n")
                    )
            except Exception as exc:
                logger.warning(
                    f"failed to measure subtitle text width, fallback to max width: {str(exc)}"
                )
                text_w = int(max_width)

            box_w = max(1, min(int(max_width), text_w + 2 * pad_x))
            radius = max(8, int(params.font_size * 0.4))
            text_clip = subtitle_shaping.text_clip(
                TextClip,
                shaped_font=shaped_font,
                text=wrapped_txt,
                font=font_path,
                font_size=params.font_size,
                color=params.text_fore_color,
                bg_color=None,
                stroke_color=params.stroke_color,
                stroke_width=params.stroke_width,
                interline=interline,
                size=(box_w, None),
                text_align="center",
                margin=(0, text_clip_margin_y),
            )
            clip_h = max(clip_h, text_clip.h)
            bg_clip = _rounded_subtitle_background_clip(
                width=box_w,
                height=clip_h,
                color=bg_color,
                alpha=140,
                radius=radius,
            )
            text_position = _get_visible_center_position(text_clip, box_w, clip_h)
            _clip = CompositeVideoClip(
                [bg_clip, text_clip.with_position(text_position)],
                size=(box_w, clip_h),
            )
        elif bg_color:
            size = (
                int(max_width),
                clip_h,
            )
            text_clip = subtitle_shaping.text_clip(
                TextClip,
                shaped_font=shaped_font,
                text=wrapped_txt,
                font=font_path,
                font_size=params.font_size,
                color=params.text_fore_color,
                bg_color=None,
                stroke_color=params.stroke_color,
                stroke_width=params.stroke_width,
                interline=interline,
                size=(int(max_width), None),
                text_align="center",
                margin=(0, text_clip_margin_y),
            )
            size = (size[0], max(size[1], text_clip.h))
            bg_clip = _rounded_subtitle_background_clip(
                width=size[0],
                height=size[1],
                color=bg_color,
                alpha=255,
                radius=0,
            )
            text_position = _get_visible_center_position(text_clip, size[0], size[1])
            _clip = CompositeVideoClip(
                [bg_clip, text_clip.with_position(text_position)],
                size=size,
            )
        else:
            size = (
                int(max_width),
                clip_h,
            )
            if shaped:
                # khatt sizes the canvas to fit all the ink (e.g. Quranic pause marks
                # that rise above the font's ascender), and the fixed height from the
                # formula above could clip them, so measure the natural height first.
                with subtitle_shaping.text_clip(
                    TextClip,
                    shaped_font=shaped_font,
                    text=wrapped_txt,
                    font=font_path,
                    font_size=params.font_size,
                    stroke_width=params.stroke_width,
                    interline=interline,
                    size=(size[0], None),
                    text_align="center",
                ) as natural:
                    size = (size[0], max(size[1], natural.h))
            _clip = subtitle_shaping.text_clip(
                TextClip,
                shaped_font=shaped_font,
                text=wrapped_txt,
                font=font_path,
                font_size=params.font_size,
                color=params.text_fore_color,
                bg_color=None,
                stroke_color=params.stroke_color,
                stroke_width=params.stroke_width,
                interline=interline,
                size=size,
                text_align="center",
            )
        duration = subtitle_item[0][1] - subtitle_item[0][0]
        _clip = _clip.with_start(subtitle_item[0][0])
        _clip = _clip.with_end(subtitle_item[0][1])
        _clip = _clip.with_duration(duration)

        # The bounce animation is enabled only when the user explicitly picks it; the
        # default "none" keeps the original subtitle rendering path unchanged.
        anim_type = getattr(params, "subtitle_animation", "none")
        if anim_type in ("pop_spring", "spring", "pop"):
            _clip = _apply_subtitle_spring_animation(_clip, duration)

        if params.subtitle_position == "bottom":
            _clip = _clip.with_position(("center", video_height * 0.95 - _clip.h))
        elif params.subtitle_position == "top":
            _clip = _clip.with_position(("center", video_height * 0.05))
        elif params.subtitle_position in ("two_thirds_bottom", "two_thirds", "2/3_bottom"):
            # 2/3 from the bottom = 1/3 from the top: y = (video_height - _clip.h) * (1/3)
            y_two_thirds = (video_height - _clip.h) / 3.0
            _clip = _clip.with_position(("center", y_two_thirds))
        elif params.subtitle_position == "custom":
            # Ensure the subtitle is fully within the screen bounds
            margin = 10  # Additional margin, in pixels
            max_y = video_height - _clip.h - margin
            min_y = margin
            custom_y = (video_height - _clip.h) * (params.custom_position / 100)
            custom_y = max(
                min_y, min(custom_y, max_y)
            )  # Constrain the y value within the valid range
            _clip = _clip.with_position(("center", custom_y))
        else:  # center
            _clip = _clip.with_position(("center", "center"))
        return _clip

    # MoviePy's CompositeAudioClip.close() does not close its child AudioFileClips.
    # An ExitStack explicitly holds every original file reader here, so success,
    # subtitle errors, mixing failures and video write failures all release the
    # FFmpeg subprocesses, and in particular Windows files are not left locked.
    with ExitStack() as clip_stack:
        source_video_clip = clip_stack.enter_context(
            _open_video_clip_quietly(video_path)
        )
        voice_source_clip = clip_stack.enter_context(AudioFileClip(audio_path))
        video_clip = source_video_clip
        audio_clip = voice_source_clip.with_effects(
            [afx.MultiplyVolume(1.0 if params.voice_volume is None else params.voice_volume)]
        )

        def make_textclip(text):
            return subtitle_shaping.text_clip(
                TextClip,
                shaped_font=shaped_font,
                text=text,
                font=font_path,
                font_size=params.font_size,
            )

        if params.subtitle_enabled and subtitle_path and os.path.exists(subtitle_path):
            subtitles = moviepy_subtitles(subtitle_path)
            shaped_font = subtitle_shaping.video_font(
                font_path, (text for _, text in subtitles)
            )
            sub = clip_stack.enter_context(
                SubtitlesClip(
                    subtitles=subtitles,
                    encoding="utf-8",
                    make_textclip=make_textclip,
                )
            )
            text_clips = []
            for item in sub.subtitles:
                clip = create_text_clip(subtitle_item=item)
                text_clips.append(clip)
            # An opaque background keeps MoviePy from building a full-size mask
            # composite, which the writer pipes to FFmpeg as an alpha channel
            # that H.264 drops. The video covers the whole canvas, so the
            # rendered frames are the same. Each subtitle is blended only
            # inside its own box instead of over the whole frame.
            video_clip = video_effects.OpaqueCompositeVideoClip(
                [video_clip, *text_clips]
            )
            clip_stack.callback(video_clip.close)

        bgm_enabled = bgm_service.should_use_bgm(
            params.bgm_type, params.bgm_volume
        )
        if not bgm_enabled and params.bgm_type:
            # All BGM sources share this single short-circuit rule. When the volume
            # is not positive, random or custom files must not be resolved and
            # provider-returned files must not be loaded, avoiding pointless IO and
            # mixing.
            logger.info(
                f"skipping background music because volume is not positive: "
                f"type={params.bgm_type}, volume={params.bgm_volume}"
            )

        # Provider soundtracks can be passed in directly by the task orchestration
        # layer. None means falling back to random/custom BGM resolution, and an
        # empty string explicitly disables BGM for this video; but every source must
        # pass the shared volume rule first.
        bgm_file = ""
        if bgm_enabled:
            bgm_file = (
                bgm_file_override
                if bgm_file_override is not None
                else get_bgm_file(
                    bgm_type=params.bgm_type,
                    bgm_file=params.bgm_file,
                )
            )
        bgm_mix_succeeded = True
        if bgm_file:
            try:
                bgm_effects = [afx.MultiplyVolume(params.bgm_volume)]
                # Random/custom music resolved inside this service may be shorter
                # than the video and needs looping to fill it; a file passed in by
                # the task layer via override means the provider has already
                # matched the duration. Deciding whether to loop by file origin
                # avoids editing a name allowlist every time a provider is added.
                if bgm_file_override is None:
                    bgm_effects.append(afx.AudioLoop(duration=video_clip.duration))
                # Fade the complete playback timeline, not each source loop.
                bgm_effects.append(afx.AudioFadeOut(3))
                bgm_source_clip = clip_stack.enter_context(AudioFileClip(bgm_file))
                bgm_clip = bgm_source_clip.with_effects(bgm_effects)
                audio_clip = CompositeAudioClip([audio_clip, bgm_clip])
            except Exception:
                bgm_mix_succeeded = False
                # Log the full stack trace and stable context to tell file decoding,
                # MoviePy effect and CompositeAudioClip failures apart; file
                # contents and API keys never go into the log.
                logger.exception(
                    f"failed to mix background music: type={params.bgm_type}, "
                    f"file={bgm_file}"
                )

        final_video_clip = video_clip.with_audio(audio_clip)
        clip_stack.callback(final_video_clip.close)
        # Explicitly reuse the input audio's sample rate, falling back to MoviePy's
        # default 44100Hz only when it is unavailable. This reduces audio quality
        # fluctuations from resampling again in different environments, especially
        # Docker.
        output_audio_fps = int(getattr(audio_clip, "fps", 0) or 44100)
        with _stage_heartbeat("final video render"):
            _write_videofile_with_codec_fallback(
                final_video_clip,
                output_file=output_file,
                codec=_get_configured_video_codec(),
                atomic_output=True,
                audio_codec=audio_codec,
                audio_fps=output_audio_fps,
                audio_bitrate=audio_bitrate,
                temp_audiofile_path=_get_temp_audio_dir(output_dir),
                threads=params.n_threads or 2,
                logger=None,
                fps=fps,
            )
        return bgm_mix_succeeded


# Zoom mode now renders with sub-pixel interpolation, so its output pixels differ
# from older versions. Adding this tag to the file name avoids reusing jittery cache
# clips that older versions scaled to integer sizes.
_ZOOM_CACHE_TAG = "-smooth"
# Zoom frames rendered ahead of the writer. Pillow resizes without holding the
# GIL, so a few threads render frames while MoviePy encodes earlier ones.
_ZOOM_PREFETCH_WORKERS = max(1, min(4, os.cpu_count() or 1))


def _prefetch_frames(frame_function, executor: Executor, frame_rate: float, depth: int):
    """
    Wrap a frame function that depends only on t, so the frames after the one
    requested are rendered on the executor while the caller encodes it.

    MoviePy's writer asks for t = i / fps in order. Those frames come from the
    executor; any other time is rendered directly, so the result never changes.
    """
    pending = {}

    def prefetching_frame_function(t):
        index = round(t * frame_rate)
        if index < 0 or index / frame_rate != t:
            return frame_function(t)
        for stale_index in [key for key in pending if key < index]:
            pending.pop(stale_index).cancel()
        try:
            for next_index in range(index, index + depth):
                if next_index not in pending:
                    pending[next_index] = executor.submit(
                        frame_function, next_index / frame_rate
                    )
        except RuntimeError:
            # The executor has been shut down; render on the calling thread.
            pending.clear()
            return frame_function(t)
        return pending.pop(index).result()

    return prefetching_frame_function


def _smooth_zoom_clip(clip, zoom_amount: float, executor: Executor | None = None):
    """
    Generate a slow zoom-in clip with sub-pixel precision, keeping the canvas size
    unchanged.

    The old implementation `clip.resized(lambda t: ...)` scaled the image to an
    integer size every frame and then center-cropped at an integer offset. With a
    very slow zoom (about 3% per second), adjacent frames either kept the same size
    or jumped by 1px, and the center offset swung back and forth with rounding,
    which showed up as jitter/stutter in the video, more noticeably when upscaled
    to 1080x1920.

    Here the output size is fixed, and each frame resizes a centered crop box with
    float edges to the full canvas (BICUBIC interpolation), with the scale changing
    continuously over time. The composition matches the old implementation: start
    from the original image, zoom in around the center and crop whatever exceeds
    the canvas. Images with an alpha channel get the same treatment for the mask.

    With an executor, the frames a writer asks for next at the output frame rate
    are rendered on it in parallel.
    """
    base = Image.fromarray(np.asarray(clip.get_frame(0)).astype("uint8"))
    width, height = base.size
    center_x, center_y = width / 2.0, height / 2.0
    duration = clip.duration or 1.0
    mask_base = None
    if clip.mask is not None:
        mask_frame = np.asarray(clip.mask.get_frame(0)) * 255
        mask_base = Image.fromarray(mask_frame.clip(0, 255).astype("uint8"))

    def warp(image, t, resample):
        progress = min(max(t, 0.0), duration) / duration
        scale = 1.0 + zoom_amount * progress
        # Output pixel (x, y) comes from source (cx + (x - cx) / s, cy + (y - cy) / s):
        # the centered 1/s crop of the image, resized to the canvas. A box resize
        # samples the same points as the equivalent affine transform about five
        # times faster, because it filters rows and columns separately.
        half_width, half_height = center_x / scale, center_y / scale
        box = (
            center_x - half_width,
            center_y - half_height,
            center_x + half_width,
            center_y + half_height,
        )
        return image.resize((width, height), resample=resample, box=box)

    def frame_source(frame_function):
        if executor is None:
            return frame_function
        return _prefetch_frames(
            frame_function, executor, fps, depth=2 * _ZOOM_PREFETCH_WORKERS
        )

    zoomed = VideoClip(
        frame_source(lambda t: np.asarray(warp(base, t, Image.BICUBIC))),
        duration=clip.duration,
    )
    if mask_base is not None:
        mask = VideoClip(
            frame_source(
                lambda t: np.asarray(warp(mask_base, t, Image.BILINEAR)) / 255.0
            ),
            is_mask=True,
            duration=clip.duration,
        )
        zoomed = zoomed.with_mask(mask)
    return zoomed.with_position("center")


def render_image_zoom_video(
    image_path: str, clip_duration: int = 5, image_motion: ImageMotion = ImageMotion.zoom
) -> str:
    """
    Render a single image into a static or slow zoom-in mp4 clip and return the
    output file path.

    Local material preprocessing and OpenAI-compatible text-to-image materials share
    this "image -> clip" rendering logic: by default it keeps a dynamic zoom of about
    3% per second, and static mode only fixes the playback duration. This setting is
    independent of clip transitions. Render errors are handled by the caller
    according to each material source's failure convention.
    """
    motion = ImageMotion(image_motion)
    clip, _ = _open_image_clip_with_fallback(image_path)
    clip = clip.with_duration(clip_duration).with_position("center")
    temp_path = ""
    frame_pool = None
    try:
        # Zoom mode zooms frame by frame with sub-pixel precision; static mode keeps
        # the original composition and transparent-background handling.
        image_clip = clip
        if motion == ImageMotion.zoom:
            frame_pool = ThreadPoolExecutor(
                max_workers=_ZOOM_PREFETCH_WORKERS, thread_name_prefix="zoom-frame"
            )
            image_clip = _smooth_zoom_clip(clip, clip_duration * 0.03, frame_pool)

        # Composite over black, which also flattens a transparent image. The
        # opaque composite draws the same frames as CompositeVideoClip without
        # converting a full-size background array for every frame.
        final_clip = video_effects.OpaqueCompositeVideoClip([image_clip])
        try:
            # The duration changes the rendered content, so it must be part of
            # the output identity. Different tasks may render the same image
            # concurrently; only publish a complete MP4 after MoviePy closes it.
            source_digest = hashlib.sha256(os.fsencode(os.path.abspath(image_path)))
            source_frame = clip.get_frame(0)
            source_digest.update(str(source_frame.shape).encode())
            source_digest.update(source_frame.tobytes())
            if clip.mask is not None:
                source_digest.update(clip.mask.get_frame(0).tobytes())
            source_identity = source_digest.hexdigest()
            duration_identity = hashlib.sha256(str(clip_duration).encode()).hexdigest()[:16]
            motion_tag = _ZOOM_CACHE_TAG if motion == ImageMotion.zoom else ""
            video_file = os.path.join(
                os.path.dirname(image_path),
                f"{source_identity}.{motion.value}{motion_tag}-{duration_identity}.mp4",
            )
            descriptor, temp_path = tempfile.mkstemp(
                prefix=".image-zoom-",
                suffix=".mp4",
                dir=os.path.dirname(os.path.abspath(video_file)),
            )
            os.close(descriptor)
            final_clip.write_videofile(
                temp_path,
                fps=fps,
                logger=None,
                # The clip is footage for combine_videos, which re-encodes it.
                preset=_INTERMEDIATE_X264_PRESET,
                ffmpeg_params=[*_BT709_FFMPEG_PARAMS, "-crf", _INTERMEDIATE_X264_CRF],
            )
        finally:
            close_clip(final_clip)
        os.replace(temp_path, video_file)
        temp_path = ""
        return video_file
    finally:
        if frame_pool is not None:
            # Frames prefetched past the end of the clip are not needed.
            frame_pool.shutdown(cancel_futures=True)
        close_clip(clip)
        if temp_path:
            delete_files(temp_path)


def preprocess_video(
    materials: List[MaterialInfo], clip_duration=4, image_motion: ImageMotion = ImageMotion.zoom
):
    # In some regeneration scenarios the WebUI may pass an empty material list;
    # return an empty result right away to avoid a NoneType exception.
    if not materials:
        return []

    # Only return materials that pass preprocessing validation, so low-resolution
    # images do not continue into the later video composition flow.
    valid_materials = []
    local_videos_dir = utils.storage_dir("local_videos", create=True)

    for material in materials:
        if not material.url:
            continue

        try:
            material_source_path = file_security.resolve_path_within_directory(
                local_videos_dir, material.url
            )
        except ValueError as exc:
            # Material paths for the local video_source come from API parameters and
            # must stay inside the dedicated material directory. Users may pass a
            # file name, and absolute paths returned by older versions are still
            # accepted, but escaping to other system directories is not allowed, to
            # prevent arbitrary file reads or probing sensitive local files via
            # MoviePy.
            logger.warning(
                f"skip unsafe local material: {material.url}, "
                f"local_videos_dir: {local_videos_dir}, error: {str(exc)}"
            )
            continue

        ext = utils.parse_extension(material_source_path)
        is_image = ext in const.FILE_TYPE_IMAGES
        try:
            # Read image materials directly as images, so a VideoFileClip
            # misdetection does not trigger the unstable fallback branch first.
            if is_image:
                clip, material_source_path = _open_image_clip_with_fallback(
                    material_source_path
                )
            else:
                clip = _open_video_clip_quietly(material_source_path)
        except Exception:
            # Fall back to image mode for non-standard extensions or failed probes,
            # for compatibility with callers that historically passed local image
            # paths directly.
            try:
                clip, material_source_path = _open_image_clip_with_fallback(
                    material_source_path
                )
                # The successful decoder determines the material kind, even
                # when the uploaded filename has a video or unknown suffix.
                is_image = True
            except Exception as exc:
                logger.warning(
                    f"skip unreadable local material: {material.url}, error: {str(exc)}"
                )
                continue
        try:
            width = clip.size[0]
            height = clip.size[1]
            if not is_material_resolution_acceptable(width, height):
                logger.warning(
                    f"low resolution material: {width}x{height}, minimum "
                    f"{_MIN_MATERIAL_DIMENSION}x{_MIN_MATERIAL_DIMENSION} required "
                    f"(tolerance {_MIN_DIMENSION_TOLERANCE}px)"
                )
                # Close the resources as soon as a low-resolution material is
                # detected, and do not return it to the later flow.
                close_clip(clip)
                continue

            if is_image:
                logger.info(f"processing image: {material_source_path}")
                # The material was already opened once to probe its size; release
                # the probe handle first, then render the image clip for export.
                close_clip(clip)
                video_file = render_image_zoom_video(
                    material_source_path, clip_duration, image_motion=image_motion
                )
                material.url = video_file
                logger.success(f"image processed: {video_file}")
            else:
                # Regular video materials only need their size read for validation,
                # so release the handle right after validation.
                close_clip(clip)
                # Update url to the resolved absolute path so that downstream
                # stages (combine_videos) can open the file without re-resolving.
                material.url = material_source_path
        except Exception:
            close_clip(clip)
            raise

        valid_materials.append(material)

    return valid_materials
