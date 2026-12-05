"""Small silent proxy videos for services that only analyze the picture.

ElevenLabs Video-to-Music and Sonilo compose music from the visual pacing and
content; uploading the original high-resolution video would not improve the music
but would add traffic and waiting time.
"""

import os
import subprocess
import tempfile

from loguru import logger

from app.utils import utils


def create_silent_proxy(
    video_path: str,
    *,
    label: str,
    prefix: str,
    max_bytes: int,
    error_cls: type[Exception],
) -> str:
    """
    Create a silent H.264 proxy of ``video_path`` with its longest side at 1280
    pixels, next to the input file, and return its path.

    The proxy must not exceed ``max_bytes``. On any failure the partial file is
    removed and ``error_cls`` is raised with a message naming ``label``.
    """
    descriptor, proxy_path = tempfile.mkstemp(
        prefix=prefix,
        suffix=".mp4",
        dir=os.path.dirname(os.path.abspath(video_path)),
    )
    os.close(descriptor)
    command = [
        utils.get_ffmpeg_binary(),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        video_path,
        "-vf",
        (
            "scale=w=1280:h=1280:force_original_aspect_ratio=decrease:"
            "force_divisible_by=2"
        ),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "30",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-fs",
        str(max_bytes),
        proxy_path,
    ]
    temporary_file = f"{label} temporary file"
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        utils.remove_file_quietly(proxy_path, temporary_file)
        raise error_cls(f"{label} video proxy generation timed out") from exc
    except OSError as exc:
        utils.remove_file_quietly(proxy_path, temporary_file)
        raise error_cls(f"failed to run FFmpeg for {label} video proxy") from exc
    if result.returncode != 0:
        utils.remove_file_quietly(proxy_path, temporary_file)
        detail = (result.stderr or "").strip().replace("\n", " ")[-500:]
        raise error_cls(f"failed to generate {label} video proxy: {detail}")
    proxy_size = os.path.getsize(proxy_path) if os.path.isfile(proxy_path) else 0
    if proxy_size <= 0 or proxy_size > max_bytes:
        utils.remove_file_quietly(proxy_path, temporary_file)
        raise error_cls(
            f"{label} video proxy is empty or exceeds the "
            f"{max_bytes // (1024 * 1024)} MB limit"
        )
    logger.info(
        f"{label} video proxy prepared: source={video_path}, size={proxy_size} bytes"
    )
    return proxy_path
