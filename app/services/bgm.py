import math
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from loguru import logger

from app.utils import file_security, utils


# Streamlit allows fairly large uploads by default, but background music is usually
# only a few MB. Set an explicit server-side limit here so the API or WebUI does not
# write an oversized file to disk in full and disrupt video tasks in the same process.
MAX_BGM_UPLOAD_BYTES = 30 * 1024 * 1024
_COPY_CHUNK_BYTES = 1024 * 1024
_INTERNAL_UPLOAD_PREFIX = ".bgm-upload-"
_WINDOWS_INVALID_FILENAME_CHARS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_FILENAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)}
    # Win32 also treats the Latin-1 superscript digits ¹, ² and ³ as device numbers,
    # so they are handled like the reserved names with regular digits, preventing
    # COM¹.mp3 from bypassing the check. The list matches the download filename
    # rules in webui/Main.py.
    | {f"{prefix}{number}" for prefix in ("COM", "LPT") for number in ("¹", "²", "³")}
)
# Filenames go verbatim into logs, API responses and the WebUI, so besides path
# separators and Win32 reserved names, every control character and every character
# that changes how text is displayed must be rejected. Previously only ord < 32 (C0
# control characters) was blocked, missing the other half of the same problem:
# * C1 control characters U+007F-U+009F: some log viewers render U+0085 as a line
#   break, so a single filename can forge extra log lines that look independent.
# * Bidirectional text controls U+200E/U+200F/U+202A-U+202E/U+2066-U+2069: text
#   after U+202E is rendered reversed, so "photo\u202egnp.mp3" looks like a
#   different extension in file explorers and logs.
# * U+2028/U+2029 (Unicode line/paragraph separators) can likewise create a visual
#   line break inside a single log line.
# None of these characters can be typed into a filename input box, so normal uploads
# are unaffected; the check matches normalize_task_id in app/controllers/base.py
# (which uses isprintable directly).
_UNSAFE_FILENAME_CHARACTERS = frozenset(
    chr(code)
    for code in (
        *range(0x00, 0x20),
        *range(0x7F, 0xA0),
        0x200E,
        0x200F,
        0x2028,
        0x2029,
        *range(0x202A, 0x202F),
        *range(0x2066, 0x206A),
    )
)
# MoviePy ultimately decodes background music through FFmpeg, so there is no need to
# restrict it to MP3. Only mainstream audio extensions with unambiguous meaning are
# allowed, so containers that carry video, such as MP4, are not mistakenly uploaded
# as background music. The tuple is also the single source of truth for the WebUI
# upload widget, so adding or removing formats later cannot make the frontend and
# backend disagree.
SUPPORTED_BGM_EXTENSIONS = (
    ".mp3",
    ".m4a",
    ".aac",
    ".wav",
    ".flac",
    ".ogg",
    ".opus",
    ".wma",
)


class BgmUploadError(ValueError):
    """The uploaded file does not meet the safety or format requirements for
    background music."""


class BgmServiceError(RuntimeError):
    """A server-side execution failure, such as FFmpeg or the file system being
    unavailable."""


def should_use_bgm(bgm_type: str | None, bgm_volume: float | None) -> bool:
    """
    Decide in one place whether the current task needs to handle any background music.

    The rule does not depend on the source: when no source is selected, the volume is
    invalid or the volume is not greater than 0, random, custom, Sonilo and any future
    provider must all skip file resolution, external generation and the final mix.
    Keeping it in the generic BGM service avoids copying the zero-volume check every
    time a provider is added.
    """
    if not str(bgm_type or "").strip():
        return False
    try:
        normalized_volume = float(bgm_volume or 0)
    except (TypeError, ValueError):
        return False
    return math.isfinite(normalized_volume) and normalized_volume > 0


def uploaded_bgm_dir(create: bool = True) -> str:
    """
    Return the persistent directory for user background music.

    Built-in songs are code resources and stay in resource/songs. User uploads are
    runtime data and must live under the storage directory that Docker mounts, so they
    survive container rebuilds and do not pollute the Git working tree.
    """
    return utils.storage_dir("bgm", create=create)


def _remove_staged_file(file_path: str) -> None:
    utils.remove_file_quietly(file_path, "staged background music")


def sanitize_upload_filename(filename: str) -> str:
    """Extract an audio filename that displays safely on every platform, rejecting
    invalid names and unsupported extensions."""
    safe_name = (filename or "").replace("\\", "/").split("/")[-1].strip()
    if (
        not safe_name
        or safe_name in {".", ".."}
        or len(safe_name) > 255
        or any(character in _UNSAFE_FILENAME_CHARACTERS for character in safe_name)
        or any(character in _WINDOWS_INVALID_FILENAME_CHARS for character in safe_name)
        or safe_name.lower().startswith(_INTERNAL_UPLOAD_PREFIX)
    ):
        raise BgmUploadError("invalid background music filename")

    # Windows treats the first segment before the extension as a device name, so
    # CON.mp3 or LPT1.wav cannot be created as regular files. Even though the server
    # ultimately stores a UUID, rejecting these names early keeps the API's input
    # behavior consistent across platforms.
    windows_basename = safe_name.split(".", 1)[0].rstrip(" .").upper()
    if windows_basename in _WINDOWS_RESERVED_FILENAMES:
        raise BgmUploadError("invalid background music filename")
    if Path(safe_name).suffix.lower() not in SUPPORTED_BGM_EXTENSIONS:
        supported_formats = ", ".join(
            extension.removeprefix(".").upper()
            for extension in SUPPORTED_BGM_EXTENSIONS
        )
        raise BgmUploadError(
            f"unsupported background music format; supported formats: {supported_formats}"
        )
    return safe_name


# Decode errors are a few short lines, so the head of stderr is enough to tell
# that FFmpeg complained; the rest is read and dropped to keep the pipe moving.
_FFMPEG_STDERR_KEEP_BYTES = 4096
_FFMPEG_PIPE_CHUNK_BYTES = 4096


def _drain_stderr_head(stream: BinaryIO, head: bytearray) -> None:
    for chunk in iter(lambda: stream.read(_FFMPEG_PIPE_CHUNK_BYTES), b""):
        room = _FFMPEG_STDERR_KEEP_BYTES - len(head)
        if room > 0:
            head.extend(chunk[:room])


def _decode_first_audio_stream(
    command: list[str], timeout_seconds: int
) -> tuple[int, bool, bytes]:
    """
    Run the decode command and return the exit code, whether at least one packet was
    decoded, and the head of stderr.

    framecrc prints one line per packet, so long audio produces very long output. The
    output is read line by line, remembering only whether a packet was seen, while
    FFmpeg runs to the end so decode errors later in the file are still caught.
    """
    timed_out = threading.Event()
    stderr_head = bytearray()
    saw_packet = False
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:

        def expire() -> None:
            # A timer that fires just after FFmpeg exits must not turn a
            # finished validation into a timeout.
            if process.poll() is None:
                timed_out.set()
                process.kill()

        drain = threading.Thread(
            target=_drain_stderr_head, args=(process.stderr, stderr_head), daemon=True
        )
        drain.start()
        timer = threading.Timer(timeout_seconds, expire)
        timer.start()
        try:
            for line in process.stdout:
                if not saw_packet and line.strip() and not line.startswith(b"#"):
                    saw_packet = True
            returncode = process.wait()
        except BaseException:
            process.kill()
            raise
        finally:
            timer.cancel()
            drain.join()
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(command, timeout_seconds)
    return returncode, saw_packet, bytes(stderr_head)


def _validate_audio(file_path: str, timeout_seconds: int = 30) -> None:
    """
    Verify, using only the project's configured FFmpeg, that the file contains an audio
    stream that decodes completely.

    The project allows imageio-ffmpeg to provide a portable FFmpeg, and that install
    does not guarantee FFprobe is present, so no separate binary dependency can be
    added. `-map 0:a:0` fails when there is no audio stream, and `-xerror` turns decode
    errors into failures; a full decode also catches encrypted files and random data
    that happens to match an audio frame header. The file may contain extra streams
    such as album art, but only the first audio stream is checked.
    """
    try:
        returncode, saw_packet, stderr_head = _decode_first_audio_stream(
            [
                utils.get_ffmpeg_binary(),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                # Uploaded files must be self-contained media, not playlists
                # that cause validation/rendering to read adjacent files or URLs.
                "-protocol_whitelist",
                "file,pipe",
                "-format_whitelist",
                "mp3,mov,aac,wav,flac,ogg,asf",
                "-i",
                file_path,
                "-map",
                "0:a:0",
                # framecrc writes one stdout line per decoded packet, so a
                # header-only WAV produces none. -progress out_time_us is not
                # usable here: FFmpeg 6.1 reports 0 for clips under ~0.13 s.
                "-f",
                "framecrc",
                "-",
            ],
            timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise BgmServiceError("FFmpeg background music validation timed out") from exc
    except OSError as exc:
        raise BgmServiceError("failed to run FFmpeg for background music validation") from exc
    # FFmpeg 6.1 prints "Header missing" for a damaged MP3 yet exits 0 under
    # -xerror, and -v error leaves only decode errors on stderr, so any
    # stderr output fails validation as well.
    if returncode != 0 or stderr_head.strip():
        raise BgmUploadError("uploaded file must contain a decodable audio stream")
    if not saw_packet:
        raise BgmUploadError("uploaded file must contain nonempty decodable audio")


def validate_audio_file(file_path: str, timeout_seconds: int = 120) -> None:
    """
    Verify that an audio file on disk can be fully decoded by the project's FFmpeg.

    An upload pre-check usually needs only 30 seconds, but Sonilo-generated music can
    run up to 6 minutes, so this reusable entry point accepts an adjustable timeout.
    The service depends only on FFmpeg and does not require FFprobe to be installed.
    """
    if not os.path.isfile(file_path) or os.path.getsize(file_path) <= 0:
        raise BgmUploadError("background music file is empty or missing")
    _validate_audio(file_path, timeout_seconds=timeout_seconds)


def _stage_bgm_upload(filename: str, source: BinaryIO) -> tuple[str, str, int]:
    """
    Write the upload stream to a temp file in the target directory and return the safe
    filename, temp path and byte count.

    The WebUI upload pre-check and the final save must use exactly the same chunked
    reads, size limit and filename rules; otherwise the UI could show a file as usable
    and then the server rejects it once Generate is clicked. The caller deletes or
    atomically replaces the temp file after probing the audio.
    """
    safe_name = sanitize_upload_filename(filename)
    try:
        target_dir = uploaded_bgm_dir(create=True)
    except OSError as exc:
        raise BgmServiceError("failed to prepare background music storage") from exc
    temp_path = ""
    total_bytes = 0

    try:
        try:
            source.seek(0)
        except (AttributeError, OSError) as exc:
            raise BgmUploadError("background music upload is not seekable") from exc

        # Keep the original extension so FFmpeg picks the right demuxer for formats
        # without a container header, such as raw AAC. The temp file still lives in
        # the target directory so the final os.replace is atomic.
        descriptor, temp_path = tempfile.mkstemp(
            prefix=_INTERNAL_UPLOAD_PREFIX,
            suffix=Path(safe_name).suffix.lower(),
            dir=target_dir,
        )
        with os.fdopen(descriptor, "wb") as output:
            while True:
                chunk = source.read(_COPY_CHUNK_BYTES)
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise BgmUploadError("background music upload must be binary")
                total_bytes += len(chunk)
                if total_bytes > MAX_BGM_UPLOAD_BYTES:
                    raise BgmUploadError("background music file exceeds the 30 MB limit")
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())

        if total_bytes == 0:
            raise BgmUploadError("background music file is empty")
        return safe_name, temp_path, total_bytes
    except Exception as exc:
        _remove_staged_file(temp_path)
        if isinstance(exc, BgmUploadError):
            raise
        if isinstance(exc, OSError):
            raise BgmServiceError("failed to stage background music upload") from exc
        raise
    finally:
        # Streamlit also uses the same UploadedFile for in-browser preview. Restoring
        # the file pointer keeps the player or the final save from reading empty
        # content after validation.
        try:
            source.seek(0)
        except (AttributeError, OSError):
            pass


def validate_bgm_upload(filename: str, source: BinaryIO) -> str:
    """Fully validate uploaded audio without saving it, so the WebUI can pre-check
    before showing "ready"."""
    safe_name, temp_path, total_bytes = _stage_bgm_upload(filename, source)
    try:
        _validate_audio(temp_path)
        logger.debug(
            f"background music upload validated: name={safe_name}, "
            f"size={total_bytes} bytes"
        )
        return safe_name
    finally:
        _remove_staged_file(temp_path)


def save_bgm_upload(filename: str, source: BinaryIO) -> str:
    """
    Save user background music with chunked reads, a size limit and an atomic replace.

    Callers include FastAPI UploadFile and Streamlit UploadedFile, both of which offer
    a binary file interface. The data is first written to a temp file in the same
    directory and validated, then atomically committed with os.replace. This keeps
    concurrent uploads or an interrupted process from leaving half an audio file, and
    gives uploads with the same name different UUID storage keys, so queued or running
    tasks always reference the original immutable file.
    """
    safe_name, temp_path, total_bytes = _stage_bgm_upload(filename, source)
    stored_name = f"{uuid4().hex}{Path(safe_name).suffix.lower()}"
    target_path = os.path.join(os.path.dirname(temp_path), stored_name)

    try:
        _validate_audio(temp_path)
        try:
            os.replace(temp_path, target_path)
        except OSError as exc:
            raise BgmServiceError("failed to persist background music upload") from exc
        temp_path = ""
        logger.info(
            f"background music uploaded: original_name={safe_name}, "
            f"stored_name={stored_name}, size={total_bytes} bytes"
        )
        return stored_name
    finally:
        _remove_staged_file(temp_path)


def _list_bgm_files(directories: tuple[str, ...]) -> list[str]:
    """List safe, supported background music files in directory priority order."""
    files_by_name: dict[str, str] = {}
    for directory in directories:
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory), key=str.lower):
            # Both the upload pre-check and the final save briefly create files in the
            # same directory. Those temp files have valid audio extensions but are not
            # validated yet, so the random BGM list must not pick them early.
            if name.startswith(_INTERNAL_UPLOAD_PREFIX):
                continue
            if Path(name).suffix.lower() not in SUPPORTED_BGM_EXTENSIONS:
                continue
            file_path = os.path.join(directory, name)
            try:
                # Listed entries also need real-path validation. Otherwise an attacker
                # could place an audio symlink pointing to an outside file in an allowed
                # directory and get it passed to MoviePy through the random BGM path.
                resolved_path = file_security.resolve_path_within_directory(
                    directory, file_path
                )
            except ValueError as exc:
                logger.warning(
                    f"skip unsafe background music file: name={name}, error={str(exc)}"
                )
                continue
            files_by_name[name] = resolved_path
    return [files_by_name[name] for name in sorted(files_by_name, key=str.lower)]


def list_builtin_bgm_files() -> list[str]:
    """
    List the built-in background music shipped with the project.

    The WebUI "Preset Song" option and settings preset import/export use only this
    list, so a saved filename can be restored on another device running the same
    version; user uploads are still managed as custom music.
    """
    return _list_bgm_files((utils.song_dir(),))


def list_bgm_files() -> list[str]:
    """List available uploaded and built-in background music; on a name clash the
    upload wins."""
    return _list_bgm_files((utils.song_dir(), uploaded_bgm_dir(create=True)))


def resolve_builtin_bgm_file(unsafe_path: str) -> str:
    """Resolve built-in background music by filename, rejecting paths, unknown files
    and user uploads."""
    if not unsafe_path:
        raise ValueError("background music filename is required")

    filename = str(unsafe_path)
    if filename != os.path.basename(filename):
        raise ValueError("preset background music must use a filename")

    files_by_name = {
        os.path.basename(file_path): file_path for file_path in list_builtin_bgm_files()
    }
    if filename not in files_by_name:
        raise ValueError("preset background music is not available")
    return files_by_name[filename]


def resolve_bgm_file(unsafe_path: str) -> str:
    """
    Resolve BGM in the user upload directory and the built-in song directory, rejecting
    paths outside those two allowlisted directories and staging files left behind by
    interrupted uploads.

    A filename matches the user directory first, while legacy forms such as
    `output000.mp3`, absolute allowlisted paths and `./resource/songs/output000.mp3`
    keep working. New uploads use UUIDs, so they normally never clash with built-in
    songs or earlier uploads.
    """
    if (
        not unsafe_path
        or Path(unsafe_path).suffix.lower() not in SUPPORTED_BGM_EXTENSIONS
    ):
        raise ValueError("unsupported background music path")
    if os.path.basename(str(unsafe_path)).lower().startswith(_INTERNAL_UPLOAD_PREFIX):
        # Both the upload pre-check and the final save briefly create intermediate
        # files with the ``.bgm-upload-`` prefix in the same directory. They have valid
        # audio extensions but are not validated yet, and ``_list_bgm_files`` already
        # excludes them from random BGM. The resolver must reach the same conclusion;
        # otherwise a name passed through the API/CLI could hit an intermediate file
        # whose write was interrupted and whose content is incomplete. User-supplied
        # names are compared case-insensitively, matching Windows/macOS file systems.
        raise ValueError("background music upload staging files are not selectable")

    candidates = [unsafe_path]
    if not os.path.isabs(unsafe_path):
        candidates.append(os.path.join(utils.root_dir(), unsafe_path))

    last_error = ValueError("background music file does not exist")
    for directory in (uploaded_bgm_dir(create=True), utils.song_dir()):
        for candidate in candidates:
            try:
                return file_security.resolve_path_within_directory(directory, candidate)
            except ValueError as exc:
                last_error = exc
    raise ValueError(str(last_error)) from last_error
