import functools
import os
import re
import sys
import threading

from loguru import logger


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
)
_PROJECT_ROOT_IN_MESSAGE_RE = re.compile(re.escape(PROJECT_ROOT) + r"(?![\w.\-])")
LOG_RECORD_FORMAT = (
    "<green>{time:%Y-%m-%d %H:%M:%S}</> | "
    "<level>{level}</> | "
    '"{file.path}:{line}":<blue> {function}</> '
    "- <level>{message}</>\n"
)
# Loguru's default terminal handler has ID 0 at startup. A WebUI reload may only
# replace this base terminal output; it must not call logger.remove() to clear every
# handler, or the temporary sinks that running tasks use to collect WebUI logs would
# be removed too.
_terminal_handler_id: int | None = 0
_terminal_handler_lock = threading.RLock()
LOG_LEVELS = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")
# Only an immutable snapshot is swapped, so logging threads never take the config
# lock held by generation tasks.
_runtime_logging = ("DEBUG", False)


def get_logging_options() -> tuple[str, bool]:
    return _runtime_logging


def set_logging_options(level: str, log_requests: bool = False) -> None:
    """
    Adjust this process's logging immediately, without rebuilding handlers or
    interrupting running tasks.
    """
    global _runtime_logging
    level = str(level).strip().upper()
    if level not in LOG_LEVELS:
        raise ValueError(f"unsupported log level: {level}")
    if not isinstance(log_requests, bool):
        raise ValueError("log_requests must be a boolean")
    _runtime_logging = (level, log_requests)


def runtime_log_filter(record) -> bool:
    level, log_requests = _runtime_logging
    # Request tracing is a separate switch, so users can explicitly enable this
    # diagnostic output even at the ERROR level.
    if record["extra"].get("request_trace"):
        return log_requests
    return record["level"].no >= logger.level(level).no


# The WebUI filters logs by the ID of the task's worker thread. Helper threads that a
# task starts for parallel downloads, clip encoding and heartbeats have their own
# thread IDs, so every record they write would be dropped, leaving the slowest stages
# with no output at all in the WebUI. This records a "helper thread -> thread that
# started it" mapping so the log filter can attribute helper-thread records back to
# the owning task.
_log_scope_roots: dict[int, int] = {}
_log_scope_lock = threading.Lock()


def log_scope_thread_id(thread_id: int | None = None) -> int:
    """Return the log scope's root thread ID; an unbound thread is its own root."""
    if thread_id is None:
        thread_id = threading.get_ident()
    with _log_scope_lock:
        return _log_scope_roots.get(thread_id, thread_id)


def bind_log_scope(func):
    """
    Wrap a function that will run in another thread so its logs belong to the thread
    calling this function.

    Must be called in the thread that submits the work: the scope is fixed at wrap
    time, and threads started by helper threads are also attributed to the original
    task thread. The binding is removed once execution finishes, because the OS
    reuses thread IDs and a leftover mapping would count logs from later, unrelated
    threads toward a task that has already ended.
    """
    root_thread_id = log_scope_thread_id()

    @functools.wraps(func)
    def run_in_log_scope(*args, **kwargs):
        thread_id = threading.get_ident()
        if thread_id == root_thread_id:
            return func(*args, **kwargs)

        with _log_scope_lock:
            previous_root = _log_scope_roots.get(thread_id)
            _log_scope_roots[thread_id] = root_thread_id
        try:
            return func(*args, **kwargs)
        finally:
            with _log_scope_lock:
                # Thread pools reuse threads: restore the attribution from before
                # entry instead of always deleting it, so a nested wrapper doesn't
                # clear a binding the outer wrapper is still using.
                if previous_root is None:
                    _log_scope_roots.pop(thread_id, None)
                else:
                    _log_scope_roots[thread_id] = previous_root

    return run_in_log_scope


def _project_relative_path(file_path):
    """
    Shorten an absolute path to a project-relative path that starts with ``./`` and
    always uses forward slashes.

    On Windows the project may be started from a mapped network drive or a ``subst``
    drive. The paths in the call stack are then still ``X:\\ReelForge\\...``,
    while ``PROJECT_ROOT`` resolves through ``realpath`` to ``C:\\...``, and
    ``os.path.relpath`` raises ``ValueError``. An exception in the format function
    is caught by loguru, which drops the whole record, so the terminal and the WebUI
    log panel would both go blank; this must therefore fall back to the original
    path. The same applies to files outside the project directory: prefixing ``./``
    to a ``..`` path only makes it harder to read.
    """
    try:
        relative_path = os.path.relpath(file_path, PROJECT_ROOT)
    except ValueError:
        return file_path
    if relative_path == os.pardir or relative_path.startswith(os.pardir + os.sep):
        return file_path
    # On Windows relpath returns backslash-separated paths; joining them directly
    # would produce mixed separators like ``./app\\utils``, inconsistent with logs
    # on other platforms.
    return f"./{relative_path.replace(os.sep, '/')}"


def format_log_record(record):
    """
    Format terminal and WebUI logs the same way.

    Loguru passes the same record to several sinks. The first sink may already have
    converted the absolute path to a project-relative one, so this accepts both
    absolute paths and already formatted paths starting with ``./``. The WebUI sink
    disables colors, but the time, level, call site and message match the terminal.
    """
    file_path = record["file"].path
    if os.path.isabs(file_path):
        record["file"].path = _project_relative_path(file_path)

    # Log messages sometimes contain absolute paths of task files. Shortening them
    # to project-relative paths keeps the WebUI and the terminal from showing two
    # different versions depending on which entry point initialized logging.
    # Only the full project root path is replaced; sibling directories such as
    # `<root>-backup` or `<root>2` merely share the prefix, and substring
    # replacement would turn them into broken paths like `.-backup` or `.2`.
    record["message"] = _PROJECT_ROOT_IN_MESSAGE_RE.sub(".", record["message"])
    return LOG_RECORD_FORMAT


def force_utf8_console() -> None:
    """
    Switch stdout and stderr to UTF-8 before anything is logged or printed.

    When they go to a file or a pipe on Windows, as with
    ``webui.bat > webui.log 2>&1``, Python encodes them in the ANSI code page,
    such as cp1252 on English Windows. A log record with a character outside it
    (the circled digits of generate_video(), Devanagari or Tamil script, emoji)
    raises UnicodeEncodeError in the terminal sink, and Loguru drops the record
    and prints "Logging error in Loguru Handler" in its place. The CLI's final print() failed the same way after the video
    was written. Streams that cannot be switched, such as None under pythonw,
    are left as they are.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            continue


def configure_terminal_logger(sink, level: str, colorize: bool = True) -> int:
    """
    Safely replace the process-wide terminal log handler while keeping task-specific
    handlers.

    Streamlit may re-run logging initialization on hot reload or cache invalidation.
    Only the old terminal output is removed, by its recorded handler ID, so WebUI
    logs that background tasks are writing are not interrupted. The lock protects
    the ID update when several browser sessions initialize at the same time.
    """
    global _terminal_handler_id

    set_logging_options(level, get_logging_options()[1])

    with _terminal_handler_lock:
        if _terminal_handler_id is not None:
            try:
                logger.remove(_terminal_handler_id)
            except ValueError:
                # Tests or another entry point may have removed this handler
                # already. Keep creating the new terminal output; other log sinks
                # that are still valid are unaffected.
                pass

        _terminal_handler_id = logger.add(
            sink,
            level=0,
            filter=runtime_log_filter,
            format=format_log_record,
            colorize=colorize,
        )
        return _terminal_handler_id
