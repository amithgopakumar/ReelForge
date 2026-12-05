import sys

from app.utils.logging_utils import (
    LOG_LEVELS,
    configure_terminal_logger,
    force_utf8_console,
    set_logging_options,
)

# The API, the WebUI and the CLI all import this package first. Switch the
# console streams before config.py logs anything while it loads.
force_utf8_console()

from app.config import config  # noqa: E402


def __init_logger():
    _lvl = str(config.diagnostics.get("log_level", config.log_level)).strip().upper()
    if _lvl not in LOG_LEVELS:
        _lvl = str(config.log_level).strip().upper()
        if _lvl not in LOG_LEVELS:
            _lvl = "DEBUG"
    # Validate the two options separately: an invalid tracing value must not lower the
    # user's existing log level.
    _trace = config.diagnostics.get("log_requests", False)
    set_logging_options(_lvl, _trace if isinstance(_trace, bool) else False)

    configure_terminal_logger(
        sys.stdout,
        level=_lvl,
        colorize=True,
    )


__init_logger()
