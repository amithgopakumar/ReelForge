"""Local Streamlit entry point used only by the desktop window."""

import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import uvicorn
from imageio_ffmpeg import get_ffmpeg_exe
from streamlit import App, config

from app import desktop_storage, paths


def _watch_desktop(server: uvicorn.Server, ready_file: Path) -> None:
    if sys.platform == "win32":
        # A blocking read of Windows stdin stalls NumPy's DLL loading
        # (numpy/numpy#24290).
        shutdown_file = ready_file.with_name("shutdown")
        while not shutdown_file.exists():
            time.sleep(0.1)
        server.should_exit = True
        return
    sys.stdin.buffer.read(1)
    # Shut down the Python and FFmpeg processes in the same process group.
    pid = os.getpid()
    if os.getpgrp() == pid:
        os.killpg(pid, signal.SIGTERM)
    else:
        os.kill(pid, signal.SIGTERM)


def run(ready_file: Path) -> None:
    os.environ["REELFORGE_DESKTOP"] = "1"
    desktop_storage.configure_at_startup(os.environ.get("REELFORGE_DESKTOP_STORAGE_DEFAULT", ""))
    media_tools = Path(__file__).resolve().with_name("tools")
    ffmpeg = media_tools / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if ffmpeg.is_file():
        # MoviePy uses the absolute path, while callers such as pydub look up ffprobe
        # through PATH.
        os.environ["PATH"] = str(media_tools) + os.pathsep + os.environ.get("PATH", "")
        os.environ.setdefault("IMAGEIO_FFMPEG_EXE", str(ffmpeg))
    else:
        os.environ.setdefault("IMAGEIO_FFMPEG_EXE", get_ffmpeg_exe())
    for key, value in {
        "server.address": "127.0.0.1",
        "server.allowedHosts": ["127.0.0.1"],
        "server.enableCORS": True,
        "server.enableXsrfProtection": True,
        "server.fileWatcherType": "none",
        "server.headless": True,
        "browser.gatherUsageStats": False,
        "client.toolbarMode": "minimal",
    }.items():
        config.set_option(key, value)

    # Reserve the port the OS assigns first, then hand the same socket to Uvicorn, so
    # there is no race while picking a port.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        config.set_option("server.port", port)
        app = App(paths.SOURCE_ROOT / "webui" / "Main.py")
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False)
        )
        temporary = ready_file.with_suffix(".tmp")
        temporary.write_text(str(port), encoding="ascii")
        temporary.replace(ready_file)
        threading.Thread(
            target=_watch_desktop, args=(server, ready_file), daemon=True
        ).start()
        server.run(sockets=[listener])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
