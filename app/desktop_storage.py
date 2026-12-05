"""Desktop storage directory selection and startup configuration."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from loguru import logger

from app import paths


def preference_file() -> Path:
    return paths.runtime_root() / "desktop-storage.txt"


def configured_directory() -> Path | None:
    try:
        value = preference_file().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    path = Path(value)
    return path if path.is_absolute() else None


def writable_directory(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("storage directory must be absolute")
    try:
        path = path.resolve()
    except RuntimeError as error:
        # Python 3.11 reports a symlink loop as RuntimeError.
        raise ValueError("storage directory cannot be resolved") from error
    path.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path, prefix=".reelforge-write-"):
        pass
    return path


def configure_at_startup(default: str) -> None:
    configured = configured_directory()
    # If an external drive is disconnected or the directory is invalid, starting the
    # app comes first; the user can still fix the path in the settings.
    for candidate in (configured, default, paths.runtime_root() / "storage"):
        if not candidate:
            continue
        try:
            storage = writable_directory(candidate)
            temporary = writable_directory(storage / "temp")
        except (OSError, ValueError):
            logger.warning(
                "Desktop storage directory is not writable, trying the next location."
            )
            continue
        os.environ["REELFORGE_DESKTOP_STORAGE_DIR"] = str(storage)
        tempfile.tempdir = str(temporary)
        return
    raise OSError("No writable desktop storage directory")


def save_directory(value: str) -> Path:
    path = writable_directory(value.strip())
    writable_directory(path / "temp")
    destination = preference_file()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".storage-", delete=False, mode="w", encoding="utf-8"
    ) as file:
        pending = Path(file.name)
        file.write(str(path))
    try:
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    return path


def open_directory(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    else:
        command = "/usr/bin/open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([command, str(path)])


def can_pick_directory() -> bool:
    return sys.platform in {"darwin", "win32"} or shutil.which("zenity") is not None


def pick_directory(current: Path) -> str:
    if sys.platform == "darwin":
        command = [
            "/usr/bin/osascript", "-e", "on run argv",
            "-e", 'return POSIX path of (choose folder with prompt "ReelForge Storage" default location (POSIX file (item 1 of argv)))',
            "-e", "end run", str(current),
        ]
    elif sys.platform == "win32":
        script = """
        Add-Type -AssemblyName System.Windows.Forms
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new()
        $dialog = New-Object Windows.Forms.FolderBrowserDialog
        try {
            $dialog.Description = 'ReelForge Storage'
            $dialog.SelectedPath = $env:REELFORGE_FOLDER_PICKER_START
            if ($dialog.ShowDialog() -eq 'OK') { [Console]::WriteLine($dialog.SelectedPath) }
        } finally { $dialog.Dispose() }
        """
        command = ["powershell.exe", "-NoProfile", "-STA", "-Command", script]
    else:
        command = ["zenity", "--file-selection", "--directory", "--filename", str(current) + "/"]
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    result = subprocess.run(
        command, env={**os.environ, "REELFORGE_FOLDER_PICKER_START": str(current)},
        capture_output=True, encoding="utf-8", **options,
    )
    return result.stdout.rstrip("\r\n") if result.returncode == 0 else ""
