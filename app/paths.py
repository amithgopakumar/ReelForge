"""Shared resource, config and runtime data dirs for source and installed builds."""

import os
import shutil
import sys
import tempfile
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_ROOT = Path(__file__).resolve().parent / "_assets"


def is_source_checkout() -> bool:
    return (SOURCE_ROOT / "pyproject.toml").is_file() and (
        SOURCE_ROOT / "cli.py"
    ).is_file()


def runtime_root() -> Path:
    """
    Source checkouts keep using the project directory; installed builds use the user
    directory, and REELFORGE_HOME may also be set explicitly.
    """
    override = os.environ.get("REELFORGE_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_source_checkout():
        return SOURCE_ROOT
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ReelForge"
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
        if not base.is_absolute():
            base = Path.home() / ".local" / "share"
    return base / "ReelForge"


def config_template() -> Path:
    base = SOURCE_ROOT if is_source_checkout() else BUNDLED_ROOT
    return base / "config.example.toml"


def storage_root() -> Path:
    if os.environ.get("REELFORGE_DESKTOP") == "1":
        override = os.environ.get("REELFORGE_DESKTOP_STORAGE_DIR")
        if override:
            return Path(override)
    return runtime_root() / "storage"


def _copy_missing_resource(source: Path, target: Path) -> None:
    """
    Atomically add missing bundled resources; neither concurrent startups nor upgrades
    overwrite the user's existing files.
    """
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".resource-", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as destination, source.open("rb") as origin:
            shutil.copyfileobj(origin, destination)
        try:
            # On Windows, rename refuses to overwrite; on POSIX, a hard link gives the
            # same exclusive publish.
            if os.name == "nt":
                os.rename(temporary, target)
            else:
                os.link(temporary, target)
        except FileExistsError:
            pass
    finally:
        Path(temporary).unlink(missing_ok=True)


def resource_directory(sub_dir: str = "") -> Path:
    root = runtime_root()
    target = root / "resource" / sub_dir
    if is_source_checkout() and root == SOURCE_ROOT:
        return target

    # Users can still add fonts and music. Keep them in the runtime directory so WebUI
    # uploads or later upgrades never write into site-packages; only missing files are
    # added, and resources the user has edited are kept.
    origin = (SOURCE_ROOT if is_source_checkout() else BUNDLED_ROOT) / "resource" / sub_dir
    if origin.is_dir():
        for source in origin.rglob("*"):
            if source.is_file() and not source.name.startswith("."):
                _copy_missing_resource(source, target / source.relative_to(origin))
    return target
