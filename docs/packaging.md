# pip Package

The distribution package and its command are both named `reelforge`. The current
source version is `1.0.0`. ReelForge is not published on PyPI: install it from a
local clone or directly from GitHub with pip. Distributed wheels cannot be replaced
in place, so later code changes require a version bump followed by a fresh build
and verification.

## Build and Install

Python 3.11 or later is required. Dependencies are resolved and installed along with
the wheel. FFmpeg prefers the system version and can fall back to the binary provided
by imageio-ffmpeg.

Install from GitHub and start:

```sh
python -m pip install git+https://github.com/amithgopakumar/ReelForge
reelforge webui
reelforge cli --help
```

Or install from a local clone:

```sh
git clone https://github.com/amithgopakumar/ReelForge.git
cd ReelForge
python -m pip install .
reelforge webui
```

Build and verify locally:

```sh
uv build --out-dir storage/package/reelforge-dist
python -m pip install ./storage/package/reelforge-dist/reelforge-1.0.0-py3-none-any.whl
reelforge --help
reelforge webui
reelforge cli --help
```

ReelForge is not currently published to any package index. If you publish it later,
confirm the target account, version and package hashes first, and do not bulk-upload
from a directory that also contains old packages. Every release requires explicit
authorization from the user; nothing is published automatically when code is
committed or pushed.

## Pre-release Checks

```sh
uvx twine check --strict \
  storage/package/reelforge-dist/reelforge-1.0.0-py3-none-any.whl \
  storage/package/reelforge-dist/reelforge-1.0.0.tar.gz
```

Check the package metadata and dependency installability, and complete a video
generation in a fresh virtual environment. Account passwords, verification codes and
API tokens must never be written to the repository, command examples or logs. The
README provides the user installation entry point, while the package description is
maintained separately in `docs/pypi-description.md`.

`reelforge webui` listens only on `127.0.0.1` by default, picks a free port starting at
8501 and opens the browser automatically. Use `--host` and `--port` to set the
address, and `--headless` to keep the browser from opening:

```sh
reelforge webui --port 8503 --headless
```

The CLI reuses the arguments, task pipeline, exit codes and JSON output of
`python cli.py`. A complete offline example:

```sh
reelforge cli --video-script "A short video from local materials." \
  --video-source local --video-materials /absolute/path/clip.mp4 \
  --custom-audio-file /absolute/path/narration.wav \
  --no-subtitle-enabled --bgm-type none
```

Online script, material, TTS and similar features still need the configuration, keys
and network access of the corresponding services. Whisper models are loaded on demand
and are not included in the wheel. CLI logs go to stderr; on success, stdout prints
JSON that contains the video path.

## Configuration and Data

Running from source still uses the project root. The installed version does not
depend on the current working directory; its default runtime directory is:

| Platform | Runtime directory |
| --- | --- |
| macOS | `~/Library/Application Support/ReelForge` |
| Windows | `%LOCALAPPDATA%\ReelForge` |
| Linux | `$XDG_DATA_HOME/ReelForge`, default `~/.local/share/ReelForge` |

Set `REELFORGE_HOME` to choose the runtime directory explicitly (also supported when
running from source). It contains:

- `config.toml`: initialized on first run from a template without keys; later
  starts never overwrite an existing configuration.
- `storage/tasks`: tasks and generated videos; other caches and uploads live under
  `storage`.
- `resource/fonts`, `resource/songs`: built-in resources are copied on first use, and
  you can add your own files.
- `models`: place manually downloaded Whisper models here.

User resources are only filled in where files are missing; upgrades never overwrite
existing files. The package includes the Noto Sans fonts (Latin plus Devanagari,
Tamil, Telugu, Kannada and Malayalam, under the SIL Open Font License in
`Noto-OFL.txt`), the Vietnamese fonts and the built-in background music. The
resources and appearance of the source version are the same.

## Local Verification Requirements

Rebuild the wheel from the sdist, install it into a fresh virtual environment that
does not inherit system packages, leave the source directory and clear `PYTHONPATH`,
then verify `reelforge cli --help`, the actual WebUI pages and video generation. FFmpeg must
fully decode the output video, and configuration and artifacts must not be written
to site-packages. The distribution must not contain a local `config.toml`, keys,
caches, task artifacts or local collaboration instructions.
