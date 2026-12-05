#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    echo "Please build on x86_64 Ubuntu." >&2
    exit 1
fi

media_dir="${REELFORGE_MEDIA_TOOLS_DIRECTORY:-}"
if [ -z "$media_dir" ] || [ ! -x "$media_dir/ffprobe" ]; then
    echo "Provide a Linux x86_64 ffprobe through REELFORGE_MEDIA_TOOLS_DIRECTORY." >&2
    exit 2
fi
"$media_dir/ffprobe" -version >/dev/null

build_dir="$PWD/storage/desktop/ubuntu"
export UV_NO_REGISTRY=1
export UV_PROJECT_ENVIRONMENT="$build_dir/venv"
export CARGO_TARGET_DIR="$build_dir/target"
mkdir -p "$build_dir"

uv sync --frozen --no-dev --no-editable --reinstall-package reelforge --managed-python --python 3.11
venv_python="$UV_PROJECT_ENVIRONMENT/bin/python"
runtime="$("$venv_python" -c 'import sys; print(sys.base_prefix)')"
packages="$("$venv_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
version="$("$venv_python" -c 'from importlib.metadata import version; print(version("reelforge"))')"
ffmpeg="$(env -u IMAGEIO_FFMPEG_EXE "$venv_python" -c 'from imageio_ffmpeg import get_ffmpeg_exe; print(get_ffmpeg_exe())')"
cargo build --locked --release --manifest-path desktop/src-tauri/Cargo.toml

staging="$(mktemp -d "$build_dir/package.XXXXXX")"
trap 'rm -rf "$staging"' EXIT
name="ReelForge"
bundle="$staging/$name"
# On Linux, Tauri resolves the resource directory from ../lib/<product name> next to
# the executable.
resources="$bundle/lib/$name"
site="$resources/python/lib/python3.11/site-packages"
mkdir -p "$bundle/bin" "$site" "$resources/tools"
cp -a "$runtime/." "$resources/python/"
cp -a "$packages/." "$site/"
install -m 755 "$CARGO_TARGET_DIR/release/reelforge-desktop" "$bundle/bin/reelforge-desktop"
install -m 644 desktop/backend.py "$resources/backend.py"
install -m 755 "$ffmpeg" "$resources/tools/ffmpeg"
install -m 755 "$media_dir/ffprobe" "$resources/tools/ffprobe"
if [ -f "$media_dir/LICENSE" ]; then
    install -m 644 "$media_dir/LICENSE" "$resources/tools/FFmpeg-LICENSE.txt"
fi
find "$site" -path '*/reelforge-*.dist-info/direct_url.json' -delete

archive="ReelForge-v$version-ubuntu-x64.zip"
# Preserve runtime symlinks and executable permissions in the ZIP.
(cd "$staging" && zip -qry "$archive" "$name" -x '*.pyc' '*/__pycache__/*')
mv -f "$staging/$archive" "$build_dir/$archive"
printf '%s\n' "$build_dir/$archive"
