#!/usr/bin/env sh

CURRENT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export PYTHONPATH="$CURRENT_DIR${PYTHONPATH:+:$PYTHONPATH}"

# 0.0.0.0 only means "listen on all network interfaces" and is not a usable browser
# address. On macOS/Linux, opening http://0.0.0.0:8501 in a browser may go through a
# proxy or gateway and end in a 502. Bind to and open 127.0.0.1 by default, matching
# the Windows startup script.
REELFORGE_WEBUI_HOST="${REELFORGE_WEBUI_HOST:-127.0.0.1}"
REELFORGE_WEBUI_PORT="${REELFORGE_WEBUI_PORT:-8501}"

if [ -x "$CURRENT_DIR/.venv/bin/python" ]; then
  set -- "$CURRENT_DIR/.venv/bin/python" -m streamlit
  find_port() { find_available_port "$CURRENT_DIR/.venv/bin/python"; }
elif command -v uv >/dev/null 2>&1; then
  set -- uv run streamlit
  find_port() { find_available_port uv run python; }
elif command -v streamlit >/dev/null 2>&1; then
  echo "***** Warning: using streamlit from PATH. If dependencies fail, run 'uv sync --frozen' first. *****"
  set -- streamlit
  find_port() { find_available_port python3; }
else
  echo "***** Neither project Python, uv, nor streamlit was found. Please install dependencies first. *****"
  exit 1
fi

find_available_port() {
  WEBUI_HOST="$REELFORGE_WEBUI_HOST" WEBUI_PORT="$REELFORGE_WEBUI_PORT" "$@" - <<'PY' 2>/dev/null
import os
import socket
import sys

host = os.environ.get("WEBUI_HOST", "127.0.0.1")
preferred = int(os.environ.get("WEBUI_PORT", "8501"))
candidates = [preferred] + [port for port in range(8502, 8600) if port != preferred]

for port in candidates:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            continue
        print(port)
        sys.exit(0)

sys.exit(1)
PY
}

# Probe ports with Python to avoid depending on lsof/nc, which differ across
# macOS/Linux distributions.
SELECTED_WEBUI_PORT=$(find_port)

if [ -z "$SELECTED_WEBUI_PORT" ]; then
  echo "***** No available WebUI port found in 8501-8599 for $REELFORGE_WEBUI_HOST. *****"
  exit 1
fi

if [ "$SELECTED_WEBUI_PORT" != "$REELFORGE_WEBUI_PORT" ]; then
  echo "***** Port $REELFORGE_WEBUI_PORT is unavailable, using $SELECTED_WEBUI_PORT instead. *****"
fi

REELFORGE_WEBUI_PORT="$SELECTED_WEBUI_PORT"

echo "***** WebUI address: http://$REELFORGE_WEBUI_HOST:$REELFORGE_WEBUI_PORT *****"
"$@" run "$CURRENT_DIR/webui/Main.py" \
  --server.address="$REELFORGE_WEBUI_HOST" \
  --server.port="$REELFORGE_WEBUI_PORT" \
  --browser.serverAddress="$REELFORGE_WEBUI_HOST" \
  --browser.gatherUsageStats=False \
  --client.toolbarMode=minimal \
  --logger.hideWelcomeMessage=True \
  --server.showEmailPrompt=False \
  --server.enableCORS=True
