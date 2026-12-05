"""The WebUI page source, for tests that inspect it with ``ast``.

webui/Main.py is the Streamlit entry point; the panels and helpers it lays out live
in webui/components/. Many helpers need a Streamlit session or the full page, so
tests that check one helper in isolation parse the source and compile only the
nodes they need, with test doubles for the rest.
"""

import ast
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"
WEBUI_COMPONENTS_DIR = ROOT_DIR / "webui" / "components"
WEBUI_PAGE_FILES = (WEBUI_MAIN, *sorted(WEBUI_COMPONENTS_DIR.glob("*.py")))


def parse_webui_page():
    """
    Parse Main.py and every webui/components module into one ``ast.Module``.

    Its body holds the top-level statements of all the files, so a test can look up
    a function or constant by name, or walk the whole page, without depending on
    which module the code lives in.
    """
    body = []
    for path in WEBUI_PAGE_FILES:
        body.extend(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body)
    return ast.Module(body=body, type_ignores=[])
