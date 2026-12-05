"""At a carry boundary, the settings page cache size should show the next unit
instead of 1024 KB."""
import ast
from pathlib import Path

from test.services.webui_sources import parse_webui_page


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def _load_format_file_size():
    """
    Load the size formatting function in isolation from the WebUI entry point.

    Importing Main.py directly would render the whole page. Only the target function
    is compiled here, but it is still the merged real implementation, so the
    assertions cover production behavior rather than a copy inside the test.
    """
    tree = parse_webui_page()
    selected_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_format_file_size"
    ]
    namespace = {}
    module = ast.fix_missing_locations(ast.Module(body=selected_nodes, type_ignores=[]))
    exec(compile(module, str(WEBUI_MAIN), "exec"), namespace)
    return namespace["_format_file_size"]


format_file_size = _load_format_file_size()


def test_format_file_size_steps_up_when_rounding_reaches_1024():
    assert format_file_size(0) == "0 B"
    assert format_file_size(1023) == "1023 B"
    assert format_file_size(1024) == "1 KB"
    assert format_file_size(1024 * 1024 - 1) == "1.00 MB"
    assert format_file_size(1024 * 1024) == "1.00 MB"
    assert format_file_size(1024**3 - 1) == "1.00 GB"
    assert format_file_size(1024**3) == "1.00 GB"


def test_format_file_size_keeps_ordinary_values_in_the_current_unit():
    assert format_file_size(512) == "512 B"
    assert format_file_size(1536) == "2 KB"
    assert format_file_size(2.5 * 1024 * 1024) == "2.50 MB"
