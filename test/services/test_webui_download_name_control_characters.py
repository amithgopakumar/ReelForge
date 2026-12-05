"""Task history download filenames must strip control and bidi text control
characters."""
import ast
import os
import re
from collections.abc import Mapping
from pathlib import Path

from test.services.webui_sources import parse_webui_page


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"
DOWNLOAD_NAME_HELPERS = {"_build_video_download_name"}
DOWNLOAD_NAME_CONSTANTS = {
    "_DOWNLOAD_FILENAME_INVALID_PATTERN",
    "_WINDOWS_RESERVED_FILENAMES",
}


def _load_download_name_helpers():
    """
    Load the pure download-filename functions from the WebUI entry point in
    isolation.

    Importing Main.py directly would run the whole page render. Only the target
    constants and functions are compiled here, yet what runs is still the real merged
    implementation, so the assertions cover production behaviour rather than a copy
    inside the test.
    """
    tree = parse_webui_page()
    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in DOWNLOAD_NAME_CONSTANTS
            for target in node.targets
        ):
            selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in DOWNLOAD_NAME_HELPERS:
            selected_nodes.append(node)

    namespace = {"os": os, "re": re, "Mapping": Mapping}
    module = ast.fix_missing_locations(ast.Module(body=selected_nodes, type_ignores=[]))
    exec(compile(module, str(WEBUI_MAIN), "exec"), namespace)
    return namespace


build_video_download_name = _load_download_name_helpers()[
    "_build_video_download_name"
]

# List the characters that must be removed explicitly instead of copying the range
# logic from the production code: if the implementation gets a range wrong, the
# assertion fails outright instead of missing the bug along with the implementation.
# C0 control characters and U+0085, U+2028 and U+2029 are already handled by
# whitespace collapsing, but each is still checked here so a later change cannot put
# them back into filenames.
C0_CONTROL_CHARACTERS = ("\x00", "\x08", "\x1b", "\x1f")
C1_CONTROL_CHARACTERS = ("\x7f", "\x80", "\x85", "\x9f")
BIDIRECTIONAL_CONTROL_CHARACTERS = (
    "‎",
    "‏",
    "‪",
    "‫",
    "‬",
    "‭",
    "‮",
    "⁦",
    "⁧",
    "⁨",
    "⁩",
)
LINE_SEPARATOR_CHARACTERS = (" ", " ")


def test_download_name_drops_bidirectional_override_from_subject():
    """U+202E renders the following characters reversed, faking a different,
    plausible-looking extension."""
    download_name = build_video_download_name("holiday‮4pm", 1, 1)

    assert "‮" not in download_name
    assert download_name == "holiday 4pm.mp4"


def test_download_name_drops_every_unsafe_character_from_subject():
    """None of the characters rejected by the upload entry point may reach the
    download filename."""
    unsafe_characters = (
        C0_CONTROL_CHARACTERS
        + C1_CONTROL_CHARACTERS
        + BIDIRECTIONAL_CONTROL_CHARACTERS
        + LINE_SEPARATOR_CHARACTERS
    )
    for character in unsafe_characters:
        download_name = build_video_download_name(f"trip{character}note", 1, 1)

        assert character not in download_name, f"U+{ord(character):04X} survived"
        assert download_name == "trip note.mp4"


def test_download_name_keeps_ordinary_multilingual_subjects():
    """Removing control characters must not rewrite ordinary subjects along the
    way, including Hindi, accented letters and punctuation."""
    assert build_video_download_name("मुंबई की सैर", 1, 1) == "मुंबई की सैर.mp4"
    assert build_video_download_name("Café déjà vu", 2, 3) == "Café déjà vu-2.mp4"
    assert (
        build_video_download_name("A day: in / Mumbai?", 2, 3)
        == "A day in Mumbai-2.mp4"
    )
