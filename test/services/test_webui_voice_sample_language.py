import ast
import wave
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import voice
from app.utils import utils

from test.services.webui_sources import parse_webui_page


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"
LOCALES = utils.load_locales(str(ROOT_DIR / "webui" / "i18n"))


def _main_literal(name):
    """A literal module-level constant from webui/Main.py."""
    tree = parse_webui_page()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(name)


VOICE_PREVIEW_SAMPLES = _main_literal("VOICE_PREVIEW_SAMPLES")


def _sample(language):
    if language in LOCALES:
        return LOCALES[language]["Translation"]["Voice Example"]
    return VOICE_PREVIEW_SAMPLES[language]


def _load_voice_preview_sample(ui_language):
    """Load the sample picker alone, with tr() bound to one WebUI language."""
    tree = parse_webui_page()
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_get_voice_preview_sample"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {
        "voice": voice,
        "locales": LOCALES,
        "VOICE_PREVIEW_SAMPLES": VOICE_PREVIEW_SAMPLES,
        "tr": lambda key: LOCALES[ui_language]["Translation"][key],
    }
    exec(compile(module, str(WEBUI_MAIN), "exec"), namespace)
    return namespace["_get_voice_preview_sample"]


@pytest.mark.parametrize(
    "ui_language,voice_name,sample_language",
    [
        # Edge returns no audio for text a voice cannot read: each voice previews
        # in its own language, and English voices use the English sample.
        ("en", "en-US-JennyNeural-Female", "en"),
        ("en", "en-IN-NeerjaNeural-Female", "en"),
        ("en", "hi-IN-MadhurNeural-Male", "hi"),
        ("en", "ta-IN-PallaviNeural-Female", "ta"),
        ("en", "te-IN-MohanNeural-Male", "te"),
        ("en", "kn-IN-GaganNeural-Male", "kn"),
        ("en", "ml-IN-MidhunNeural-Male", "ml"),
        # Languages without a sample fall back to English.
        ("en", "ja-JP-NanamiNeural-Female", "en"),
        ("en", "ar-SA-ZariyahNeural-Female", "en"),
        # Voices of other providers keep the sample of the WebUI language.
        ("en", "gemini:Puck-Male", "en"),
        ("en", "siliconflow:FunAudioLLM/CosyVoice2-0.5B:alex-Male", "en"),
    ],
)
def test_edge_voice_sample_is_in_the_language_of_the_voice(
    ui_language, voice_name, sample_language
):
    sample = _load_voice_preview_sample(ui_language)(voice_name)

    assert sample == _sample(sample_language)


def test_voice_sample_button_sends_the_hindi_sample_for_a_hindi_voice():
    """A Hindi voice previews the Hindi sample, not the English interface text."""
    test_ui = dict(
        config.ui,
        voice_mode="tts",
        tts_server="azure-tts-v1",
        voice_name="hi-IN-MadhurNeural-Male",
    )

    def fake_tts(**kwargs):
        with wave.open(kwargs["voice_file"], "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(24000)
            audio.writeframes(bytes(4800))
        return object()

    with (
        patch.object(config, "ui", test_ui),
        patch.object(config, "save_config"),
        patch.object(voice, "tts", side_effect=fake_tts) as synthesize,
        patch.object(voice, "get_audio_duration", return_value=0.1),
    ):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=30)
        app.session_state["ui_language"] = "en"
        app.run()
        next(
            button
            for button in app.button
            if str(getattr(button, "key", "")).startswith("play_voice_button")
        ).click().run()

    synthesize.assert_called_once()
    assert synthesize.call_args.kwargs["voice_name"] == "hi-IN-MadhurNeural-Male"
    assert synthesize.call_args.kwargs["text"] == _sample("hi")
    assert len(app.get("audio")) == 1
    assert [item.value for item in app.error] == []
    assert [str(item.value) for item in app.exception] == []
