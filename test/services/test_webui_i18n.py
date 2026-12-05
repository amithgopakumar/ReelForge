import ast
import json
import re
import unittest
from pathlib import Path

from app.models.llm_provider import get_llm_provider
from app.utils import utils

from test.services.webui_sources import parse_webui_page


ROOT_DIR = Path(__file__).parent.parent.parent
I18N_DIR = ROOT_DIR / "webui" / "i18n"
LLM_PROVIDER_TIPS_PREFIX = "llm_provider_tips."
TTS_PROVIDER_TIPS_PREFIX = "tts_provider_tips."
# The WebUI ships in English only. The secondary-locale checks below still guard any
# translation file that is added to webui/i18n later.
SECONDARY_LOCALES = tuple(sorted(p.stem for p in I18N_DIR.glob("*.json") if p.stem != "en"))
INDIAN_SCRIPT_LANGUAGES = ("hi-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN")
PROVIDER_TIPS_PREFIXES = (
    LLM_PROVIDER_TIPS_PREFIX,
    TTS_PROVIDER_TIPS_PREFIX,
)
# Partner providers' brand names and long descriptions are maintained only in
# English. Secondary locales all fall back to English, so the identical brand name is
# not copied ten times and long descriptions do not end up updated in only some
# languages.
ENGLISH_FALLBACK_KEYS = frozenset(
    {
        "Aigei",
        "Aigei API Key",
        "Aigei API Key Link",
        "Aigei Asset Library Link",
        "Aigei Billing Notice",
        "Aigei Material Concurrency Help",
        "Aigei Request ID",
        "Aigei Video Keywords",
        "Aigei Video Keywords Help",
        "Confirm Aigei Charge",
        "Confirm Aigei Charge Required",
        "aigei.aspect_mismatch",
        "aigei.sideways_content",
        "aigei.balance",
        "aigei.blocked",
        "aigei.charge_changed",
        "aigei.file_failed",
        "aigei.invalid_key",
        "aigei.key_required",
        "aigei.link_failed",
        "aigei.no_matches",
        "aigei.quota",
        "aigei.rate_limit",
        "aigei.search_failed",
        "Generation Waiting In Queue",
        "Generation Preparing",
        "Generation Writing Script",
        "Generation Preparing Terms",
        "Generation Preparing Audio",
        "Generation Preparing Subtitles",
        "Generation Preparing Materials",
        "Generation Submitting",
        "Generation Checking",
        "Generation Remote Queued",
        "Generation Remote Running",
        "Generation Remote Completed",
        "Generation Downloading",
        "Generation Verifying",
        "Generation Rendering",
        "Generation Elapsed",
        "Generation Long Wait Hint",
        "Generation Poll Retry Hint",
        "Generation Last Checked",
        "Generation Downloaded",
        "Generation Remote Task",
        "Generation Existing Task Hint",
        "Generation Status Unavailable",
        "Generation Task Unavailable",
        "Generation Untracked Worker Hint",
        "Stop Tracking Generation",
        "Diagnostic Logging",
        "Diagnostic Logging Help",
        "Log Level",
        "Trace API Requests",
        "Trace API Requests Help",
        "Apply Logging Settings",
        "Logging Settings Applied",
        "AI Video Quote Required",
        "AI Video Quote Retained For Retry",
        "AI Video Quote Estimate Incomplete",
        "AI Video Quote Summary",
        "AI Video Quote Summary Singular",
        "AI Video Model",
        "AI Video Model Reference Price",
        "AI Video Model List Load Failed",
        "AI Video Duration Basis Actual",
        "AI Video Duration Basis Estimated",
        "AI Video Material Coverage",
        "AI Video Scene Count",
        "Confirm AI Video Charge",
        "Confirm AI Video Charge Help",
        "Confirm AI Video Charge Required",
        "Custom API Endpoint",
        "API Platform",
        "llm_provider_endpoint_selector.moonshot",
        "llm_provider_endpoint_selector_help.moonshot",
        "llm_provider_endpoint.moonshot.china",
        "llm_provider_endpoint.moonshot.global",
        "llm_provider_authentication_error.moonshot",
        "Local LLM Script Generation",
        "llm_provider_label.apimart",
        "llm_provider_label.openrouter",
        "llm_provider_label.api_route",
        "llm_provider_label.fluxionai",
        "llm_provider_label.cheaperinference",
        "llm_provider_label.requesty",
        "llm_provider_label.futureinfra",
        "llm_provider_label.yapi",
        "llm_provider_label.opper",
        "llm_provider_label.onomeo",
        "llm_provider_label.empiriolabs",
        "llm_provider_label.runcrate",
        "llm_provider_label.cloudgpu",
        "llm_provider_label.cheapaimodel",
        "llm_provider_label.uberllm",
        "llm_provider_label.atmorouter",
        "llm_provider_label.teamorouter",
        "llm_provider_label.trustedrouter",
        "llm_provider_label.llmtr",
        "llm_provider_label.worldrouter",
        "llm_provider_label.shengsuanyun",
        "llm_provider_label.infistar",
        "llm_provider_label.apinebula",
        "llm_provider_label.apixo",
        "llm_provider_label.jalapeno",
        "Jalapeno Cloud AI Video",
        "Jalapeno Cloud Video Help",
        "Jalapeno Cloud Video API Key",
        "Jalapeno Cloud Video Key Help",
        "Jalapeno Cloud Video Key Reused",
        "Jalapeno Cloud Video Model",
        "Jalapeno Cloud Video Base URL",
        "Jalapeno Cloud Video Base URL Help",
        "Jalapeno Cloud Video Resolution",
        "Jalapeno Cloud Video Specification",
        "Jalapeno Cloud Video Billing Notice",
        "Confirm Jalapeno Cloud Charge",
        "Confirm Jalapeno Cloud Charge Required",
        "llm_provider_label.muse_spark",
        "llm_provider_label.kimi_code",
        "kimi_code.oauth.login",
        "kimi_code.oauth.pending",
        "kimi_code.oauth.open_page",
        "kimi_code.oauth.success",
        "kimi_code.oauth.authorized",
        "kimi_code.oauth.disconnect",
        "kimi_code.oauth.expired",
        "kimi_code.oauth.denied",
        "kimi_code.oauth.reauth",
        "kimi_code.oauth.region_mismatch",
        "kimi_code.oauth.network_error",
        "kimi_code.oauth.poll_retry",
        "kimi_code.oauth.changed",
        "LoomLoom Poll Retry Pending",
        "LoomLoom Poll Retry Warning",
        "Resume LoomLoom Status Check",
        "Refresh AI Video Models",
        "Retry AI Video Quote",
        "LoomLoom Quote Summary Singular",
        "LoomLoom Video Terms Reuse Help",
        "Metaso MiniMax H3",
        "Metaso MiniMax H3 Help",
        "Metaso MiniMax API Key",
        "Metaso MiniMax API Key Help",
        "Metaso MiniMax Base URL",
        "Metaso MiniMax Resolution",
        "Metaso MiniMax Resolution Help",
        "Metaso MiniMax Invalid Resolution",
        "Select Metaso MiniMax Resolution",
        "Please Enter the Metaso MiniMax API Key",
        "Metaso MiniMax Billing Notice",
        "Metaso MiniMax Billing Notice Uploaded Audio",
        "Metaso MiniMax Billing Notice Without Script",
        "Confirm Metaso MiniMax Charge",
        "Confirm Metaso MiniMax Charge Help",
        "Confirm Metaso MiniMax Charge Required",
        "MuAPI AI Video",
        "MuAPI AI Video Help",
        "MuAPI API Key",
        "MuAPI API Key Help",
        "MuAPI Base URL",
        "MuAPI Base URL Help",
        "MuAPI Video Endpoint",
        "MuAPI Video Endpoint Help",
        "MuAPI Resolution",
        "MuAPI Resolution Help",
        "Please Enter the MuAPI API Key",
        "MuAPI Billing Notice",
        "MuAPI Billing Notice Without Script",
        "Confirm MuAPI Charge",
        "Confirm MuAPI Charge Help",
        "Confirm MuAPI Charge Required",
        "useapi.net AI Video",
        "useapi.net AI Video Help",
        "useapi.net API Token",
        "useapi.net API Token Help",
        "useapi.net Video Model",
        "useapi.net Video Model Help",
        "Please Enter the useapi.net API Token",
        "useapi.net Billing Notice",
        "useapi.net Billing Notice Without Script",
        "Confirm useapi.net Charge",
        "Confirm useapi.net Charge Help",
        "Confirm useapi.net Charge Required",
        "useapi.net Nano Banana Images",
        "useapi.net Nano Banana Images Help",
        "useapi.net Image Model",
        "useapi.net Image Model Help",
        "useapi_model_label.veo-3.1-lite-low-priority",
        "useapi_model_label.veo-3.1-fast",
        "useapi_model_label.veo-3.1-quality",
        "useapi_model_label.omni-flash",
        "useapi.net Resolution",
        "useapi.net Resolution Help",
        "useapi.net Upscale",
        "useapi.net Upscale None",
        "useapi.net Upscale Help",
        "Infistar AI Video",
        "Infistar AI Video Help",
        "Infistar Video Key Help",
        "Infistar Video Model",
        "Infistar Video Specification",
        "Infistar Video Invalid Model",
        "Infistar Video Billing Notice",
        "Confirm Infistar Charge",
        "Please Enter the Infistar API Key",
        "Confirm Infistar Charge Required",
        "Infistar MiniMax Landscape Help",
        "Infistar Video API Key",
        "Infistar Video Base URL",
        "Script Generation Method",
        "Script Generation Method Help",
        "Video Script Generation Failed",
        "Video Keywords Generation Failed",
        "Shengsuan Cloud AI Video",
        "Shengsuan Cloud AI Video Help",
        "Shengsuan Cloud API Key",
        "Shengsuan Cloud API Key Help",
        "Shengsuan Cloud API Key Link",
        "Shengsuan Cloud API Key Placeholder",
        "Shengsuan Cloud API Key Required",
        "Shengsuan Cloud API Key Reused",
        "Shengsuan Cloud Batch Script Generation",
        "Selected AI Video Model Unavailable",
        "Selected AI Video Ratio Unavailable",
        "Stop Tracking LoomLoom Run",
        "Stop Tracking LoomLoom Run Help",
        "Unavailable AI Video Model",
        "VoxCPM Speed Not Supported",
        "Gemini TTS Speed Not Supported",
        "MiMo TTS Speed Not Supported",
        "VoxCPM Reference Audio",
        "VoxCPM Reference Audio Help",
        "VoxCPM Reference Audio Notice",
        "VoxCPM Reference Audio Empty",
        "VoxCPM Reference Audio Upload Too Large",
        "Validating VoxCPM Reference Audio",
        "VoxCPM Reference Audio Invalid",
        "VoxCPM High Fidelity Delivery",
        "VoxCPM High Fidelity Delivery Help",
        "VoxCPM Separate Prompt Audio",
        "VoxCPM Separate Prompt Audio Help",
        "VoxCPM Prompt Audio",
        "VoxCPM Prompt Audio Help",
        "VoxCPM Prompt Text",
        "VoxCPM Prompt Text Help",
        "Transcribe VoxCPM Prompt Audio",
        "Transcribe VoxCPM Prompt Audio Help",
        "Transcribing VoxCPM Prompt Audio",
        "VoxCPM Prompt Audio Transcribed",
        "VoxCPM Prompt Audio Transcription Failed",
        "VoxCPM Prompt Transcript Review",
        "VoxCPM Prompt Audio Empty",
        "VoxCPM Prompt Audio Upload Too Large",
        "Validating VoxCPM Prompt Audio",
        "VoxCPM Prompt Text Required",
        "VoxCPM Prompt Pair Required",
        "VoxCPM Prompt Invalid",
        "None (Animation)",
    }
)
FORMAT_PLACEHOLDER_PATTERN = re.compile(r"(?<!\{)\{([a-zA-Z_][a-zA-Z0-9_]*)\}(?!\})")
MARKDOWN_URL_PATTERN = re.compile(r"\[[^\]]+\]\((https?://[^)]+)\)")


class _TrKeyVisitor(ast.NodeVisitor):
    def __init__(self):
        self.keys = set()

    def visit_Call(self, node):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "tr"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            self.keys.add(node.args[0].value)
        self.generic_visit(node)


def _webui_tr_keys():
    """Collect the literal tr() keys used in every Python file under webui/."""
    visitor = _TrKeyVisitor()
    for path in sorted((ROOT_DIR / "webui").rglob("*.py")):
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    return visitor


def _load_translation(locale):
    data = json.loads((I18N_DIR / f"{locale}.json").read_text(encoding="utf-8"))
    return data.get("Translation", {})


def _support_locales():
    """Script language codes offered by the WebUI (keys of SCRIPT_LANGUAGE_NAMES)."""
    tree = parse_webui_page()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "SCRIPT_LANGUAGE_NAMES"
            for target in node.targets
        ):
            return list(ast.literal_eval(node.value))
    return None


def _duplicate_translation_keys(path):
    """Return keys defined more than once in the raw locale text; JSON parsing keeps
    only the last one."""
    duplicates = []

    def collect(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                duplicates.append(key)
            seen.add(key)
        return dict(pairs)

    json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=collect)
    return duplicates


def _required_translation_keys(translations):
    """Return the keys secondary languages must maintain; long provider descriptions
    always fall back to English."""
    return {
        key
        for key in translations
        if key not in ENGLISH_FALLBACK_KEYS
        and not key.startswith(PROVIDER_TIPS_PREFIXES)
    }


def _format_placeholders(value):
    """Extract runtime format variables so translations cannot drop or rename them."""
    return set(FORMAT_PLACEHOLDER_PATTERN.findall(value))


def _markdown_urls(value):
    """Extract Markdown link targets: link text may be translated, but the URL must
    not be broken."""
    return set(MARKDOWN_URL_PATTERN.findall(value))


class TestWebuiI18n(unittest.TestCase):
    def test_webui_ships_english_only(self):
        """Only the English interface ships; the language picker hides itself."""
        locales = utils.load_locales(str(I18N_DIR))
        self.assertEqual(sorted(locales), ["en"])
        self.assertEqual(utils.resolve_ui_language("", "hi-IN", locales), "en")

    def test_saved_ui_language_takes_priority_over_browser_locale(self):
        language = utils.resolve_ui_language(
            saved_language="de",
            browser_locale="ko-KR",
            supported_languages=["ko", "en", "de"],
        )

        self.assertEqual(language, "de")

    def test_browser_locale_is_normalized_to_supported_base_language(self):
        self.assertEqual(
            utils.resolve_ui_language("", "ko-KR", ["ko", "en"]),
            "ko",
        )
        self.assertEqual(
            utils.resolve_ui_language(None, "pt_BR", ["en", "pt"]),
            "pt",
        )

    def test_unsupported_browser_locale_falls_back_to_english(self):
        language = utils.resolve_ui_language(
            saved_language="",
            browser_locale="fr-FR",
            supported_languages=["ko", "en"],
        )

        self.assertEqual(language, "en")

    def test_english_locale_covers_static_webui_labels(self):
        visitor = _webui_tr_keys()

        en_keys = set(_load_translation("en"))

        self.assertEqual(sorted(visitor.keys - en_keys), [])

    def test_shengsuanyun_provider_tips_keep_registration_and_model_links(self):
        """Partner entry points and the model catalog are product configuration, so
        later copy edits must not accidentally remove the registration links."""
        expected_urls = {
            "https://www.shengsuanyun.com/",
            "https://global.modelmesh.info/model",
        }

        for locale in ("en",):
            with self.subTest(locale=locale):
                tips = _load_translation(locale)["llm_provider_tips.shengsuanyun"]
                provider = get_llm_provider("shengsuanyun")
                rendered = tips.format(
                    api_key_url=provider.effective_api_key_url(),
                    default_base_url=provider.effective_default_base_url,
                    default_model=provider.default_model,
                )
                self.assertEqual(_markdown_urls(rendered), expected_urls)

    def test_metaso_api_key_label_keeps_sign_up_link(self):
        """The Metaso key label links to the plain sign-up page."""
        expected_url = "https://metaso.cn/minimax-h3/"

        for locale in ("en",):
            with self.subTest(locale=locale):
                label = _load_translation(locale)["Metaso MiniMax API Key"]
                self.assertEqual(_markdown_urls(label), {expected_url})

    def test_useapi_token_label_keeps_token_link(self):
        """The useapi.net token link uses the same URL as the provider."""
        from app.services import useapi

        for locale in ("en",):
            with self.subTest(locale=locale):
                label = _load_translation(locale)["useapi.net API Token"]
                self.assertEqual(_markdown_urls(label), {useapi.TOKEN_URL})

    def test_secondary_locales_cover_english_locale(self):
        en_translations = _load_translation("en")
        required_en_keys = _required_translation_keys(en_translations)

        for locale in SECONDARY_LOCALES:
            with self.subTest(locale=locale):
                locale_keys = set(_load_translation(locale))
                self.assertEqual(sorted(required_en_keys - locale_keys), [])

    def test_secondary_locales_do_not_duplicate_provider_tips(self):
        # Long provider config descriptions are maintained only in English; other
        # languages fall back to English at runtime. Copying these keys is forbidden,
        # so no half-translated content appears that nobody keeps up to date.
        for locale in SECONDARY_LOCALES:
            with self.subTest(locale=locale):
                locale_keys = set(_load_translation(locale))
                duplicated_keys = sorted(
                    key for key in locale_keys if key.startswith(PROVIDER_TIPS_PREFIXES)
                )
                self.assertEqual(duplicated_keys, [])

    def test_secondary_locales_do_not_duplicate_english_fallback_keys(self):
        for locale in SECONDARY_LOCALES:
            with self.subTest(locale=locale):
                locale_keys = set(_load_translation(locale))
                self.assertEqual(sorted(ENGLISH_FALLBACK_KEYS & locale_keys), [])

    def test_secondary_locales_cover_static_webui_labels(self):
        visitor = _webui_tr_keys()

        for locale in SECONDARY_LOCALES:
            with self.subTest(locale=locale):
                locale_keys = set(_load_translation(locale))
                self.assertEqual(
                    sorted(visitor.keys - locale_keys - ENGLISH_FALLBACK_KEYS),
                    [],
                )

    def test_secondary_locales_preserve_format_placeholders(self):
        en_translations = _load_translation("en")

        for locale in SECONDARY_LOCALES:
            locale_translations = _load_translation(locale)
            for key in _required_translation_keys(en_translations):
                with self.subTest(locale=locale, key=key):
                    self.assertEqual(
                        _format_placeholders(locale_translations[key]),
                        _format_placeholders(en_translations[key]),
                    )

    def test_secondary_locales_preserve_markdown_urls(self):
        en_translations = _load_translation("en")

        for locale in SECONDARY_LOCALES:
            locale_translations = _load_translation(locale)
            for key in _required_translation_keys(en_translations):
                with self.subTest(locale=locale, key=key):
                    self.assertEqual(
                        _markdown_urls(locale_translations[key]),
                        _markdown_urls(en_translations[key]),
                    )

    def test_script_language_options_are_english_and_indian_languages(self):
        support_locales = _support_locales()

        self.assertEqual(support_locales, ["en-US", "en-IN", *INDIAN_SCRIPT_LANGUAGES])

    def test_indian_script_languages_have_builtin_voices(self):
        """Every Indian script language must have free built-in voices, so a script in
        that language can always be narrated."""
        voices = json.loads(
            (ROOT_DIR / "app" / "services" / "data" / "azure_voices.json").read_text(
                encoding="utf-8"
            )
        )
        for language in INDIAN_SCRIPT_LANGUAGES:
            with self.subTest(language=language):
                matching = {
                    item["name"]
                    for item in voices
                    if item["name"].startswith(f"{language}-")
                }
                self.assertGreaterEqual(len(matching), 2)

    def test_locale_files_do_not_redefine_a_translation_key(self):
        """
        When a key repeats in one JSON object, parsing keeps only the last one and
        silently drops the earlier one. Video transitions and subtitle animations once
        shared the "None" key, so a translated transition dropdown showed "No
        animation".
        Check the raw locale text directly so the same kind of override cannot slip
        past the tr() key coverage test again.
        """

        for path in sorted(I18N_DIR.glob("*.json")):
            with self.subTest(locale=path.stem):
                self.assertEqual(_duplicate_translation_keys(path), [])
