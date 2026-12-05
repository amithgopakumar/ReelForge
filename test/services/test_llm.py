import json
import os
import sys
import tempfile
import tomllib
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.config import config
from app.models.llm_provider import (
    DEFAULT_LLM_PROVIDER_ID,
    LLM_PROVIDER_REGISTRY,
    LLM_PROVIDERS,
    get_llm_provider,
    normalize_provider_override,
)
from app.models.schema import VideoScriptRequest, VideoSocialMetadataRequest
from app.services import llm

RUN_INTEGRATION_TESTS = os.environ.get("REELFORGE_RUN_INTEGRATION_TESTS", "").lower() in {
    "1",
    "true",
    "yes",
}


class TestScriptPromptOptions(unittest.TestCase):
    def test_normalize_text_response_preserves_internal_newlines(self):
        """
        Normalization only trims leading and trailing whitespace and must not remove
        newlines inside the body. Double newlines separate script paragraphs, and a
        single newline may be a subtitle line the model returned on purpose.
        """
        result = llm._normalize_text_response(
            "\n  Line one\nLine two\n\nParagraph three  \n",
            "openai",
        )

        self.assertEqual(result, "Line one\nLine two\n\nParagraph three")

    def test_normalize_text_response_removes_think_blocks(self):
        """
        Reasoning models may return `<think>...</think>`. The script generation
        pipeline must keep only the final text so the reasoning never reaches the
        subtitles or voiceover.
        """
        result = llm._normalize_text_response(
            "<think>\nI should reason here.\n</think>\nTest succeeded",
            "minimax",
        )

        self.assertEqual(result, "Test succeeded")

    def test_normalize_text_response_rejects_think_only_response(self):
        """
        If the model returns only a think block with no final answer, treat it as
        empty content so it triggers a retry or a clear error.
        """
        with self.assertRaises(ValueError):
            llm._normalize_text_response("<think>hidden reasoning</think>", "minimax")

    def test_normalize_text_response_removes_unclosed_think_block(self):
        """
        Some gateways may return only an unclosed `<think>` because of truncation.
        That content must not reach the final script either; if nothing is left
        after cleanup, treat it as an empty response.
        """
        with self.assertRaises(ValueError):
            llm._normalize_text_response("<think>hidden reasoning", "minimax")

    def test_normalize_text_response_removes_reasoning_before_unopened_close(self):
        """
        When the opening `<think>` lives in the chat template, the model output only
        contains the reasoning and the closing tag. The reasoning before the closing
        tag must not reach the script, and output with only reasoning is also
        treated as an empty response.
        """
        result = llm._normalize_text_response(
            "The user wants a sea script. Let me plan.\n</think>\n\n"
            "The ocean is vast.\n\nIt covers our planet.",
            "deepseek",
        )

        self.assertEqual(result, "The ocean is vast.\n\nIt covers our planet.")
        with self.assertRaises(ValueError):
            llm._normalize_text_response("hidden reasoning\n</THINK>\n", "ollama")

    def test_build_script_prompt_appends_advanced_requirements(self):
        """
        Advanced script requirements are only appended as extra constraints and do
        not replace the default system prompt. Regular users who configure nothing
        keep the stable default rules, while advanced users can still refine the
        style.
        """
        prompt = llm.build_script_prompt(
            video_subject="Coffee",
            language="hi-IN",
            paragraph_number=3,
            video_script_prompt="Casual tone, aimed at programmers",
        )

        self.assertIn("# Role: Video Script Generator", prompt)
        self.assertIn("- video subject: Coffee", prompt)
        self.assertIn("- number of paragraphs: 3", prompt)
        self.assertIn("- language: hi-IN", prompt)
        self.assertIn("# Additional User Requirements:", prompt)
        self.assertIn("Casual tone, aimed at programmers", prompt)

    def test_custom_system_prompt_keeps_runtime_context(self):
        """
        A custom system prompt replaces the default script rules, but the service
        layer still appends the video subject, language and paragraph count so
        advanced users can't leave out required context.
        """
        prompt = llm.build_script_prompt(
            video_subject="Camping",
            language="en",
            paragraph_number=2,
            custom_system_prompt="Only write cinematic narration.",
        )

        self.assertNotIn("# Role: Video Script Generator", prompt)
        self.assertIn("Only write cinematic narration.", prompt)
        self.assertIn("- video subject: Camping", prompt)
        self.assertIn("- number of paragraphs: 2", prompt)
        self.assertIn("- language: en", prompt)

    def test_generate_script_sends_custom_prompt_to_llm(self):
        captured = {}

        def fake_generate_response(prompt):
            captured["prompt"] = prompt
            return "First paragraph.\n\nSecond paragraph."

        with patch.object(
            llm, "_generate_response", side_effect=fake_generate_response
        ):
            result = llm.generate_script(
                video_subject="Coffee",
                language="hi-IN",
                paragraph_number=2,
                video_script_prompt="Make the opening more suspenseful",
            )

        self.assertEqual(result, "First paragraph.\n\nSecond paragraph.")
        self.assertIn("- number of paragraphs: 2", captured["prompt"])
        self.assertIn("Make the opening more suspenseful", captured["prompt"])

    def test_generate_script_reuses_submitted_config_snapshot(self):
        """
        Config the WebUI applies after a background task finishes must not change a
        model request that is still retrying.
        """
        captured = {}
        app_config = {
            "llm_provider": "openai",
            "openai_api_key": "snapshot-key",
            "openai_model_name": "snapshot-model",
        }

        def fake_generate_response(prompt, app_config=None):
            captured["prompt"] = prompt
            captured["app_config"] = app_config
            return "Snapshot response"

        with patch.object(
            llm, "_generate_response", side_effect=fake_generate_response
        ):
            result = llm.generate_script(
                video_subject="Snapshot test",
                app_config=app_config,
            )

        self.assertEqual(result, "Snapshot response")
        self.assertIs(captured["app_config"], app_config)
        self.assertEqual(captured["app_config"]["openai_api_key"], "snapshot-key")

    def test_generate_script_retries_provider_error_instead_of_using_it_as_narration(self):
        with patch.object(
            llm,
            "_generate_response",
            side_effect=["Error: temporary provider failure", "Real narration."],
        ) as generate_response:
            result = llm.generate_script(video_subject="Coffee")

        self.assertEqual(result, "Real narration.")
        self.assertEqual(generate_response.call_count, 2)

    def test_generate_script_returns_empty_when_provider_always_fails(self):
        with patch.object(
            llm, "_generate_response", return_value="Error: invalid API key"
        ):
            result = llm.generate_script(video_subject="Coffee")

        self.assertEqual(result, "")

    def test_generate_script_does_not_return_stale_provider_error_after_retries(self):
        responses = ["Error: daily quota exhausted"] + [
            RuntimeError("provider unavailable")
        ] * (llm._max_retries - 1)
        with patch.object(
            llm, "_generate_response", side_effect=responses
        ) as generate_response:
            result = llm.generate_script(video_subject="Coffee")

        self.assertEqual(result, "")
        self.assertEqual(generate_response.call_count, llm._max_retries)

    def test_generate_script_strips_markdown_code_fence(self):
        with patch.object(
            llm,
            "_generate_response",
            return_value="\x60\x60\x60text\nFirst paragraph.\n\nSecond paragraph.\n\x60\x60\x60",
        ):
            result = llm.generate_script(
                video_subject="Test",
                paragraph_number=2,
            )

        self.assertEqual(result, "First paragraph.\n\nSecond paragraph.")
        self.assertNotIn("\x60\x60\x60", result)

    def test_generate_script_strips_each_bracket_group_independently(self):
        """
        format_response must remove each [bracket] and (paren) group in
        isolation.  The greedy form [.*] matches from the first opener to
        the *last* closer on the line, silently deleting all text in between.

        Example – greedy bug:
            "[Intro] Great content [end]"  →  "."     (all inner text lost)
        Expected with non-greedy fix:
            "[Intro] Great content [end]"  →  " Great content "
        """

        def fake_generate_response(prompt):
            # Two bracket groups and two paren groups on the same line.
            return (
                "[Scene: Beach] A beautiful day at the [location: ocean].\n\n"
                "Save (at least) 10% of your income (monthly)."
            )

        with patch.object(
            llm, "_generate_response", side_effect=fake_generate_response
        ):
            result = llm.generate_script(video_subject="savings tips", language="en-US")

        # Each bracket / paren group should be gone, but the surrounding words
        # must survive.
        self.assertNotIn("[", result)
        self.assertNotIn("]", result)
        self.assertNotIn("(", result)
        self.assertNotIn(")", result)
        self.assertIn("A beautiful day at the", result)
        self.assertIn("10% of your income", result)

    def test_generate_terms_can_request_script_ordered_keywords(self):
        """
        Matching footage in script order relies on the LLM returning ordered
        keywords. No real model is called here; this only verifies that the service
        layer writes the "output in script narration order" constraint into the
        prompt, so the later footage download isn't ordered while the keywords are
        still unordered, global topic words.
        """
        captured = {}

        def fake_generate_response(prompt):
            captured["prompt"] = prompt
            return '["opening city", "middle office", "final sunset"]'

        with patch.object(
            llm, "_generate_response", side_effect=fake_generate_response
        ):
            result = llm.generate_terms(
                video_subject="startup story",
                video_script="First city. Then office. Finally sunset.",
                amount=3,
                match_script_order=True,
            )

        self.assertEqual(result, ["opening city", "middle office", "final sunset"])
        self.assertIn("chronological stock-video search terms", captured["prompt"])
        self.assertIn("same order as the script narration", captured["prompt"])

    def test_generate_terms_returns_empty_list_on_provider_error(self):
        """
        A provider error must keep generate_terms' List[str] return contract.

        A non-empty ``Error: ...`` string is truthy in Python. If it were returned
        directly, the task layer would treat it as a valid keyword, and the footage
        download layer might then send one search request per character.
        """
        with patch.object(
            llm,
            "_generate_response",
            return_value="Error: invalid API key",
        ):
            result = llm.generate_terms(
                video_subject="startup story",
                video_script="A short startup story.",
            )

        self.assertEqual(result, [])
        self.assertIsInstance(result, list)

    def test_generate_terms_retries_non_string_items_in_recovered_json(self):
        """The prose-wrapped JSON recovery path must enforce List[str] too."""
        with patch.object(
            llm,
            "_generate_response",
            side_effect=[
                'Search terms: [123, {"query": "coffee"}]',
                'Search terms: ["coffee beans", "barista tools"]',
            ],
        ) as generate_response:
            result = llm.generate_terms(
                video_subject="Coffee",
                video_script="How to brew coffee.",
            )

        self.assertEqual(result, ["coffee beans", "barista tools"])
        self.assertEqual(generate_response.call_count, 2)

    def test_video_script_request_rejects_invalid_advanced_options(self):
        """
        The API request model must limit the advanced prompt parameters, so external
        callers can't bypass the WebUI and pass an invalid paragraph count or an
        overly long prompt that makes model cost and output unpredictable.
        """
        with self.assertRaises(ValidationError):
            VideoScriptRequest(video_subject="Coffee", paragraph_number=0)

        with self.assertRaises(ValidationError):
            VideoScriptRequest(
                video_subject="Coffee",
                video_script_prompt="x" * (llm.MAX_SCRIPT_PROMPT_LENGTH + 1),
            )


class TestLLMConnection(unittest.TestCase):
    def setUp(self):
        self.original_app_config = dict(config.app)

    def tearDown(self):
        config.app.clear()
        config.app.update(self.original_app_config)

    def test_connection_sends_one_minimal_request(self):
        """The connection test sends one fixed minimal request and skips script retries."""
        with (
            patch.object(llm, "_generate_response", return_value="OK") as generate,
            patch.object(llm, "perf_counter", side_effect=[10.0, 10.25]),
        ):
            result = llm.test_connection()

        generate.assert_called_once_with(
            prompt="Reply with exactly: OK",
            request_timeout=llm.LLM_CONNECTION_TEST_TIMEOUT_SECONDS,
            max_retries=llm.LLM_CONNECTION_TEST_MAX_RETRIES,
        )
        self.assertEqual(result, (True, "", 0.25))

    def test_connection_applies_bounded_timeout_and_disables_sdk_retries(self):
        """
        The connection test's short timeout and disabled retries must apply to the
        actual SDK client (issue #1642).
        """
        config.app.update(
            {
                "llm_provider": "openai",
                "openai_api_key": "test-key",
                "openai_model_name": "test-model",
                "openai_base_url": "https://example.test/v1",
            }
        )
        captured = {}

        def create(**kwargs):
            captured.update(kwargs)
            return types.SimpleNamespace(
                chat=types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=lambda **kw: None)
                )
            )

        with patch.object(llm, "OpenAI", side_effect=create):
            llm.test_connection()

        self.assertEqual(
            captured.get("timeout"), llm.LLM_CONNECTION_TEST_TIMEOUT_SECONDS
        )
        self.assertEqual(
            captured.get("max_retries"), llm.LLM_CONNECTION_TEST_MAX_RETRIES
        )

    def test_connection_failure_hint_for_timeout_errors(self):
        """Timeout/connection failures add troubleshooting hints, not only the raw SDK message."""
        with (
            patch.object(
                llm, "_generate_response", return_value="Error: Request timed out."
            ),
            patch.object(llm, "perf_counter", side_effect=[0.0, 5.0]),
        ):
            ok, error, elapsed = llm.test_connection()

        self.assertFalse(ok)
        self.assertEqual(elapsed, 5.0)
        self.assertIn("Request timed out.", error)
        self.assertIn(f"{llm.LLM_CONNECTION_TEST_TIMEOUT_SECONDS:.0f}s", error)
        self.assertIn("reachable", error)
        self.assertIn("proxy", error)

    def test_connection_returns_provider_error(self):
        """A provider error keeps its diagnostic details and reports the request duration."""
        with (
            patch.object(
                llm,
                "_generate_response",
                return_value="Error: invalid API key",
            ),
            patch.object(llm, "perf_counter", side_effect=[20.0, 20.5]),
        ):
            result = llm.test_connection()

        self.assertEqual(result, (False, "invalid API key", 0.5))

    def test_connection_rejects_empty_response(self):
        """An empty response in edge cases shows a clear error instead of a false success."""
        with (
            patch.object(llm, "_generate_response", return_value=""),
            patch.object(llm, "perf_counter", side_effect=[30.0, 31.0]),
        ):
            result = llm.test_connection()

        self.assertEqual(result, (False, "LLM returned an empty response", 1.0))


class TestGenerateResponseTransportLimits(unittest.TestCase):
    def setUp(self):
        self.original_app_config = dict(config.app)

    def tearDown(self):
        config.app.clear()
        config.app.update(self.original_app_config)

    @staticmethod
    def _fake_client():
        """Return a minimal working client so `_generate_response` runs the full request branch."""
        message = types.SimpleNamespace(content="ok")
        choice = types.SimpleNamespace(message=message)
        completion = types.SimpleNamespace(choices=[choice])
        return types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **kwargs: completion)
            )
        )

    def test_transport_limits_forwarded_to_openai_compatible_clients(self):
        """Explicit timeout/retry limits must apply to every OpenAI-compatible client."""
        cases = [
            (
                "openai",
                "OpenAI",
                {
                    "openai_api_key": "test-key",
                    "openai_model_name": "test-model",
                    "openai_base_url": "https://example.test/v1",
                },
            ),
            (
                "azure",
                "AzureOpenAI",
                {
                    "azure_api_key": "test-key",
                    "azure_model_name": "test-model",
                    "azure_base_url": "https://example.test",
                    "azure_api_version": "2024-02-15-preview",
                },
            ),
            (
                "cloudflare",
                "OpenAI",
                {
                    "cloudflare_api_key": "test-key",
                    "cloudflare_model_name": "test-model",
                    "cloudflare_account_id": "test-account",
                    "cloudflare_gateway_id": "test-gateway",
                },
            ),
        ]
        for provider, constructor, settings in cases:
            with self.subTest(provider=provider):
                config.app.update({"llm_provider": provider, **settings})
                with (
                    patch.object(
                        llm,
                        constructor,
                        return_value=self._fake_client(),
                    ) as client_constructor,
                    patch.object(llm, "ChatCompletion", types.SimpleNamespace),
                ):
                    result = llm._generate_response(
                        "hello",
                        request_timeout=12.5,
                        max_retries=0,
                    )

                self.assertEqual(result, "ok", result)
                kwargs = client_constructor.call_args.kwargs
                self.assertEqual(kwargs.get("timeout"), 12.5)
                self.assertEqual(kwargs.get("max_retries"), 0)

    def test_default_generation_keeps_sdk_defaults(self):
        """Without explicit limits, client arguments and generation behavior stay unchanged."""
        config.app.update(
            {
                "llm_provider": "openai",
                "openai_api_key": "test-key",
                "openai_model_name": "test-model",
                "openai_base_url": "https://example.test/v1",
            }
        )
        with (
            patch.object(
                llm, "OpenAI", return_value=self._fake_client()
            ) as client_constructor,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("hello")

        self.assertEqual(result, "ok", result)
        client_constructor.assert_called_once_with(
            api_key="test-key",
            base_url="https://example.test/v1",
        )


class TestLiteLLMProvider(unittest.TestCase):
    def setUp(self):
        self.original_app_config = dict(config.app)

    def tearDown(self):
        config.app.clear()
        config.app.update(self.original_app_config)

    def test_current_default_model_names(self):
        """WebUI and services must share default models so displayed and sent values don't drift."""
        self.assertEqual(get_llm_provider("openai").default_model, "gpt-5.5")
        self.assertEqual(get_llm_provider("aimlapi").default_model, "openai/gpt-5-5")
        self.assertEqual(get_llm_provider("deepseek").default_model, "deepseek-v4-pro")
        self.assertEqual(
            get_llm_provider("modelscope").default_model, "ZhipuAI/GLM-5.2"
        )
        self.assertEqual(
            get_llm_provider("gemini").default_model, "gemini-3.1-pro-preview"
        )
        openrouter = get_llm_provider("openrouter")
        self.assertEqual(openrouter.default_model, "minimax/minimax-m3:free")
        self.assertEqual(openrouter.default_base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(openrouter.adapter, "openai_compatible")
        self.assertTrue(openrouter.requires_api_key)
        api_route = get_llm_provider("api_route")
        self.assertEqual(api_route.default_model, "gpt-5.4-mini")
        self.assertEqual(api_route.default_base_url, "https://www.api-route.com/v1")
        self.assertEqual(api_route.adapter, "openai_compatible")
        self.assertTrue(api_route.requires_api_key)
        cheaperinference = get_llm_provider("cheaperinference")
        self.assertEqual(cheaperinference.default_model, "gpt-5.4-mini")
        self.assertEqual(
            cheaperinference.default_base_url,
            "https://api.cheaperinference.com/v1",
        )
        self.assertEqual(cheaperinference.adapter, "openai_compatible")
        self.assertTrue(cheaperinference.requires_api_key)
        self.assertEqual(
            cheaperinference.api_key_url,
            "https://cheaperinference.com/signup",
        )
        self.assertEqual(
            cheaperinference.model_docs_url,
            "https://cheaperinference.com/#models",
        )
        requesty = get_llm_provider("requesty")
        self.assertEqual(requesty.default_model, "openai/gpt-5.4-mini")
        self.assertEqual(requesty.default_base_url, "https://router.requesty.ai/v1")
        self.assertEqual(requesty.adapter, "openai_compatible")
        self.assertTrue(requesty.requires_api_key)
        self.assertEqual(requesty.api_key_url, "https://app.requesty.ai/api-keys")
        self.assertEqual(requesty.model_docs_url, "https://www.requesty.ai/models")
        futureinfra = get_llm_provider("futureinfra")
        self.assertEqual(futureinfra.default_model, "openai/gpt-4o-mini")
        self.assertEqual(futureinfra.default_base_url, "https://futureinfra.ai/v1/ai")
        self.assertEqual(futureinfra.adapter, "openai_compatible")
        self.assertTrue(futureinfra.requires_api_key)
        self.assertEqual(
            futureinfra.api_key_url,
            "https://futureinfra.ai/console/?screen=ai-router",
        )
        self.assertEqual(futureinfra.model_docs_url, "https://futureinfra.ai/ai/")
        yapi = get_llm_provider("yapi")
        self.assertEqual(yapi.default_model, "deepseek/deepseek-v4-flash")
        self.assertEqual(yapi.default_base_url, "https://api.y-api.bestvirtualgoods.com/v1")
        self.assertEqual(yapi.adapter, "openai_compatible")
        self.assertTrue(yapi.requires_api_key)
        self.assertEqual(
            yapi.api_key_url,
            "https://y-api.bestvirtualgoods.com/app/keys",
        )
        self.assertEqual(yapi.model_docs_url, "https://y-api.bestvirtualgoods.com/models")
        opper = get_llm_provider("opper")
        self.assertEqual(opper.default_model, "gpt-5.4-mini")
        self.assertEqual(opper.default_base_url, "https://api.opper.ai/v3/compat")
        self.assertEqual(opper.adapter, "openai_compatible")
        self.assertTrue(opper.requires_api_key)
        self.assertEqual(opper.api_key_url, "https://platform.opper.ai")
        self.assertEqual(opper.model_docs_url, "https://opper.ai/models")
        onomeo = get_llm_provider("onomeo")
        self.assertEqual(onomeo.default_model, "auto")
        self.assertEqual(onomeo.default_base_url, "https://onomeo.com/v1")
        self.assertEqual(onomeo.adapter, "openai_compatible")
        self.assertTrue(onomeo.requires_api_key)
        self.assertEqual(onomeo.api_key_url, "https://onomeo.com/dashboard")
        self.assertEqual(onomeo.model_docs_url, "https://onomeo.com/models")
        empiriolabs = get_llm_provider("empiriolabs")
        self.assertEqual(empiriolabs.default_model, "qwen3-8-flash")
        self.assertEqual(empiriolabs.default_base_url, "https://api.empiriolabs.ai/v1")
        self.assertEqual(empiriolabs.adapter, "openai_compatible")
        self.assertTrue(empiriolabs.requires_api_key)
        self.assertEqual(
            empiriolabs.api_key_url,
            "https://platform.empiriolabs.ai/dashboard/api-keys",
        )
        self.assertEqual(
            empiriolabs.model_docs_url,
            "https://docs.empiriolabs.ai/models-pricing",
        )
        runcrate = get_llm_provider("runcrate")
        self.assertEqual(runcrate.default_model, "deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertEqual(runcrate.default_base_url, "https://api.runcrate.ai/v1")
        self.assertEqual(runcrate.adapter, "openai_compatible")
        self.assertTrue(runcrate.requires_api_key)
        self.assertEqual(
            runcrate.api_key_url,
            "https://www.runcrate.ai/dashboard/api-keys",
        )
        self.assertEqual(
            runcrate.model_docs_url,
            "https://www.runcrate.ai/inference/pricing",
        )
        cloudgpu = get_llm_provider("cloudgpu")
        self.assertEqual(cloudgpu.default_model, "deepseek-v4-flash")
        self.assertEqual(cloudgpu.default_base_url, "https://cloudgpu.app/v1")
        self.assertEqual(cloudgpu.adapter, "openai_compatible")
        self.assertTrue(cloudgpu.requires_api_key)
        self.assertEqual(cloudgpu.api_key_url, "https://cloudgpu.app")
        self.assertEqual(cloudgpu.model_docs_url, "https://cloudgpu.app/v1/models")
        cheapaimodel = get_llm_provider("cheapaimodel")
        self.assertEqual(cheapaimodel.default_model, "deepseek-v4-1-flash")
        self.assertEqual(cheapaimodel.default_base_url, "https://api.cheapaimodel.ai/v1")
        self.assertEqual(cheapaimodel.adapter, "openai_compatible")
        self.assertTrue(cheapaimodel.requires_api_key)
        self.assertEqual(
            cheapaimodel.api_key_url, "https://console.cheapaimodel.ai/keys"
        )
        self.assertEqual(
            cheapaimodel.model_docs_url, "https://cheapaimodel.ai/models"
        )
        uberllm = get_llm_provider("uberllm")
        self.assertEqual(uberllm.default_model, "deepseek/deepseek-v4-flash")
        self.assertEqual(uberllm.default_base_url, "https://api.martllm.com/v1")
        self.assertEqual(uberllm.adapter, "openai_compatible")
        self.assertTrue(uberllm.requires_api_key)
        self.assertEqual(uberllm.api_key_url, "https://martllm.com/signup")
        self.assertEqual(uberllm.model_docs_url, "https://martllm.com/models")
        atmorouter = get_llm_provider("atmorouter")
        self.assertEqual(atmorouter.default_model, "zai/glm-5.3")
        self.assertEqual(atmorouter.default_base_url, "https://atmorouter.dev/v1")
        self.assertEqual(atmorouter.adapter, "openai_compatible")
        self.assertTrue(atmorouter.requires_api_key)
        self.assertEqual(
            atmorouter.api_key_url, "https://atmorouter.dev/dashboard/keys"
        )
        self.assertEqual(atmorouter.model_docs_url, "https://atmorouter.dev/models")
        teamorouter = get_llm_provider("teamorouter")
        self.assertEqual(teamorouter.default_model, "deepseek-v4-flash")
        self.assertEqual(
            teamorouter.default_base_url, "https://api.teamorouter.com/v1"
        )
        self.assertEqual(teamorouter.adapter, "openai_compatible")
        self.assertTrue(teamorouter.requires_api_key)
        self.assertEqual(teamorouter.api_key_url, "https://teamorouter.com/dashboard")
        self.assertEqual(teamorouter.model_docs_url, "https://teamorouter.com/models")
        trustedrouter = get_llm_provider("trustedrouter")
        self.assertEqual(trustedrouter.default_model, "deepseek/deepseek-v4-flash")
        self.assertEqual(
            trustedrouter.default_base_url, "https://api.trustedrouter.com/v1"
        )
        self.assertEqual(trustedrouter.adapter, "openai_compatible")
        self.assertTrue(trustedrouter.requires_api_key)
        self.assertEqual(
            trustedrouter.api_key_url, "https://trustedrouter.com/console/api-keys"
        )
        self.assertEqual(
            trustedrouter.model_docs_url, "https://trustedrouter.com/models"
        )
        llmtr = get_llm_provider("llmtr")
        self.assertEqual(llmtr.default_model, "qwen/qwen3.8-27b-free")
        self.assertEqual(llmtr.default_base_url, "https://llmtr.com/v1")
        self.assertEqual(llmtr.adapter, "openai_compatible")
        self.assertTrue(llmtr.requires_api_key)
        self.assertEqual(llmtr.api_key_url, "https://llmtr.com/dashboard/keys")
        self.assertEqual(llmtr.model_docs_url, "https://llmtr.com/models")
        worldrouter = get_llm_provider("worldrouter")
        self.assertEqual(worldrouter.default_model, "deepseek-v4-flash")
        self.assertEqual(
            worldrouter.default_base_url, "https://inference-api.worldrouter.ai/v1"
        )
        self.assertEqual(worldrouter.adapter, "openai_compatible")
        self.assertTrue(worldrouter.requires_api_key)
        self.assertEqual(
            worldrouter.api_key_url, "https://www.worldrouter.ai/dashboard/api-keys"
        )
        self.assertEqual(
            worldrouter.model_docs_url, "https://www.worldrouter.ai/models"
        )
        iflytek = get_llm_provider("iflytek")
        self.assertEqual(iflytek.default_model, "spark-x2.5")
        self.assertEqual(
            iflytek.default_base_url,
            "https://maas-api.cn-huabei-1.xf-yun.com/v2",
        )
        self.assertEqual(iflytek.adapter, "openai_compatible")
        self.assertTrue(iflytek.requires_api_key)
        self.assertEqual(iflytek.api_key_url, "https://maas.xfyun.cn/")
        self.assertEqual(iflytek.model_docs_url, "https://maas.xfyun.cn/modelSquare")
        pollinations = get_llm_provider("pollinations")
        self.assertEqual(pollinations.default_model, "openai-fast")
        self.assertEqual(
            pollinations.default_base_url,
            "https://gen.pollinations.ai/v1",
        )
        self.assertTrue(pollinations.requires_api_key)
        self.assertEqual(pollinations.adapter, "openai_compatible")

    def test_provider_defaults_are_not_persisted_as_user_overrides(self):
        """Defaults are only for runtime and display; only differing values go into user config."""
        self.assertEqual(
            normalize_provider_override("gpt-5.5", "gpt-5.5"),
            "",
        )
        self.assertEqual(
            normalize_provider_override("  gpt-5.5  ", "gpt-5.5"),
            "",
        )
        self.assertEqual(
            normalize_provider_override("gpt-5.6-custom", "gpt-5.5"),
            "gpt-5.6-custom",
        )

    def test_provider_registry_has_unique_stable_ids(self):
        """The registry is the only provider list source: IDs are unique and the default exists."""
        provider_ids = [provider.provider_id for provider in LLM_PROVIDER_REGISTRY]

        self.assertEqual(len(provider_ids), len(set(provider_ids)))
        self.assertEqual(len(provider_ids), len(LLM_PROVIDERS))
        self.assertIn(DEFAULT_LLM_PROVIDER_ID, LLM_PROVIDERS)

    def test_provider_registry_preserves_product_group_order(self):
        """Dropdown order: recommended, first-party, aggregators, local deployments, then others."""
        self.assertEqual(
            [provider.provider_id for provider in LLM_PROVIDER_REGISTRY],
            [
                "moonshot",
                "kimi_code",
                "openai",
                "openai_codex",
                "openai_chatgpt",
                "gemini",
                "muse_spark",
                "nvidia",
                "deepseek",
                "qwen",
                "azure",
                "volcengine",
                "grok",
                "minimax",
                "mimo",
                "iflytek",
                "apixo",
                "apinebula",
                "jalapeno",
                "infistar",
                "shengsuanyun",
                "apimart",
                "cloudflare",
                "modelscope",
                "aihubmix",
                "aimlapi",
                "evolink",
                "openrouter",
                "api_route",
                "fluxionai",
                "cheaperinference",
                "requesty",
                "futureinfra",
                "yapi",
                "opper",
                "onomeo",
                "empiriolabs",
                "runcrate",
                "cloudgpu",
                "cheapaimodel",
                "uberllm",
                "atmorouter",
                "teamorouter",
                "trustedrouter",
                "llmtr",
                "worldrouter",
                "ollama",
                "oneapi",
                "litellm",
                "groq",
                "pollinations",
            ],
        )
        self.assertEqual(
            get_llm_provider("gemini").default_label,
            "Google Gemini",
        )
        self.assertEqual(
            get_llm_provider("azure").default_label,
            "Microsoft Azure OpenAI",
        )
        shengsuanyun = get_llm_provider("shengsuanyun")
        self.assertEqual(
            shengsuanyun.api_key_url,
            "https://www.shengsuanyun.com/",
        )
        self.assertEqual(
            shengsuanyun.default_model,
            "deepseek/deepseek-v4-flash",
        )
        apimart = get_llm_provider("apimart")
        self.assertEqual(
            apimart.api_key_url,
            "https://apimart.ai/",
        )
        self.assertEqual(apimart.default_model, "gpt-5.6-terra")
        self.assertEqual(apimart.default_base_url, "https://api.apimart.ai/v1")
        muse_spark = get_llm_provider("muse_spark")
        self.assertEqual(
            muse_spark.api_key_url,
            "https://dev.meta.ai/docs/authentication",
        )
        self.assertEqual(muse_spark.default_model, "muse-spark-1.3")
        self.assertEqual(muse_spark.default_base_url, "https://api.meta.ai/v1")
        self.assertEqual(muse_spark.adapter, "openai_compatible")

        nvidia = get_llm_provider("nvidia")
        self.assertEqual(nvidia.api_key_url, "https://build.nvidia.com/settings/api-keys")
        self.assertEqual(nvidia.default_model, "nvidia/nemotron-3-ultra-550b-a55b")
        self.assertEqual(nvidia.default_base_url, "https://integrate.api.nvidia.com/v1")
        self.assertEqual(nvidia.adapter, "openai_compatible")
        openrouter = get_llm_provider("openrouter")
        self.assertEqual(
            openrouter.api_key_url,
            "https://openrouter.ai/settings/keys",
        )
        self.assertEqual(openrouter.default_model, "minimax/minimax-m3:free")
        self.assertEqual(openrouter.default_base_url, "https://openrouter.ai/api/v1")
        api_route = get_llm_provider("api_route")
        self.assertEqual(
            api_route.api_key_url,
            "https://www.api-route.com",
        )
        self.assertEqual(api_route.default_model, "gpt-5.4-mini")
        self.assertEqual(api_route.default_base_url, "https://www.api-route.com/v1")
        self.assertEqual(
            api_route.model_docs_url,
            "https://www.api-route.com/pricing",
        )

    def test_provider_registry_uses_conventional_locale_and_config_keys(self):
        """A uniform naming rule saves the WebUI from hard-coding a mapping per provider."""
        for provider in LLM_PROVIDER_REGISTRY:
            self.assertEqual(
                provider.label_key,
                f"llm_provider_label.{provider.provider_id}",
            )
            self.assertEqual(
                provider.tips_key,
                f"llm_provider_tips.{provider.provider_id}",
            )
            self.assertEqual(
                provider.config_key("api_key"),
                f"{provider.provider_id}_api_key",
            )

    def test_registry_replaces_deprecated_provider_models(self):
        """Migrate legacy default models so upgrades don't keep using removed integrations."""
        cloudflare = get_llm_provider("cloudflare")
        gemini = get_llm_provider("gemini")

        self.assertEqual(
            cloudflare.resolve_model_name("@cf/meta/llama-3.1-8b-instruct"),
            "openai/gpt-4.1-mini",
        )
        self.assertEqual(
            gemini.resolve_model_name("gemini-pro"),
            "gemini-3.1-pro-preview",
        )
        self.assertEqual(
            cloudflare.resolve_model_name("openai/gpt-5.5"),
            "openai/gpt-5.5",
        )

        pollinations = get_llm_provider("pollinations")
        self.assertEqual(
            pollinations.resolve_model_name("default"),
            "openai-fast",
        )
        self.assertEqual(
            pollinations.resolve_base_url("https://text.pollinations.ai/openai"),
            "https://gen.pollinations.ai/v1",
        )
        self.assertEqual(
            pollinations.resolve_base_url("https://example.com/v1"),
            "https://example.com/v1",
        )

    def test_provider_tip_templates_accept_registry_defaults(self):
        """Provider tip templates in every language must safely accept registry defaults."""
        i18n_dir = Path(__file__).parent.parent.parent / "webui" / "i18n"
        for locale_file in i18n_dir.glob("*.json"):
            translations = json.loads(locale_file.read_text(encoding="utf-8"))[
                "Translation"
            ]
            for provider in LLM_PROVIDER_REGISTRY:
                tips = translations.get(provider.tips_key, "")
                if not tips:
                    continue
                default_endpoint = provider.default_service_endpoint
                rendered = tips.format(
                    api_key_url=provider.effective_api_key_url(),
                    default_model=provider.default_model,
                    default_base_url=provider.effective_default_base_url,
                    model_docs_url=(
                        default_endpoint.model_docs_url
                        if default_endpoint
                        else provider.effective_model_docs_url()
                    ),
                    docker_hint="",
                    **{
                        f"default_{field.config_suffix}": field.default_value
                        for field in provider.extra_fields
                    },
                )
                self.assertNotIn("{default_model}", rendered)
                self.assertNotIn("{default_base_url}", rendered)

    def test_primary_provider_tips_use_consistent_structure(self):
        """English setup tips all show the API Key, Base URL and model name."""
        i18n_dir = Path(__file__).parent.parent.parent / "webui" / "i18n"
        for language in ("en",):
            translations = json.loads(
                (i18n_dir / f"{language}.json").read_text(encoding="utf-8")
            )["Translation"]
            for provider in LLM_PROVIDER_REGISTRY:
                tips = translations[provider.tips_key]
                self.assertTrue(tips.startswith("##### "), provider.provider_id)
                self.assertIn("**API Key**", tips, provider.provider_id)
                self.assertIn("**Base Url**", tips, provider.provider_id)
                self.assertIn("**Model Name**", tips, provider.provider_id)

        en_kimi_tips = json.loads((i18n_dir / "en.json").read_text(encoding="utf-8"))[
            "Translation"
        ]["llm_provider_tips.moonshot"]
        self.assertIn("[Kimi Open Platform]({api_key_url})", en_kimi_tips)

    def test_required_api_key_providers_have_clickable_entry_points(self):
        """Key-based providers must offer a uniform sign-up link, not just text in the WebUI."""
        i18n_dir = Path(__file__).parent.parent.parent / "webui" / "i18n"
        locale_translations = {
            locale_file.stem: json.loads(locale_file.read_text(encoding="utf-8"))[
                "Translation"
            ]
            for locale_file in i18n_dir.glob("*.json")
        }

        for provider in LLM_PROVIDER_REGISTRY:
            if provider.requires_api_key:
                api_key_url = provider.effective_api_key_url()
                self.assertTrue(api_key_url, provider.provider_id)
                self.assertTrue(
                    api_key_url.startswith("https://"),
                    provider.provider_id,
                )
                for language, translations in locale_translations.items():
                    tips_template = translations.get(provider.tips_key, "")
                    if not tips_template:
                        continue
                    default_endpoint = provider.default_service_endpoint
                    tips = tips_template.format(
                        api_key_url=api_key_url,
                        default_model=provider.default_model,
                        default_base_url=provider.effective_default_base_url,
                        model_docs_url=(
                            default_endpoint.model_docs_url
                            if default_endpoint
                            else provider.effective_model_docs_url()
                        ),
                        docker_hint="",
                        **{
                            f"default_{field.config_suffix}": field.default_value
                            for field in provider.extra_fields
                        },
                    )
                    api_key_line = next(
                        line for line in tips.splitlines() if "**API Key**" in line
                    )
                    self.assertIn("](", api_key_line, provider.provider_id)
                    self.assertIn(
                        f"]({api_key_url})",
                        api_key_line,
                        f"{language}: {provider.provider_id}",
                    )

    def test_service_endpoint_registry_references_valid_stable_ids(self):
        """Service regions link by a unique, stable ID, never by URL or display text."""
        for provider in LLM_PROVIDER_REGISTRY:
            endpoint_ids = [
                endpoint.endpoint_id for endpoint in provider.service_endpoints
            ]
            self.assertEqual(
                len(endpoint_ids),
                len(set(endpoint_ids)),
                provider.provider_id,
            )
            if not endpoint_ids:
                self.assertFalse(provider.default_service_endpoint_id)
                self.assertFalse(provider.international_service_endpoint_id)
                continue

            self.assertIn(provider.default_service_endpoint_id, endpoint_ids)
            if provider.international_service_endpoint_id:
                self.assertIn(provider.international_service_endpoint_id, endpoint_ids)

    def test_kimi_service_endpoint_selection_preserves_existing_configs(self):
        """
        An existing Kimi config must not be silently switched to another account
        system when the UI language changes.
        """
        provider = get_llm_provider("moonshot")

        china = provider.select_service_endpoint(
            "",
            has_api_key=True,
            prefer_international=True,
        )
        global_endpoint = provider.select_service_endpoint(
            "https://api.moonshot.ai/v1/",
            has_api_key=True,
            prefer_international=False,
        )

        self.assertEqual(china.endpoint_id, "china")
        self.assertEqual(global_endpoint.endpoint_id, "global")
        self.assertIsNone(
            provider.select_service_endpoint(
                "https://gateway.example.com/v1",
                has_api_key=True,
                prefer_international=True,
            )
        )

    def test_kimi_fresh_config_uses_interface_region(self):
        """New configs suggest a site by UI language, but the user still picks it in the WebUI."""
        provider = get_llm_provider("moonshot")

        china = provider.select_service_endpoint(
            "",
            has_api_key=False,
            prefer_international=False,
        )
        global_endpoint = provider.select_service_endpoint(
            "",
            has_api_key=False,
            prefer_international=True,
        )

        self.assertEqual(china.base_url, "https://api.moonshot.cn/v1")
        self.assertEqual(global_endpoint.base_url, "https://api.moonshot.ai/v1")
        self.assertIn("platform.kimi.ai", global_endpoint.api_key_url)

    def test_kimi_endpoint_selection_does_not_depend_on_marketing_url(self):
        """Updating the promo parameters must not change the international-site choice."""
        provider = get_llm_provider("moonshot")
        global_endpoint = replace(
            provider.international_service_endpoint,
            api_key_url="https://platform.kimi.ai/?new-tracking=1",
        )
        updated_provider = replace(
            provider,
            service_endpoints=tuple(
                global_endpoint if endpoint.endpoint_id == "global" else endpoint
                for endpoint in provider.service_endpoints
            ),
        )

        selected = updated_provider.select_service_endpoint(
            "",
            has_api_key=False,
            prefer_international=True,
        )

        self.assertEqual(selected.endpoint_id, "global")
        self.assertEqual(selected.api_key_url, global_endpoint.api_key_url)

    def test_example_config_does_not_duplicate_registry_defaults(self):
        """The example config keeps only overrides; the registry alone owns default models/URLs."""
        config_path = Path(__file__).parent.parent.parent / "config.example.toml"
        app_config = tomllib.loads(config_path.read_text(encoding="utf-8"))["app"]

        for provider in LLM_PROVIDER_REGISTRY:
            if provider.default_model:
                self.assertEqual(
                    app_config.get(provider.config_key("model_name"), ""),
                    "",
                    provider.provider_id,
                )
            if provider.effective_default_base_url:
                self.assertEqual(
                    app_config.get(provider.config_key("base_url"), ""),
                    "",
                    provider.provider_id,
                )
            for field in provider.extra_fields:
                if field.default_value:
                    self.assertEqual(
                        app_config.get(provider.config_key(field.config_suffix), ""),
                        "",
                        provider.provider_id,
                    )

    def test_removed_ernie_provider_is_unsupported(self):
        """With ERNIE removed, legacy config gets a clear error and no old OAuth request."""
        config.app["llm_provider"] = "ernie"

        with patch.object(llm, "OpenAI") as openai_client:
            result = llm._generate_response("test")

        openai_client.assert_not_called()
        self.assertIn("unsupported llm provider", result)

    def test_pollinations_requires_api_key_before_request(self):
        """The new unified API requires auth; without a key, no anonymous request is sent."""
        config.app.update(
            {
                "llm_provider": "pollinations",
                "pollinations_api_key": "",
                "pollinations_base_url": "",
                "pollinations_model_name": "",
            }
        )

        with patch.object(llm, "OpenAI") as openai_client:
            result = llm._generate_response("test")

        openai_client.assert_not_called()
        self.assertIn("api_key is not set", result)

    def test_pollinations_uses_unified_openai_compatible_api(self):
        """Legacy URLs and model names migrate and go through the unified Chat Completions API."""
        config.app.update(
            {
                "llm_provider": "pollinations",
                "pollinations_api_key": "pollinations-test-key",
                "pollinations_base_url": "https://text.pollinations.ai/openai/",
                "pollinations_model_name": "default",
            }
        )

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\npollinations")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="pollinations-test-key",
            base_url="https://gen.pollinations.ai/v1",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "openai-fast",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\npollinations")

    def test_gemini_uses_google_genai_client(self):
        """The Gemini adapter sends generation requests through the new SDK's unified Client."""
        config.app.update(
            {
                "llm_provider": "gemini",
                "gemini_api_key": "gemini-test-key",
                "gemini_base_url": "",
                "gemini_model_name": "gemini-test-model",
            }
        )
        captured = {}

        class FakeModels:
            def generate_content(self, **kwargs):
                captured.update(kwargs)
                return types.SimpleNamespace(text="hello\ngemini")

        class FakeClient:
            def __init__(self, **kwargs):
                captured["client_kwargs"] = kwargs
                self.models = FakeModels()

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                captured["closed"] = True

        with patch("google.genai.Client", FakeClient):
            result = llm._generate_response("Say hello")

        self.assertEqual(result, "hello\ngemini")
        self.assertEqual(
            captured["client_kwargs"],
            {"api_key": "gemini-test-key", "http_options": None},
        )
        self.assertEqual(captured["model"], "gemini-test-model")
        self.assertEqual(captured["contents"], "Say hello")
        self.assertEqual(captured["config"].max_output_tokens, 2048)
        self.assertTrue(captured["closed"])

    def test_cloudflare_requires_account_id_before_request(self):
        """Cloudflare without an Account ID fails locally instead of sending an invalid request."""
        config.app.update(
            {
                "llm_provider": "cloudflare",
                "cloudflare_api_key": "test-token",
                "cloudflare_account_id": "",
                "cloudflare_model_name": "",
            }
        )

        with patch.object(llm, "OpenAI") as openai_client:
            result = llm._generate_response("test")

        openai_client.assert_not_called()
        self.assertIn("account_id is not set", result)

    def test_cloudflare_uses_ai_gateway_openai_endpoint(self):
        """The Cloudflare provider must use AI Gateway, no longer the Workers AI API."""
        config.app.update(
            {
                "llm_provider": "cloudflare",
                "cloudflare_api_key": "cloudflare-token",
                "cloudflare_account_id": "account-123",
                "cloudflare_gateway_id": "",
                "cloudflare_model_name": "",
            }
        )

        fake_response = types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(content="gateway\nresponse")
                )
            ]
        )

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                return fake_response

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="cloudflare-token",
            base_url=(
                "https://api.cloudflare.com/client/v4/accounts/account-123/ai/v1"
            ),
            default_headers={"cf-aig-gateway-id": "default"},
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "openai/gpt-4.1-mini",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "gateway\nresponse")

    def _use_litellm_provider(self, model_name="openai/gpt-4o-mini"):
        config.app["llm_provider"] = "litellm"
        config.app["litellm_model_name"] = model_name

    def test_litellm_provider_returns_normalized_text(self):
        """
        Verify that the LiteLLM provider's main path doesn't depend on a real network
        or a private API key.

        A fake module is injected into `sys.modules` to override the dynamically
        imported `litellm.completion()` directly, so the test reliably covers the
        litellm branch in `_generate_response()`.
        """
        self._use_litellm_provider()

        fake_litellm = types.SimpleNamespace()

        def _completion(**kwargs):
            self.assertEqual(kwargs["model"], "openai/gpt-4o-mini")
            self.assertEqual(
                kwargs["messages"], [{"role": "user", "content": "Say hello"}]
            )
            self.assertTrue(kwargs["drop_params"])
            message = types.SimpleNamespace(content="hello\nworld")
            choice = types.SimpleNamespace(message=message)
            return types.SimpleNamespace(choices=[choice])

        fake_litellm.completion = _completion

        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = llm._generate_response("Say hello")

        self.assertEqual(result, "hello\nworld")

    def test_litellm_provider_uses_registry_default_model(self):
        self._use_litellm_provider(model_name="")

        fake_litellm = types.SimpleNamespace()

        def _completion(**kwargs):
            self.assertEqual(kwargs["model"], "openai/gpt-4o-mini")
            message = types.SimpleNamespace(content="default model")
            choice = types.SimpleNamespace(message=message)
            return types.SimpleNamespace(choices=[choice])

        fake_litellm.completion = _completion

        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = llm._generate_response("test")

        self.assertEqual(result, "default model")

    def test_litellm_provider_handles_empty_response(self):
        self._use_litellm_provider()

        fake_litellm = types.SimpleNamespace(
            completion=lambda **kwargs: types.SimpleNamespace(choices=[])
        )

        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = llm._generate_response("test")

        self.assertIn("Error:", result)
        self.assertIn("returned empty response", result)

    def test_litellm_provider_handles_empty_message(self):
        """
        Some OpenAI-compatible gateways return HTTP 200 with `choices[0].message` set
        to None when content filtering or a safety block kicks in. This must return
        a diagnosable error instead of raising AttributeError.
        """
        self._use_litellm_provider()

        fake_litellm = types.SimpleNamespace(
            completion=lambda **kwargs: types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=None)]
            )
        )

        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            result = llm._generate_response("test")

        self.assertIn("Error:", result)
        self.assertIn("returned empty message", result)

    def test_sanitize_error_message_redacts_url_credentials_and_query_tokens(self):
        message = (
            "request failed for "
            "https://myuser:mypassword@proxy.example.com/v1/chat"
            "?api_key=secret-key&token=secret-token&safe=value"
        )

        result = llm._sanitize_error_message(message)

        self.assertIn("https://***:***@proxy.example.com", result)
        self.assertIn("api_key=***", result)
        self.assertIn("token=***", result)
        self.assertIn("safe=value", result)
        self.assertNotIn("myuser", result)
        self.assertNotIn("mypassword", result)
        self.assertNotIn("secret-key", result)
        self.assertNotIn("secret-token", result)

    def test_sanitize_error_message_redacts_token_only_url_userinfo(self):
        # Gateways commonly accept the API token as the URL username with no
        # password, e.g. https://<token>@gateway/v1.
        message = (
            "Connection error to https://sk-live-SECRET@gw.example.com/v1/chat; "
            "see https://gw.example.com/status?page=1 or ops@example.com"
        )

        result = llm._sanitize_error_message(message)

        self.assertIn("https://***:***@gw.example.com/v1/chat", result)
        self.assertNotIn("sk-live-SECRET", result)
        self.assertIn("https://gw.example.com/status?page=1", result)
        self.assertIn("ops@example.com", result)

    def test_openai_provider_error_redacts_embedded_base_url_credentials(self):
        """
        A custom OpenAI-compatible base_url may contain a proxy gateway's user:pass.
        SDK errors often echo the URL in the exception message, so this verifies the
        final `Error:` text returned to the WebUI/API doesn't leak those credentials.
        """
        config.app["llm_provider"] = "groq"
        config.app["groq_api_key"] = "groq-key"
        config.app["groq_model_name"] = "openai/gpt-oss-120b"
        config.app["groq_base_url"] = (
            "https://myuser:mypassword@proxy.example.com/openai/v1"
        )

        class FakeCompletions:
            def create(self, **kwargs):
                raise RuntimeError(
                    "connection failed: "
                    "https://myuser:mypassword@proxy.example.com/openai/v1"
                    "?access_token=secret-token"
                )

        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=FakeCompletions())
        )

        with patch.object(llm, "OpenAI", return_value=fake_client):
            result = llm._generate_response("test")

        self.assertIn("Error:", result)
        self.assertIn("https://***:***@proxy.example.com", result)
        self.assertIn("access_token=***", result)
        self.assertNotIn("myuser", result)
        self.assertNotIn("mypassword", result)
        self.assertNotIn("secret-token", result)

    def test_openai_provider_still_uses_existing_path(self):
        config.app["llm_provider"] = "openai"
        config.app["openai_api_key"] = ""
        config.app["openai_base_url"] = "https://api.openai.com/v1"
        config.app["openai_model_name"] = "gpt-4o-mini"

        result = llm._generate_response("test")

        self.assertIn("Error:", result)
        self.assertIn("api_key is not set", result)
        self.assertNotIn("litellm", result.lower())

    def _use_qwen_provider(self):
        config.app["llm_provider"] = "qwen"
        config.app["qwen_api_key"] = "qwen-key"
        config.app["qwen_model_name"] = "qwen-max"

    def _patch_dashscope_generation(self, response):
        class FakeGenerationResponse(dict):
            """dict de resposta que também aceita atributos como status_code."""

        fake_response = FakeGenerationResponse(response)
        fake_response.status_code = response.get("status_code", 200)
        fake_dashscope = types.SimpleNamespace(
            api_key="",
            Generation=types.SimpleNamespace(call=lambda **kwargs: fake_response),
        )
        fake_dashscope_response = types.SimpleNamespace(
            GenerationResponse=FakeGenerationResponse
        )

        return patch.dict(
            sys.modules,
            {
                "dashscope": fake_dashscope,
                "dashscope.api_entities": types.SimpleNamespace(),
                "dashscope.api_entities.dashscope_response": fake_dashscope_response,
            },
        )

    def test_qwen_provider_reads_chat_choices_content(self):
        """
        DashScope chat mode puts the text in `output.choices[0].message.content`.
        This covers the `output.text is None` case reported in issue #966 so that
        `'NoneType' object has no attribute 'replace'` doesn't happen again.
        """
        self._use_qwen_provider()
        response = {
            "output": {
                "text": None,
                "choices": [{"message": {"content": "Hello\nworld"}}],
            }
        }

        with self._patch_dashscope_generation(response):
            result = llm._generate_response("Say hello")

        self.assertEqual(result, "Hello\nworld")

    def test_qwen_provider_falls_back_to_output_text(self):
        """Keep the compatibility path for the legacy DashScope completion response shape."""
        self._use_qwen_provider()
        response = {"output": {"text": "Legacy format\nresponse"}}

        with self._patch_dashscope_generation(response):
            result = llm._generate_response("Say hello")

        self.assertEqual(result, "Legacy format\nresponse")

    def test_qwen_provider_reports_empty_text(self):
        """An empty Qwen response returns a diagnosable error, not a low-level AttributeError."""
        self._use_qwen_provider()
        response = {
            "output": {"text": None, "choices": [{"message": {"content": None}}]}
        }

        with self._patch_dashscope_generation(response):
            result = llm._generate_response("Say hello")

        self.assertIn("Error:", result)
        self.assertIn("returned empty text content", result)
        self.assertNotIn("NoneType", result)

    def test_qwen_provider_reports_empty_choices(self):
        """A Qwen chat response with empty choices returns a clear error."""
        self._use_qwen_provider()
        response = {"output": {"text": None, "choices": []}}

        with self._patch_dashscope_generation(response):
            result = llm._generate_response("Say hello")

        self.assertIn("Error:", result)
        self.assertIn("returned empty choices", result)
        self.assertNotIn("NoneType", result)

    def test_qwen_concurrent_snapshots_keep_their_own_api_keys(self):
        class FakeGenerationResponse(dict):
            status_code = 200

        barrier = Barrier(2, timeout=5)
        calls = {}
        fake_dashscope = types.SimpleNamespace(api_key="unrelated-global-key")

        def call(**kwargs):
            barrier.wait()
            prompt = kwargs["messages"][0]["content"]
            calls[prompt] = kwargs.get("api_key")
            return FakeGenerationResponse({"output": {"text": prompt}})

        fake_dashscope.Generation = types.SimpleNamespace(call=call)
        modules = {
            "dashscope": fake_dashscope,
            "dashscope.api_entities": types.SimpleNamespace(),
            "dashscope.api_entities.dashscope_response": types.SimpleNamespace(
                GenerationResponse=FakeGenerationResponse
            ),
        }
        with patch.dict(sys.modules, modules), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(
                llm._generate_response,
                "first prompt",
                {"llm_provider": "qwen", "qwen_api_key": "first-key"},
            )
            second = pool.submit(
                llm._generate_response,
                "second prompt",
                {"llm_provider": "qwen", "qwen_api_key": "second-key"},
            )
            self.assertEqual(first.result(), "first prompt")
            self.assertEqual(second.result(), "second prompt")

        self.assertEqual(
            calls, {"first prompt": "first-key", "second prompt": "second-key"}
        )
        self.assertEqual(fake_dashscope.api_key, "unrelated-global-key")

    def test_apimart_provider_uses_unwrapped_openai_compatible_endpoint(self):
        """
        The APIMart docs show both `/api/v1` and `/v1` entry points. The sample
        responses of the former carry an outer code/data wrapper, so the OpenAI SDK
        can't read choices from the top level. The LLM provider must use the
        standard `/v1` URL to reuse the existing response parsing pipeline.
        """
        config.app["llm_provider"] = "apimart"
        config.app["apimart_api_key"] = "apimart-key"
        config.app["apimart_base_url"] = ""
        config.app["apimart_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\napimart")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="apimart-key",
            base_url="https://api.apimart.ai/v1",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "gpt-5.6-terra",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\napimart")

    def test_aihubmix_provider_uses_openai_compatible_client(self):
        """
        AIHubMix is an OpenAI-compatible gateway. A fake OpenAI client verifies that
        the dedicated provider uses the default URL and model from the registry, so
        a real network or private API key can't make the test flaky.
        """
        config.app["llm_provider"] = "aihubmix"
        config.app["aihubmix_api_key"] = "aihubmix-key"
        config.app["aihubmix_base_url"] = ""
        config.app["aihubmix_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\naihubmix")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="aihubmix-key",
            base_url="https://aihubmix.com/v1",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "gpt-5.4-mini",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\naihubmix")

    def test_aimlapi_provider_uses_openai_compatible_client(self):
        config.app["llm_provider"] = "aimlapi"
        config.app["aimlapi_api_key"] = "aimlapi-key"
        config.app["aimlapi_base_url"] = ""
        config.app["aimlapi_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\naimlapi")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="aimlapi-key",
            base_url="https://api.aimlapi.com/v1",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "openai/gpt-5-5",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\naimlapi")

    def test_evolink_provider_uses_openai_compatible_client(self):
        """
        EvoLink exposes OpenAI-compatible Chat Completions at direct.evolink.ai.
        The provider should keep its own default endpoint and model instead of
        requiring users to overload the generic OpenAI settings.
        """
        config.app["llm_provider"] = "evolink"
        config.app["evolink_api_key"] = "evolink-key"
        config.app["evolink_base_url"] = ""
        config.app["evolink_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\nevolink")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="evolink-key",
            base_url="https://direct.evolink.ai/v1",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "gpt-5.5",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nevolink")

    def test_iflytek_provider_uses_openai_compatible_client(self):
        """
        iFlytek Astron MaaS serves Spark over OpenAI-compatible Chat Completions.
        Pay-as-you-go is the default; a Token Plan base URL saved by the user
        must be used as-is because keys from one plan do not work on the other.
        """
        config.app["llm_provider"] = "iflytek"
        config.app["iflytek_api_key"] = "iflytek-key"
        config.app["iflytek_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\niflytek")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        for configured_base_url, expected_base_url in (
            ("", "https://maas-api.cn-huabei-1.xf-yun.com/v2"),
            (
                "https://maas-token-api.cn-huabei-1.xf-yun.com/v2",
                "https://maas-token-api.cn-huabei-1.xf-yun.com/v2",
            ),
        ):
            with self.subTest(base_url=configured_base_url):
                config.app["iflytek_base_url"] = configured_base_url
                fake_completions = FakeCompletions()
                fake_client = types.SimpleNamespace(
                    chat=types.SimpleNamespace(completions=fake_completions)
                )

                with (
                    patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
                    patch.object(llm, "ChatCompletion", types.SimpleNamespace),
                ):
                    result = llm._generate_response("Say hello")

                openai_client.assert_called_once_with(
                    api_key="iflytek-key",
                    base_url=expected_base_url,
                )
                self.assertEqual(
                    fake_completions.kwargs,
                    {
                        "model": "spark-x2.5",
                        "messages": [{"role": "user", "content": "Say hello"}],
                    },
                )
                self.assertEqual(result, "hello\niflytek")
    def test_openrouter_provider_uses_openai_compatible_client(self):
        """
        OpenRouter exposes OpenAI-compatible Chat Completions through one
        unified endpoint. The default model stays on a currently free text model
        suitable for script and keyword generation.
        """
        config.app["llm_provider"] = "openrouter"
        config.app["openrouter_api_key"] = "openrouter-key"
        config.app["openrouter_base_url"] = ""
        config.app["openrouter_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\nopenrouter")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="openrouter-key",
            base_url="https://openrouter.ai/api/v1",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "minimax/minimax-m3:free",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nopenrouter")

    def test_api_route_provider_uses_openai_compatible_client(self):
        """
        API Route exposes OpenAI-compatible Chat Completions through one
        unified endpoint with intelligent routing and high availability.
        """
        config.app["llm_provider"] = "api_route"
        config.app["api_route_api_key"] = "api-route-key"
        config.app["api_route_base_url"] = ""
        config.app["api_route_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\napi_route")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="api-route-key",
            base_url="https://www.api-route.com/v1",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "gpt-5.4-mini",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\napi_route")

    def test_volcengine_provider_uses_openai_compatible_client(self):
        """
        VolcEngine Ark exposes OpenAI-compatible Chat Completions.
        A fake OpenAI client covers the provider's default URL and default model, so
        a real network or private API key can't make the test flaky.
        """
        config.app["llm_provider"] = "volcengine"
        config.app["volcengine_api_key"] = "volcengine-key"
        config.app["volcengine_base_url"] = ""
        config.app["volcengine_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\nvolcengine")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="volcengine-key",
            base_url="https://ark.cn-beijing.volces.com/api/v3",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "doubao-seed-2-1-turbo-260628",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nvolcengine")

    def test_grok_provider_still_uses_existing_path(self):
        config.app["llm_provider"] = "grok"
        config.app["grok_api_key"] = ""
        config.app["grok_base_url"] = "https://api.x.ai/v1"
        config.app["grok_model_name"] = "grok-4.3"

        result = llm._generate_response("test")

        self.assertIn("Error:", result)
        self.assertIn("api_key is not set", result)
        self.assertNotIn("litellm", result.lower())

    def test_groq_provider_requires_api_key(self):
        config.app["llm_provider"] = "groq"
        config.app["groq_api_key"] = ""
        config.app["groq_base_url"] = "https://api.groq.com/openai/v1"
        config.app["groq_model_name"] = "openai/gpt-oss-120b"

        result = llm._generate_response("test")

        self.assertIn("Error:", result)
        self.assertIn("api_key is not set", result)
        self.assertNotIn("litellm", result.lower())

    def test_groq_provider_uses_default_base_url(self):
        config.app["llm_provider"] = "groq"
        config.app["groq_api_key"] = "groq-test-key"
        config.app["groq_base_url"] = ""
        config.app["groq_model_name"] = "openai/gpt-oss-120b"

        fake_response = types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(content="hello\ngroq")
                )
            ]
        )
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **kwargs: fake_response)
            )
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="groq-test-key",
            base_url="https://api.groq.com/openai/v1",
        )
        self.assertEqual(result, "hello\ngroq")

    def _use_ollama_provider(self, base_url=""):
        config.app["llm_provider"] = "ollama"
        config.app["ollama_api_key"] = ""
        config.app["ollama_base_url"] = base_url
        config.app["ollama_model_name"] = "llama3"

    def _call_ollama_generate_response(self):
        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\nollama")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        return openai_client, fake_completions, result

    def test_ollama_default_base_url_uses_localhost_outside_container(self):
        """
        On a regular local run, Ollama still defaults to localhost so existing users
        aren't affected.
        """
        self._use_ollama_provider()

        with patch.object(config, "is_running_in_container", return_value=False):
            openai_client, fake_completions, result = (
                self._call_ollama_generate_response()
            )

        self.assertEqual(
            openai_client.call_args.kwargs,
            {"api_key": "ollama", "base_url": "http://localhost:11434/v1"},
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "llama3",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nollama")

    def test_ollama_default_base_url_uses_host_gateway_inside_container(self):
        """
        Inside a container, localhost points to the container itself, so the default
        becomes host.docker.internal to let Docker Desktop users reach Ollama on the
        host machine.
        """
        self._use_ollama_provider()

        with (
            patch.object(config, "is_running_in_container", return_value=True),
            patch.object(config, "_can_resolve_hostname", return_value=True),
        ):
            openai_client, fake_completions, result = (
                self._call_ollama_generate_response()
            )

        self.assertEqual(
            openai_client.call_args.kwargs,
            {"api_key": "ollama", "base_url": "http://host.docker.internal:11434/v1"},
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "llama3",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nollama")

    def test_ollama_default_base_url_falls_back_to_container_gateway(self):
        """
        Native Linux Docker can't always resolve host.docker.internal. Falling back
        to the container's default gateway is more reliable than returning a
        hostname that can't be resolved.
        """
        self._use_ollama_provider()

        with (
            patch.object(config, "is_running_in_container", return_value=True),
            patch.object(config, "_can_resolve_hostname", return_value=False),
            patch.object(
                config, "get_container_default_gateway_ip", return_value="172.17.0.1"
            ),
        ):
            openai_client, fake_completions, result = (
                self._call_ollama_generate_response()
            )

        self.assertEqual(
            openai_client.call_args.kwargs,
            {"api_key": "ollama", "base_url": "http://172.17.0.1:11434/v1"},
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "llama3",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nollama")

    def test_ollama_explicit_base_url_takes_precedence(self):
        """
        A user-configured ollama_base_url wins and is unaffected by container detection.
        """
        self._use_ollama_provider(base_url="http://ollama:11434/v1")

        with patch.object(config, "is_running_in_container", return_value=True):
            openai_client, fake_completions, result = (
                self._call_ollama_generate_response()
            )

        self.assertEqual(
            openai_client.call_args.kwargs,
            {"api_key": "ollama", "base_url": "http://ollama:11434/v1"},
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "llama3",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nollama")

    def test_mimo_provider_uses_openai_compatible_client(self):
        """
        The official MiMo API is compatible with the OpenAI Chat Completions protocol.
        A fake OpenAI client verifies that the provider uses MiMo's own config and
        default base_url, without a real network or private API key.
        """
        config.app["llm_provider"] = "mimo"
        config.app["mimo_api_key"] = "mimo-key"
        config.app["mimo_base_url"] = ""
        config.app["mimo_model_name"] = ""

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\nmimo")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "OpenAI", return_value=fake_client) as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        openai_client.assert_called_once_with(
            api_key="mimo-key",
            base_url="https://api.xiaomimimo.com/v1",
        )
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "mimo-v2.5-pro",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nmimo")

    def test_azure_provider_uses_azure_client_directly(self):
        """
        The AzureOpenAI client handles Azure OpenAI auth, the endpoint and the
        api-version. This test covers issue #892: the azure branch must call the
        client AzureOpenAI creates directly instead of falling through to the generic
        OpenAI-compatible branch, which would lose the Azure-specific request config.
        """
        config.app["llm_provider"] = "azure"
        config.app["azure_api_key"] = "azure-key"
        config.app["azure_base_url"] = "https://example.openai.azure.com"
        config.app["azure_model_name"] = "gpt-4o-mini"
        config.app["azure_api_version"] = "2024-02-15-preview"

        class FakeCompletions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = types.SimpleNamespace(content="hello\nazure")
                choice = types.SimpleNamespace(message=message)
                return types.SimpleNamespace(choices=[choice])

        fake_completions = FakeCompletions()
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=fake_completions)
        )

        with (
            patch.object(llm, "AzureOpenAI", return_value=fake_client) as azure_client,
            patch.object(llm, "OpenAI") as openai_client,
            patch.object(llm, "ChatCompletion", types.SimpleNamespace),
        ):
            result = llm._generate_response("Say hello")

        azure_client.assert_called_once_with(
            api_key="azure-key",
            api_version="2024-02-15-preview",
            azure_endpoint="https://example.openai.azure.com",
        )
        openai_client.assert_not_called()
        self.assertEqual(
            fake_completions.kwargs,
            {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(result, "hello\nazure")

    def test_unsupported_provider_returns_clear_error(self):
        config.app["llm_provider"] = "g" + "4f"

        result = llm._generate_response("test")

        self.assertIn("Error:", result)
        self.assertIn("unsupported llm provider", result)


class TestSubscriptionTimeout(unittest.TestCase):
    """Timeout parsing shared by the OpenAI Codex / ChatGPT subscription providers."""

    def test_timeout_accepts_numeric_and_string_values(self):
        """In TOML, 300 is an int and "300" is a str; both forms must be supported."""
        self.assertEqual(llm.coerce_subscription_timeout(300), 300.0)
        self.assertEqual(llm.coerce_subscription_timeout(300.5), 300.5)
        self.assertEqual(llm.coerce_subscription_timeout("300"), 300.0)
        self.assertEqual(llm.coerce_subscription_timeout("  300  "), 300.0)
        self.assertEqual(
            llm.coerce_subscription_timeout(""), llm.SUBSCRIPTION_DEFAULT_TIMEOUT
        )
        self.assertEqual(
            llm.coerce_subscription_timeout(None), llm.SUBSCRIPTION_DEFAULT_TIMEOUT
        )

    def test_timeout_rejects_non_finite_and_invalid_values(self):
        """nan / inf would block a request forever, so reject them at config time."""
        for invalid in (
            float("nan"),
            float("inf"),
            float("-inf"),
            "nan",
            "inf",
            "-inf",
            0,
            -5,
            "abc",
            True,
            [300],
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    llm.coerce_subscription_timeout(invalid)

    def test_error_names_the_configuration_key(self):
        with self.assertRaisesRegex(ValueError, "openai_codex_timeout"):
            llm.coerce_subscription_timeout("soon", "openai_codex_timeout")

    def test_field_default_applies_only_to_empty_values(self):
        """Registry defaults apply only when unset; valid falsy values go to validation as-is."""
        self.assertEqual(llm._resolve_provider_field_value(None, "300"), "300")
        self.assertEqual(llm._resolve_provider_field_value("", "300"), "300")
        self.assertEqual(llm._resolve_provider_field_value("   ", "300"), "300")
        self.assertEqual(llm._resolve_provider_field_value(0, "300"), 0)
        self.assertEqual(llm._resolve_provider_field_value(False, "300"), False)
        self.assertEqual(llm._resolve_provider_field_value("60", "300"), "60")


class TestRuntimeEnvironmentDetection(unittest.TestCase):
    def test_container_detection_ignores_plain_linux_cgroup_file(self):
        """
        Plain Linux also has /proc/1/cgroup, so the file existing is not enough to
        conclude it's a container.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            cgroup_path = Path(tmp_dir) / "cgroup"
            cgroup_path.write_text("0::/init.scope\n", encoding="utf-8")

            self.assertFalse(
                config.is_running_in_container(
                    dockerenv_path=str(Path(tmp_dir) / "missing-dockerenv"),
                    containerenv_path=str(Path(tmp_dir) / "missing-containerenv"),
                    cgroup_path=str(cgroup_path),
                )
            )

    def test_container_detection_accepts_dockerenv_marker(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            dockerenv_path = Path(tmp_dir) / ".dockerenv"
            dockerenv_path.write_text("", encoding="utf-8")

            self.assertTrue(
                config.is_running_in_container(
                    dockerenv_path=str(dockerenv_path),
                    containerenv_path=str(Path(tmp_dir) / "missing-containerenv"),
                    cgroup_path=str(Path(tmp_dir) / "missing-cgroup"),
                )
            )

    def test_container_detection_accepts_cgroup_container_marker(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cgroup_path = Path(tmp_dir) / "cgroup"
            cgroup_path.write_text(
                "0::/system.slice/docker-abcdef.scope\n",
                encoding="utf-8",
            )

            self.assertTrue(
                config.is_running_in_container(
                    dockerenv_path=str(Path(tmp_dir) / "missing-dockerenv"),
                    containerenv_path=str(Path(tmp_dir) / "missing-containerenv"),
                    cgroup_path=str(cgroup_path),
                )
            )

    def test_container_gateway_ip_decodes_default_route(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            route_path = Path(tmp_dir) / "route"
            route_path.write_text(
                "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
                "eth0\t00000000\t010011AC\t0003\t0\t0\t0\t00000000\t0\t0\t0\n",
                encoding="utf-8",
            )

            self.assertEqual(
                config.get_container_default_gateway_ip(str(route_path)),
                "172.17.0.1",
            )

    def test_container_gateway_ip_ignores_missing_default_route(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            route_path = Path(tmp_dir) / "route"
            route_path.write_text(
                "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
                "eth0\t0011AC0A\t00000000\t0001\t0\t0\t0\t00FFFFFF\t0\t0\t0\n",
                encoding="utf-8",
            )

            self.assertEqual(
                config.get_container_default_gateway_ip(str(route_path)), ""
            )


class TestSocialMetadata(unittest.TestCase):
    """Generation of generic short-video publishing metadata."""

    def test_build_prompt_auto_language_uses_source_language(self):
        """
        With the default language "auto", the prompt must not lock in a country or
        language; the model should follow the language of the video subject and
        script, which widens what the API can be used for.
        """
        prompt = llm.build_social_metadata_prompt(
            video_subject="दिल्ली एक दिन में",
            video_script="आज हम दिल्ली का क्लासिक रास्ता जल्दी देखेंगे।",
            language="auto",
            platform="tiktok",
        )

        self.assertIn("TikTok", prompt)
        self.assertIn("Use the same language as the video subject and script", prompt)
        self.assertIn("दिल्ली एक दिन में", prompt)
        self.assertIn("array of exactly 5 strings", prompt)

    def test_build_prompt_accepts_explicit_language(self):
        prompt = llm.build_social_metadata_prompt(
            video_subject="Coffee tips",
            language="en-US",
            platform="youtube_shorts",
        )

        self.assertIn("YouTube Shorts", prompt)
        self.assertIn('Write "title" and "caption" in this language: en-US', prompt)
        self.assertIn("array of exactly 3 strings", prompt)

    def test_unknown_platform_falls_back_to_tiktok(self):
        prompt = llm.build_social_metadata_prompt(
            video_subject="x",
            platform="unsupported-platform",
        )

        self.assertIn("TikTok", prompt)

    def test_normalize_hashtags_from_string_dedupes_and_clamps(self):
        tags = llm._normalize_hashtags("#fyp fyp, trending #Trending viral", count=2)

        self.assertEqual(tags, ["#fyp", "#trending"])

    def test_normalize_hashtags_from_string_splits_separators(self):
        tags = llm._normalize_hashtags("#travel, #खाना; #daily #tokyo#gourmet", count=5)

        self.assertEqual(tags, ["#travel", "#खाना", "#daily", "#tokyo", "#gourmet"])

    def test_normalize_hashtags_from_list_keeps_unicode_letters(self):
        tags = llm._normalize_hashtags(
            ["मुंबई यात्रा", "#việt nam", "  ", "@bad!chars"], count=5
        )

        self.assertEqual(tags, ["#मुंबईयात्रा", "#việtnam", "#badchars"])

    def test_normalize_hashtags_keeps_combining_marks(self):
        tags = llm._normalize_hashtags(["#भारत", "#বাংলা", "#தமிழ்", "#ท่องเที่ยว"], count=5)

        self.assertEqual(tags, ["#भारत", "#বাংলা", "#தமிழ்", "#ท่องเที่ยว"])

    def test_parse_social_metadata_recovers_embedded_json(self):
        raw = 'Sure: {"title":"T","caption":"C","hashtags":["#x"]} thanks'
        result = llm._parse_social_metadata(raw, "tiktok")

        self.assertEqual(result["title"], "T")
        self.assertEqual(result["caption"], "C")
        self.assertEqual(result["hashtags"], ["#x"])

    def test_parse_social_metadata_requires_title_or_caption(self):
        with self.assertRaises(ValueError):
            llm._parse_social_metadata('{"hashtags":["#x"]}', "tiktok")

    def test_generate_social_metadata_uses_llm_response(self):
        payload = (
            '{"title":"दिल्ली एक दिन में","caption":"यह रास्ता सेव करें, अगली बार सीधे निकलें!",'
            '"hashtags":["#दिल्ली","#यात्रा","#shorts"]}'
        )
        with patch.object(llm, "_generate_response", return_value=payload):
            result = llm.generate_social_metadata(
                video_subject="दिल्ली एक दिन में",
                video_script="आज हम दिल्ली का क्लासिक रास्ता जल्दी देखेंगे।",
                language="hi-IN",
                platform="tiktok",
            )

        self.assertEqual(result["title"], "दिल्ली एक दिन में")
        self.assertEqual(result["caption"], "यह रास्ता सेव करें, अगली बार सीधे निकलें!")
        self.assertEqual(result["hashtags"], ["#दिल्ली", "#यात्रा", "#shorts"])

    def test_generate_social_metadata_falls_back_to_generic_hashtags(self):
        with patch.object(
            llm, "_generate_response", return_value="Error: api_key is not set"
        ):
            result = llm.generate_social_metadata(
                video_subject="Coffee tips",
                video_script="Save these three coffee tips.",
                platform="instagram_reels",
            )

        self.assertEqual(result["title"], "Coffee tips")
        self.assertEqual(result["caption"], "Save these three coffee tips.")
        self.assertEqual(len(result["hashtags"]), 8)
        self.assertEqual(result["hashtags"][0], "#shorts")

    def test_request_model_defaults_to_auto_language_tiktok(self):
        body = VideoSocialMetadataRequest(video_subject="Test")

        self.assertEqual(body.language, "auto")
        self.assertEqual(body.platform, "tiktok")

    def test_request_model_rejects_oversized_social_metadata_fields(self):
        """
        The external API must not accept unbounded script and language parameters,
        which would directly inflate LLM token cost. The schema layer rejects them
        first, and the service layer guards internal calls as a fallback.
        """
        with self.assertRaises(ValidationError):
            VideoSocialMetadataRequest(video_subject="x" * 501)

        with self.assertRaises(ValidationError):
            VideoSocialMetadataRequest(video_subject="x", video_script="x" * 8001)

        with self.assertRaises(ValidationError):
            VideoSocialMetadataRequest(video_subject="x", language="x" * 65)

    def test_build_prompt_clamps_direct_service_inputs(self):
        prompt = llm.build_social_metadata_prompt(
            video_subject="x" * 600,
            video_script="y" * 9000,
            language="en",
        )

        self.assertIn("x" * llm.MAX_SOCIAL_SUBJECT_LENGTH, prompt)
        self.assertNotIn("x" * (llm.MAX_SOCIAL_SUBJECT_LENGTH + 1), prompt)
        self.assertIn("y" * llm.MAX_SOCIAL_SCRIPT_LENGTH, prompt)
        self.assertNotIn("y" * (llm.MAX_SOCIAL_SCRIPT_LENGTH + 1), prompt)

    def test_social_metadata_endpoint_response_shape(self):
        from fastapi.testclient import TestClient

        from app.asgi import app

        request_body = {
            "video_subject": "Tokyo coffee shops",
            "video_script": "Three quiet coffee shops for your next Tokyo morning.",
            "language": "en",
            "platform": "youtube_shorts",
        }
        llm_response = (
            '{"title":"3 Quiet Tokyo Coffee Shops",'
            '"caption":"Save these spots for your next Tokyo morning.",'
            '"hashtags":["#Tokyo","#Coffee","#Shorts"]}'
        )

        with patch.object(llm, "_generate_response", return_value=llm_response):
            response = TestClient(app).post(
                "/api/v1/social-metadata",
                json=request_body,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": 200,
                "message": "success",
                "data": {
                    "title": "3 Quiet Tokyo Coffee Shops",
                    "caption": "Save these spots for your next Tokyo morning.",
                    "hashtags": ["#Tokyo", "#Coffee", "#Shorts"],
                },
            },
        )


class TestRetryWarningBoundary(unittest.TestCase):
    """'trying again' must not be logged on the last retry attempt."""

    def _trying_again_count(self, mock_logger: object, fragment: str) -> int:
        return sum(
            1 for call in mock_logger.warning.call_args_list if fragment in str(call)
        )

    def test_generate_script_no_spurious_warning_on_last_attempt(self):
        with (
            patch.object(
                llm,
                "_generate_response",
                side_effect=RuntimeError("provider unavailable"),
            ),
            patch.object(llm, "logger") as mock_logger,
        ):
            llm.generate_script(video_subject="test subject")

        count = self._trying_again_count(mock_logger, "trying again")
        self.assertEqual(
            count,
            llm._max_retries - 1,
            "Warning must not fire on the final attempt — no further retry will occur",
        )

    def test_generate_terms_no_spurious_warning_on_last_attempt(self):
        with (
            patch.object(
                llm,
                "_generate_response",
                side_effect=RuntimeError("provider unavailable"),
            ),
            patch.object(llm, "logger") as mock_logger,
        ):
            llm.generate_terms(
                video_subject="test subject",
                video_script="some script text",
            )

        count = self._trying_again_count(mock_logger, "trying again")
        self.assertEqual(
            count,
            llm._max_retries - 1,
            "Warning must not fire on the final attempt — no further retry will occur",
        )


if __name__ == "__main__":
    unittest.main()
