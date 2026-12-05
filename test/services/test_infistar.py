"""Verify Infistar's real SDK requests, default settings, and custom overrides."""

import json
from unittest.mock import patch

import httpx
from openai import OpenAI
import pytest

from app.config import config
from app.services import llm


@pytest.mark.parametrize(
    "base_url,model,expected_url,expected_model",
    [
        ("", "", "https://infistar.cc/v1/chat/completions", "gpt-6-luna"),
        (
            "https://gateway.example.com/v1",
            "custom-model",
            "https://gateway.example.com/v1/chat/completions",
            "custom-model",
        ),
    ],
)
def test_infistar_chat_completion_request(
    base_url, model, expected_url, expected_model
):
    """Encode and decode through the real OpenAI SDK instead of only checking the
    call arguments of a mocked client."""
    received = []

    def respond(request):
        received.append(request)
        return httpx.Response(
            200,
            json={
                "id": "infistar-test",
                "object": "chat.completion",
                "created": 0,
                "model": expected_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Test succeeded"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    def make_client(**kwargs):
        return OpenAI(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        )

    app_config = dict(
        config.app,
        llm_provider="infistar",
        infistar_api_key="test-infistar-key",
        infistar_base_url=base_url,
        infistar_model_name=model,
    )
    with (
        patch.object(config, "app", app_config),
        patch.object(llm, "OpenAI", make_client),
    ):
        assert llm._generate_response("Generate a video script") == "Test succeeded"

    assert len(received) == 1
    request = received[0]
    assert str(request.url) == expected_url
    assert request.headers["Authorization"] == "Bearer test-infistar-key"
    assert json.loads(request.content) == {
        "model": expected_model,
        "messages": [{"role": "user", "content": "Generate a video script"}],
    }


def test_infistar_missing_key_does_not_send_request():
    """After selecting the new provider, its own key must be used; credentials of
    other services must never be reused by accident."""
    app_config = dict(
        config.app,
        llm_provider="infistar",
        infistar_api_key="",
        openai_api_key="other-key",
    )
    with patch.object(config, "app", app_config), patch.object(llm, "OpenAI") as client:
        assert "infistar: api_key is not set" in llm._generate_response("test")
    client.assert_not_called()
