"""When the publish title falls back, use the first sentence of the script
while keeping English numbers, abbreviations and the original metadata."""

import json
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import config
from app.controllers.v1 import llm as llm_controller
from app.services import llm


@pytest.mark.parametrize("failure", ["missing_key", "invalid_json", "exception"])
@pytest.mark.parametrize(
    "subject,script,expected",
    [
        ("", "Hello everyone. Today we talk about credit cards.", "Hello everyone."),
        ("", "पैसे कैसे बचाएं? आज तीन तरीके देखेंगे।", "पैसे कैसे बचाएं?"),
        ("", "Hello everyone. \nToday we talk about credit cards.", "Hello everyone."),
        ("", "Version 2.0 is ready. Learn more.", "Version 2.0 is ready."),
        ("", "No. 1 tip is simple. Save more.", "No. 1 tip is simple."),
        ("", "Mr. Smith arrives today. Bring a coat.", "Mr. Smith arrives today."),
        ("", "Meet at 10:30 a.m. today. Be early.", "Meet at 10:30 a.m. today."),
        ("", "Fig. 3 shows the trend. See the chart.", "Fig. 3 shows the trend."),
        ("", "1. Save a little each week. Start now.", "1. Save a little each week."),
        ("", "U.S. policy changed. Details follow.", "U.S. policy changed."),
        ("", "My score is 42. Next we discuss savings.", "My score is 42."),
        ("", "I chose option A. Next we discuss savings.", "I chose option A."),
        ("", "Ready? Learn more.", "Ready?"),
        ("", "Welcome! Learn more.", "Welcome!"),
        ("", "A script without a final stop", "A script without a final stop"),
        ("", "", ""),
        (" \n ", "Hello everyone. Today we talk about credit cards.", "Hello everyone."),
        (
            "Credit card guide",
            "Hello everyone. Today we talk about credit cards.",
            "Credit card guide",
        ),
    ],
)
def test_social_title_fallback_sentence_boundaries(failure, subject, script, expected):
    if failure == "missing_key":
        # Do not replace the response function, so the real missing-key check and
        # fallback logic run.
        context = patch.object(
            config, "app", {"llm_provider": "openai", "openai_api_key": ""}
        )
    elif failure == "invalid_json":
        context = patch.object(llm, "_generate_response", return_value="not JSON")
    else:
        context = patch.object(
            llm, "_generate_response", side_effect=RuntimeError("provider unavailable")
        )
    with context:
        result = llm.generate_social_metadata(subject, script)

    assert result["title"] == expected
    assert result["caption"] == (script or subject).strip()
    assert result["hashtags"] == ["#shorts", "#viral", "#trending", "#fyp", "#video"]


@pytest.mark.parametrize(
    "platform,limit",
    [("tiktok", 100), ("youtube_shorts", 100), ("instagram_reels", 125), ("facebook_reels", 125)],
)
def test_social_title_fallback_keeps_platform_limits(platform, limit):
    script = "x" * 150 + ". This is the second sentence."
    result = llm._fallback_social_metadata("", script, platform)
    assert result["title"] == "x" * limit
    assert result["caption"] == script


@pytest.mark.parametrize(
    "script,expected",
    [
        ("Hello everyone. Today we talk about credit cards.", "Hello everyone."),
        ("नमस्ते! आज यात्रा की बात करेंगे।", "नमस्ते!"),
    ],
)
def test_social_metadata_api_missing_key_uses_first_sentence(script, expected):
    app = FastAPI()
    app.include_router(llm_controller.router)
    with (
        patch.object(config, "app", {"llm_provider": "openai", "openai_api_key": ""}),
        TestClient(app) as client,
    ):
        response = client.post(
            "/api/v1/social-metadata",
            json={"video_subject": "", "video_script": script},
        )
    assert response.status_code == 200
    assert response.json()["data"]["title"] == expected
    assert response.json()["data"]["caption"] == script


def test_social_metadata_success_preserves_model_title():
    metadata = {
        "title": "Credit cards. A practical guide",
        "caption": "Save these tips.",
        "hashtags": ["#life"],
    }
    with patch.object(llm, "_generate_response", return_value=json.dumps(metadata)):
        result = llm.generate_social_metadata(
            "", "Hello everyone. Today we talk about credit cards."
        )
    assert result == metadata
