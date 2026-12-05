"""YouTube video mode: long sectioned scripts, chapters, metadata, thumbnails and UI."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

import cli
from app.config import config
from app.controllers.v1 import llm as llm_controller
from app.models.schema import VideoFormat, VideoParams, VideoScriptRequest
from app.services import llm, state as sm, task as tm, version_checker
from app.services import youtube
from app.utils import utils

WEBUI_MAIN = Path(__file__).resolve().parents[2] / "webui" / "Main.py"


def _fake_llm(outline=("The Hook", "How It Works", "Real Examples", "What Is Next")):
    calls = []

    def respond(prompt, app_config=None, **_kwargs):
        calls.append(prompt)
        if "YouTube Video Planner" in prompt:
            return "```json\n" + json.dumps(list(outline)) + "\n```"
        if "YouTube SEO Writer" in prompt:
            return json.dumps(
                {"title": "How AI Works", "description": "A clear guide.",
                 "tags": ["ai", "#tech", "AI", "learning"]}
            )
        number = sum("write only section" in call for call in calls)
        return f"Section {number} first paragraph.\n\nSection {number} second paragraph."

    return respond, calls


# ------------------------------------------------------------------ scripts


def test_long_script_is_written_section_by_section_from_an_outline():
    respond, calls = _fake_llm()
    with patch.object(llm, "_generate_response", side_effect=respond):
        script, sections = llm.generate_long_script("How AI works", "en-US", target_minutes=4)

    assert [s["title"] for s in sections] == ["The Hook", "How It Works", "Real Examples", "What Is Next"]
    assert script == "\n\n".join(s["text"] for s in sections)
    section_prompts = [c for c in calls if "write only section" in c]
    assert len(section_prompts) == 4
    # Each section sees the outline, its word budget and the previous section.
    assert "1. The Hook" in section_prompts[1]
    assert f"about {4 * llm.NARRATION_WORDS_PER_MINUTE // 4} words" in section_prompts[1]
    assert "Section 1 second paragraph." in section_prompts[1]
    assert "- language: en-US" in section_prompts[0]


@pytest.mark.parametrize("minutes,expected", [(2, 3), (5, 5), (15, 15), (40, 15)])
def test_section_count_follows_the_target_length(minutes, expected):
    assert llm.youtube_section_count(minutes) == expected


def test_long_script_fails_cleanly_when_the_outline_cannot_be_generated():
    with (
        patch.object(llm, "_generate_response", return_value="Error: provider down"),
        patch.object(llm, "_max_retries", 1),
    ):
        assert llm.generate_long_script("x", target_minutes=3) == ("", [])


def test_user_script_paragraphs_become_titled_sections():
    sections = llm.sections_from_script(
        "Short intro here.\n\nThe second paragraph has quite a few words in it.\n\nEnd."
    )
    assert [s["title"] for s in sections] == [
        "Short intro here", "The second paragraph has quite a...", "End",
    ]


def test_youtube_metadata_is_parsed_cleaned_and_gets_chapters():
    respond, _ = _fake_llm()
    with patch.object(llm, "_generate_response", side_effect=respond):
        meta = llm.generate_youtube_metadata(
            "How AI works", "Script.", chapters_text="0:00 The Hook\n1:00 How It Works"
        )
    assert meta["title"] == "How AI Works"
    assert meta["tags"] == ["ai", "tech", "learning"]
    assert meta["description"].endswith("Chapters:\n0:00 The Hook\n1:00 How It Works")


def test_youtube_metadata_falls_back_when_the_model_fails():
    with (
        patch.object(llm, "_generate_response", return_value="Error: down"),
        patch.object(llm, "_max_retries", 1),
    ):
        meta = llm.generate_youtube_metadata("My Topic", "First sentence. Second one. Third. Fourth.")
    assert meta["title"] == "My Topic"
    assert meta["description"] == "First sentence. Second one. Third."
    assert meta["tags"] == []


# ------------------------------------------------------------------ chapters


def _srt(tmp_path, cues):
    path = tmp_path / "subs.srt"
    blocks = [
        f"{i}\n{start} --> {end}\n{text}\n" for i, (start, end, text) in enumerate(cues, 1)
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")
    return str(path)


SECTIONS = [
    {"title": "The Hook", "text": "AI is everywhere now."},
    {"title": "How It Works", "text": "Here is how it really works under the hood. " * 3},
    {"title": "Real Examples", "text": "Let us look at real examples from offices. " * 3},
    {"title": "What Is Next", "text": "So what comes next for all of us? " * 2},
]


def test_chapters_snap_to_the_subtitle_where_each_section_starts(tmp_path):
    srt = _srt(tmp_path, [
        ("00:00:00,000", "00:00:30,000", "AI is everywhere now."),
        ("00:00:31,500", "00:01:10,000", "Here is how it really works under the hood."),
        ("00:01:12,000", "00:02:00,000", "Let us look at real examples from offices."),
        ("00:02:05,000", "00:03:00,000", "So what comes next for all of us?"),
    ])
    chapters = youtube.compute_chapters(SECTIONS, srt, 180.0)
    assert youtube.format_chapters(chapters) == (
        "0:00 The Hook\n0:32 How It Works\n1:12 Real Examples\n2:05 What Is Next"
    )


def test_chapters_follow_youtube_rules(tmp_path):
    # Fewer than three sections: YouTube would not show chapters at all.
    assert youtube.compute_chapters(SECTIONS[:2], "", 180.0) == []
    # A very short video folds sections that would be under 10 seconds.
    assert youtube.compute_chapters(SECTIONS, "", 25.0) == []
    chapters = youtube.compute_chapters(SECTIONS, "", 600.0)
    assert chapters[0]["start"] == 0
    starts = [c["start"] for c in chapters]
    assert all(b - a >= youtube.MIN_CHAPTER_SECONDS for a, b in zip(starts, starts[1:]))
    assert 600 - starts[-1] >= youtube.MIN_CHAPTER_SECONDS


def test_timestamps_switch_to_hours_for_long_videos():
    assert youtube.format_timestamp(65) == "1:05"
    assert youtube.format_timestamp(3725) == "1:02:05"


def test_package_files_are_written(tmp_path):
    path = youtube.write_package(
        str(tmp_path),
        {"title": "T", "description": "D", "tags": ["a"]},
        [{"start": 0, "title": "Intro"}],
        [str(tmp_path / "thumbnail-1.jpg")],
    )
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data == {
        "title": "T", "description": "D", "tags": ["a"],
        "chapters": [{"start": 0, "title": "Intro"}], "thumbnails": ["thumbnail-1.jpg"],
    }
    assert (tmp_path / youtube.DESCRIPTION_FILE).read_text(encoding="utf-8") == "D\n"


# ------------------------------------------------------------------ thumbnail


@pytest.fixture(scope="module")
def sample_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("yt") / "final-1.mp4"
    subprocess.run(
        [utils.get_ffmpeg_binary(), "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=1920x1080:rate=25:duration=3", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return str(path)


@pytest.mark.parametrize("title", [
    "How Artificial Intelligence Is Changing the Way We Work",
    "कृत्रिम बुद्धि हमारे काम करने का तरीका कैसे बदल रही है",
])
@pytest.mark.filterwarnings("error::khatt.UnsupportedCharacterWarning")
def test_thumbnail_is_a_1280x720_jpeg_with_the_title(sample_video, tmp_path, title):
    out = youtube.make_thumbnail(sample_video, title, str(tmp_path / "thumb.jpg"))
    assert out
    image = Image.open(out)
    assert image.format == "JPEG" and image.size == youtube.THUMBNAIL_SIZE


def test_thumbnail_failure_is_reported_not_raised(tmp_path):
    with patch.object(youtube, "_grab_frame", side_effect=RuntimeError("boom")):
        assert youtube.make_thumbnail("missing.mp4", "T", str(tmp_path / "t.jpg")) is None


# ------------------------------------------------------------------ pipeline


def _params(**overrides):
    values = dict(video_subject="AI", video_format="youtube", target_duration_minutes=4)
    values.update(overrides)
    return VideoParams(**values)


def test_schema_bounds_and_defaults():
    assert VideoParams(video_subject="x").video_format == VideoFormat.short
    assert VideoParams(video_subject="x").target_duration_minutes == 5
    for bad in (1, 16):
        with pytest.raises(ValidationError):
            VideoParams(video_subject="x", target_duration_minutes=bad)


def test_pipeline_writes_a_long_script_for_youtube_videos():
    with patch.object(llm, "generate_long_script", return_value=("A\n\nB", [{"title": "1", "text": "A"}])) as long:
        script, sections = tm.generate_script_and_sections("t", _params())
    long.assert_called_once()
    assert long.call_args.kwargs["target_minutes"] == 4
    assert script == "A\n\nB" and sections == [{"title": "1", "text": "A"}]


def test_pipeline_keeps_outline_titles_only_for_an_unchanged_script():
    sections = [{"title": "Intro", "text": "One."}, {"title": "Body", "text": "Two."}]
    script, kept = tm.generate_script_and_sections(
        "t", _params(video_script="One.\n\nTwo.", script_sections=sections)
    )
    assert kept == sections
    _, rebuilt = tm.generate_script_and_sections(
        "t", _params(video_script="One edited.\n\nTwo.", script_sections=sections)
    )
    assert [s["title"] for s in rebuilt] == ["One edited", "Two"]


def test_short_videos_keep_the_single_script_path():
    with patch.object(llm, "generate_script", return_value="Short.") as short:
        assert tm.generate_script_and_sections("t", _params(video_format="short")) == ("Short.", [])
    short.assert_called_once()


def test_youtube_package_is_built_and_failures_never_break_the_task(tmp_path):
    video = tmp_path / "final-1.mp4"
    video.write_bytes(b"x")
    with (
        patch.object(llm, "generate_youtube_metadata", return_value={"title": "T", "description": "D", "tags": []}),
        patch.object(youtube, "compute_chapters", return_value=[{"start": 0, "title": "Intro"}]),
        patch.object(youtube, "make_thumbnail", side_effect=lambda v, t, out: out),
    ):
        package = tm._build_youtube_package("t", _params(), "S", [], "", 100.0, [str(video)])
    assert package["title"] == "T"
    assert package["thumbnails"] == [str(tmp_path / "thumbnail-1.jpg")]
    assert Path(package["package_file"]).is_file()
    with patch.object(youtube, "compute_chapters", side_effect=RuntimeError("boom")):
        assert tm._build_youtube_package("t", _params(), "S", [], "", 100.0, [str(video)]) is None


def test_thumbnail_frame_comes_from_footage_without_subtitles(tmp_path):
    final = tmp_path / "final-1.mp4"
    final.write_bytes(b"x")
    sources = []
    with (
        patch.object(llm, "generate_youtube_metadata", return_value={"title": "T", "description": "D", "tags": []}),
        patch.object(youtube, "compute_chapters", return_value=[]),
        patch.object(youtube, "make_thumbnail", side_effect=lambda v, t, out: sources.append(v) or out),
    ):
        tm._build_youtube_package("t", _params(), "S", [], "", 100.0, [str(final)])
        (tmp_path / "combined-1.mp4").write_bytes(b"x")
        tm._build_youtube_package("t", _params(), "S", [], "", 100.0, [str(final)])
    assert sources == [str(final), str(tmp_path / "combined-1.mp4")]


def test_cross_post_uses_youtube_metadata_for_regular_videos():
    captured = []
    package = {"title": "Long Title", "description": "Desc\n\nChapters:\n0:00 Intro", "tags": ["ai"]}
    with (
        patch.object(tm.llm, "generate_social_metadata", return_value={"title": "S", "caption": "C", "hashtags": []}),
        patch.object(tm.upload_post, "cross_post_video", side_effect=lambda **kw: captured.append(kw) or {"success": True}),
        patch.object(tm, "_patch_cross_post_state", return_value=True),
    ):
        tm._run_cross_post("t", ("v.mp4",), "AI", "S", "en", ("youtube",), "public", False, None, package)
    assert len(captured) == 1
    extra = captured[0]["youtube_extra"]
    assert extra["youtube_title"] == "Long Title"
    assert extra["youtube_description"].endswith("0:00 Intro")
    assert extra["tags"] == ["ai"]


def test_cross_post_without_youtube_metadata_keeps_the_shorts_caption():
    captured = []
    with (
        patch.object(tm.llm, "generate_social_metadata", return_value={"title": "S", "caption": "C", "hashtags": ["#x"]}),
        patch.object(tm.upload_post, "cross_post_video", side_effect=lambda **kw: captured.append(kw) or {"success": True}),
        patch.object(tm, "_patch_cross_post_state", return_value=True),
    ):
        tm._run_cross_post("t", ("v.mp4",), "AI", "S", "en", ("youtube",), "public", False, None)
    assert captured[0]["youtube_extra"]["youtube_description"] == "C"


# ------------------------------------------------------------------ CLI / API


def test_cli_youtube_format_defaults_to_landscape():
    params = cli.build_video_params(cli.parse_args(
        ["--video-subject", "t", "--video-format", "youtube", "--target-minutes", "8"]
    ))
    assert (params.video_format.value, params.target_duration_minutes, params.video_aspect.value) == ("youtube", 8, "16:9")
    params = cli.build_video_params(cli.parse_args(["--video-subject", "t"]))
    assert (params.video_format.value, params.video_aspect.value) == ("short", "9:16")
    with pytest.raises(SystemExit):
        cli.parse_args(["--video-subject", "t", "--target-minutes", "20"])


def test_script_api_returns_sections_for_youtube_videos():
    body = VideoScriptRequest(video_subject="AI", video_format="youtube", target_duration_minutes=6)
    sections = [{"title": "Intro", "text": "A"}]
    with patch.object(llm_controller.llm, "generate_long_script", return_value=("A", sections)) as long:
        response = llm_controller.generate_video_script(SimpleNamespace(), body)
    assert response["data"] == {"video_script": "A", "sections": sections}
    assert long.call_args.kwargs["target_minutes"] == 6


# ------------------------------------------------------------------ WebUI


def _webui_patches(tmp_path, ui):
    return (
        patch.object(config, "app", {"video_source": "pexels", "llm_provider": "openai"}),
        patch.object(config, "ui", ui),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(sm.state, "get_all_tasks", return_value=([], 0)),
        patch.object(
            version_checker, "poll_available_update",
            return_value=version_checker.UpdateCheckSnapshot(complete=True),
        ),
        patch("app.utils.utils.task_dir", return_value=str(tmp_path)),
    )


def _run_webui(tmp_path, ui, state=None):
    patches = _webui_patches(tmp_path, ui)
    for item in patches:
        item.start()
    try:
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.session_state["ui_language"] = "en"
        for key, value in (state or {}).items():
            app.session_state[key] = value
        app.run()
        assert not app.exception, [str(e.value) for e in app.exception]
        return app
    finally:
        for item in patches:
            item.stop()


def test_webui_reel_format_keeps_the_paragraph_slider(tmp_path):
    app = _run_webui(tmp_path, {"language": "en", "voice_mode": "none"})
    keys = [s.key for s in app.slider]
    assert "paragraph_number_input" in keys
    assert "target_duration_minutes_input" not in keys


def test_webui_youtube_format_shows_the_target_length(tmp_path):
    ui = {"language": "en", "voice_mode": "none"}
    app = _run_webui(tmp_path, ui, {"video_format_select_en": "youtube"})
    length = [s for s in app.slider if s.key == "target_duration_minutes_input"]
    assert length and length[0].value == 5
    assert "paragraph_number_input" not in [s.key for s in app.slider]
    assert ui["video_format"] == "youtube"


def test_switching_to_youtube_sets_landscape():
    from webui.components import script_settings

    state = {"video_format_select_en": "youtube", "video_aspect_for_pexels_en": "9:16"}
    ui = {"language": "en", "video_aspect_pexels": "9:16"}
    with (
        patch.object(script_settings.st, "session_state", state),
        patch.object(script_settings, "localized_widget_key", lambda name: f"{name}_en"),
        patch.object(config, "ui", ui),
        patch.object(script_settings, "_set_runtime_config", lambda section, key, value: ui.__setitem__(key, value)),
    ):
        script_settings._on_video_format_change()
    assert state["video_aspect_for_pexels_en"] == "16:9"
    assert ui["video_aspect_pexels"] == "16:9"
