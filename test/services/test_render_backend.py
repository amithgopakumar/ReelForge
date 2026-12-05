"""The default render backend must forward parameters unchanged and keep the
semantics of progress, material stats, and the BGM result."""

import inspect

import pytest

from app.models.schema import (
    VideoAspect,
    VideoConcatMode,
    VideoFitMode,
    VideoParams,
    VideoTransitionMode,
)
from app.services import render_backend, video


def test_local_backend_forwards_every_combine_argument(monkeypatch):
    calls = []

    def fake_combine(**kwargs):
        calls.append(kwargs)
        return "combined.mp4"

    monkeypatch.setattr(video, "combine_videos", fake_combine)

    def progress(value):
        return None

    source_usage = {"a.mp4": 1}
    source_groups = {"a.mp4": "pexels"}
    used_video_paths = ["a.mp4"]

    result = render_backend.LocalMoviePyBackend().combine_videos(
        combined_video_path="out.mp4",
        video_paths=["a.mp4"],
        audio_file="voice.mp3",
        video_aspect=VideoAspect.landscape,
        video_concat_mode=VideoConcatMode.sequential,
        video_transition_mode=VideoTransitionMode.fade_in,
        max_clip_duration=3,
        threads=4,
        clip_speed=1.5,
        video_fit_mode=VideoFitMode.contain,
        source_usage=source_usage,
        source_groups=source_groups,
        used_video_paths=used_video_paths,
        progress_callback=progress,
    )

    assert result == "combined.mp4"
    # Parameters are neither dropped nor changed, so the caller can keep owning the
    # batch material stats and the progress callback.
    assert calls == [{
        "combined_video_path": "out.mp4",
        "video_paths": ["a.mp4"],
        "audio_file": "voice.mp3",
        "video_aspect": VideoAspect.landscape,
        "video_concat_mode": VideoConcatMode.sequential,
        "video_transition_mode": VideoTransitionMode.fade_in,
        "max_clip_duration": 3,
        "threads": 4,
        "clip_speed": 1.5,
        "video_fit_mode": VideoFitMode.contain,
        "source_usage": source_usage,
        "source_groups": source_groups,
        "used_video_paths": used_video_paths,
        "progress_callback": progress,
    }]


def test_local_backend_keeps_bgm_result_and_forwards_override(monkeypatch):
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return False

    monkeypatch.setattr(video, "generate_video", fake_generate)
    params = VideoParams(video_subject="test")

    result = render_backend.LocalMoviePyBackend().generate_video(
        video_path="combined.mp4",
        audio_path="voice.mp3",
        subtitle_path="subtitle.srt",
        output_file="final.mp4",
        params=params,
        bgm_file_override="music.mp3",
    )

    assert result is False
    assert captured["params"] is params
    assert captured["bgm_file_override"] == "music.mp3"
    assert captured["output_file"] == "final.mp4"


def _call_shape(function):
    parameters = list(inspect.signature(function).parameters.values())
    if parameters and parameters[0].name == "self":
        parameters = parameters[1:]
    return [
        (parameter.name, parameter.kind, parameter.default)
        for parameter in parameters
    ]


@pytest.mark.parametrize("name", ["combine_videos", "generate_video"])
def test_protocol_signatures_match_the_video_module(name):
    # The interface must follow the video module, so a remote backend does not miss
    # parameters added later.
    assert _call_shape(getattr(render_backend.RenderBackend, name)) == _call_shape(
        getattr(video, name)
    )


def test_local_backend_does_not_invent_omitted_options(monkeypatch):
    calls = []

    def fake_combine(**kwargs):
        calls.append(kwargs)
        return "combined.mp4"

    monkeypatch.setattr(video, "combine_videos", fake_combine)
    render_backend.LocalMoviePyBackend().combine_videos(
        combined_video_path="out.mp4",
        video_paths=["a.mp4"],
        audio_file="voice.mp3",
    )

    # With batch allocation off, task.py does not pass source_usage; forwarding must
    # not invent this key.
    assert calls == [{
        "combined_video_path": "out.mp4",
        "video_paths": ["a.mp4"],
        "audio_file": "voice.mp3",
    }]
