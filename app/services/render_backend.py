"""Video render backend interface.

Task orchestration interacts with the render implementation only through the two
methods here. The current default implementation calls the MoviePy code in
`app.services.video` directly and behaves exactly as before this change; backend
discovery, per-request selection and third-party implementations are left for
later changes.
"""

from typing import Callable, Protocol

from app.models.schema import (
    VideoAspect,
    VideoConcatMode,
    VideoFitMode,
    VideoParams,
    VideoTransitionMode,
)
from app.services import video


class RenderBackend(Protocol):
    """Render entry points that `task.py` depends on.

    Implementations must preserve the progress callback, batch material statistics
    and BGM result semantics: `combine_videos` reports clip processing progress via
    `progress_callback` and writes to the `source_usage` / `used_video_paths` passed
    in by the caller; the return value of `generate_video` only indicates whether
    BGM mixing succeeded.
    """

    def combine_videos(
        self,
        combined_video_path: str,
        video_paths: list[str],
        audio_file: str,
        video_aspect: VideoAspect = VideoAspect.portrait,
        video_concat_mode: VideoConcatMode = VideoConcatMode.random,
        video_transition_mode: VideoTransitionMode = None,
        max_clip_duration: int = 5,
        threads: int = 2,
        clip_speed: float = 1.0,
        video_fit_mode: VideoFitMode = VideoFitMode.cover,
        source_usage: dict[str, int] | None = None,
        source_groups: dict[str, str] | None = None,
        used_video_paths: list[str] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> str: ...

    def generate_video(
        self,
        video_path: str,
        audio_path: str,
        subtitle_path: str,
        output_file: str,
        params: VideoParams,
        bgm_file_override: str | None = None,
    ) -> bool: ...


class LocalMoviePyBackend:
    """Default implementation: delegate unchanged to the existing MoviePy renderers.

    This is deliberately a pure pass-through: optional arguments the caller didn't
    pass are not filled with defaults before reaching `video`, so the argument
    combinations are exactly the same as before this change.
    """

    def combine_videos(self, *args, **kwargs) -> str:
        return video.combine_videos(*args, **kwargs)

    def generate_video(self, *args, **kwargs) -> bool:
        return video.generate_video(*args, **kwargs)
