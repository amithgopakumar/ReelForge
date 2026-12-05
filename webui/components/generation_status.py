"""Progress, logs and results of the current generation task."""

import mimetypes
import os
import time
import webbrowser
from collections.abc import Mapping
from uuid import UUID

import streamlit as st
from loguru import logger

from app.config import config
from app.models import const
from app.services import webui_task
from app.services import state as sm
from app.utils import utils

from webui.components.common import tr
from webui.components.task_manager import (
    _build_video_download_name,
    _current_generation_task_id,
    _normalize_task_state,
    _remove_active_generation_task,
)


def open_task_folder(task_id):
    try:
        # task_id should always be a server-generated UUID. Validate the format
        # first, so an unexpected value can't reach locations outside the task
        # directory through path joining, and so opening the folder later can't
        # trigger the platform shell's interpretation of special characters.
        normalized_task_id = str(UUID(str(task_id)))
        tasks_root = os.path.abspath(utils.task_dir())
        path = os.path.abspath(os.path.join(tasks_root, normalized_task_id))

        # Even after the UUID check passes, confirm again that the final path is
        # still inside the task root, so a future change to where task_id comes from
        # can't introduce a path traversal risk.
        if not path.startswith(tasks_root + os.sep):
            logger.warning(f"invalid task folder path: {path}")
            return

        if os.path.isdir(path):
            webbrowser.open(f"file://{path}")
    except Exception as e:
        logger.exception(f"failed to open task folder: task_id={task_id}, error={e}")


def _render_generation_logs(task_id):
    """
    Render a snapshot of the background task log, without accessing Streamlit
    session state from the worker thread.
    """
    if config.ui.get("hide_log", False):
        return

    log_records = webui_task.get_task_logs(task_id)
    if not log_records:
        return

    st.code("\n".join(log_records))


def _generation_is_busy(task_id):
    if not task_id:
        return False
    if webui_task.is_generation_active(task_id):
        return True
    try:
        task = sm.state.get_task(task_id)
    except Exception:
        # If the query fails, an "unknown" state must not be treated as finished,
        # which would allow a duplicate submission.
        return True
    return _normalize_task_state((task or {}).get("state")) == const.TASK_STATE_PROCESSING


def _render_generation_activity(task):
    activity = task.get("generation_activity") or {}
    phase = activity.get("phase", "")
    labels = {
        "queued": "Generation Waiting In Queue",
        "preparing": "Generation Preparing",
        "script": "Generation Writing Script",
        "terms": "Generation Preparing Terms",
        "audio": "Generation Preparing Audio",
        "subtitle": "Generation Preparing Subtitles",
        "materials": "Generation Preparing Materials",
        "submitting": "Generation Submitting",
        "checking": "Generation Checking",
        "remote_queued": "Generation Remote Queued",
        "generating": "Generation Remote Running",
        "generated": "Generation Remote Completed",
        "downloading": "Generation Downloading",
        "verifying": "Generation Verifying",
        "rendering": "Generation Rendering",
    }
    st.info(tr(labels.get(phase, "Generating Video")))
    now = time.time()
    started = (task.get("generation_submitted_at") or task.get("generation_started_at")
               or activity.get("started_at") or now)
    elapsed = max(0, int(now - float(started)))
    st.caption(tr("Generation Elapsed").format(time=f"{elapsed // 60:02d}:{elapsed % 60:02d}"))
    if phase in {"submitting", "remote_queued", "generating", "checking"}:
        st.caption(tr("Generation Long Wait Hint"))
        if activity.get("retrying"):
            st.warning(tr("Generation Poll Retry Hint"))
        if activity.get("confirmed_at"):
            age = max(0, int(now - float(activity["confirmed_at"])))
            st.caption(tr("Generation Last Checked").format(seconds=age))
    if phase == "downloading" and activity.get("downloaded_bytes"):
        downloaded = activity["downloaded_bytes"] / (1024 * 1024)
        st.caption(tr("Generation Downloaded").format(size=f"{downloaded:.1f}"))
    if activity.get("remote_id"):
        st.caption(tr("Generation Remote Task").format(task_id=activity["remote_id"]))


def _render_youtube_package(task_id, package):
    """Thumbnail, title, description (with chapters) and tags of a YouTube video."""
    from app.services import youtube as youtube_service

    with st.container(border=True, key=f"youtube_package_{task_id}"):
        st.write(tr("YouTube Upload Kit"))
        thumbnails = [path for path in package.get("thumbnails") or [] if os.path.isfile(path)]
        if thumbnails:
            st.image(thumbnails[0], caption=tr("Thumbnail"), use_container_width=True)
        st.caption(tr("YouTube Title"))
        st.code(package.get("title", ""), language=None, wrap_lines=True)
        st.caption(tr("YouTube Description"))
        st.code(package.get("description", ""), language=None, wrap_lines=True)
        tags = package.get("tags") or []
        if tags:
            st.caption(tr("YouTube Tags"))
            st.code(", ".join(tags), language=None, wrap_lines=True)
        chapters = package.get("chapters") or []
        if not chapters:
            st.caption(tr("YouTube Chapters Unavailable"))
        cols = st.columns(2)
        if thumbnails:
            with open(thumbnails[0], "rb") as thumbnail_file:
                cols[0].download_button(
                    tr("Download Thumbnail"),
                    data=thumbnail_file.read(),
                    file_name=os.path.basename(thumbnails[0]),
                    mime="image/jpeg",
                    key=f"download_youtube_thumbnail_{task_id}",
                    icon=":material/image:",
                    on_click="ignore",
                    use_container_width=True,
                )
        package_file = package.get("package_file")
        if package_file and os.path.isfile(package_file):
            with open(package_file, "rb") as package_handle:
                cols[1].download_button(
                    tr("Download YouTube Details"),
                    data=package_handle.read(),
                    file_name=youtube_service.PACKAGE_FILE,
                    mime="application/json",
                    key=f"download_youtube_package_{task_id}",
                    icon=":material/description:",
                    on_click="ignore",
                    use_container_width=True,
                )


def _render_generation_task_snapshot(task_id, task):
    """Render progress, the failure reason or the final video from the state store."""
    if not task:
        st.info(tr("Generating Video"))
        _render_generation_logs(task_id)
        return

    state = _normalize_task_state(task.get("state"))
    progress = max(0, min(100, int(task.get("progress", 0) or 0)))
    if state == const.TASK_STATE_PROCESSING:
        _render_generation_activity(task)
        st.progress(
            progress,
            text=f"{tr('Task Progress')}: {progress}%",
        )
        _render_generation_logs(task_id)
        return

    video_files = task.get("videos") or []
    if state == const.TASK_STATE_FAILED:
        error = str(task.get("error") or "").strip()
        error_key = task.get("error_key")
        error_params = task.get("error_params") or {}
        if (
            isinstance(error_key, str)
            and error_key.startswith("codex.")
            and isinstance(error_params, Mapping)
        ):
            error = tr(error_key).format(**error_params)
        elif (
            isinstance(error_key, str)
            and error_key.startswith("aigei.")
            and isinstance(error_params, Mapping)
        ):
            error = tr(error_key)
            if request_id := error_params.get("request_id"):
                error += f" ({tr('Aigei Request ID')} {request_id})"
        message = tr("Video Generation Failed")
        st.error(f"{message}: {error}" if error else message)
        activity = task.get("generation_activity") or {}
        if activity.get("remote_id"):
            st.warning(tr("Generation Existing Task Hint").format(task_id=activity["remote_id"]))
        if not video_files:
            _render_generation_logs(task_id)
            return
    elif state != const.TASK_STATE_COMPLETE or not video_files:
        st.error(tr("Video Generation Failed"))
        _render_generation_logs(task_id)
        return

    if state == const.TASK_STATE_COMPLETE:
        st.success(tr("Video Generation Completed"))
    for warning in task.get("warnings") or []:
        if isinstance(warning, Mapping) and warning.get("code") == "batch_materials_reused":
            st.warning(
                tr("Batch Material Reuse Warning").format(
                    index=warning.get("video_index", ""), count=warning.get("count", 0)
                )
            )
        elif isinstance(warning, Mapping) and warning.get("code") == "sonilo_bgm_failed":
            st.warning(
                tr("Sonilo BGM Fallback Warning").format(
                    index=warning.get("video_index", "")
                )
            )
        elif (
            isinstance(warning, Mapping)
            and warning.get("code") == "elevenlabs_bgm_failed"
        ):
            st.warning(
                tr("ElevenLabs BGM Fallback Warning").format(
                    index=warning.get("video_index", "")
                )
            )
        else:
            st.warning(str(warning))

    available_videos = [
        (index, url)
        for index, url in enumerate(video_files)
        if os.path.isfile(url)
    ]
    for index, url in enumerate(video_files):
        if os.path.isfile(url):
            continue
        logger.warning(
            f"generated video is unavailable: "
            f"task_id={task_id}, video_file={url}"
        )

    try:
        if not available_videos:
            st.warning(tr("Generated Video Files Unavailable"))
        else:
            player_cols = st.columns(len(available_videos) * 2 + 1)
            for player_index, (video_index, url) in enumerate(available_videos):
                with player_cols[player_index * 2 + 1]:
                    st.video(url)
                    download_label = tr("Download Video")
                    if len(video_files) > 1:
                        download_label = f"{download_label} {video_index + 1}"
                    download_name = _build_video_download_name(
                        task.get("video_subject"),
                        video_index + 1,
                        len(video_files),
                    )
                    with open(url, "rb") as video_file:
                        st.download_button(
                            download_label,
                            data=video_file,
                            file_name=download_name,
                            mime=mimetypes.guess_type(url)[0] or "video/mp4",
                            key=f"download_generated_video_{task_id}_{video_index}",
                            icon=":material/download:",
                            on_click="ignore",
                            use_container_width=True,
                        )
    except Exception as exc:
        logger.exception(
            f"failed to render generated video preview: task_id={task_id}, "
            f"video_files={video_files}, error={exc}"
        )

    youtube_package = task.get("youtube")
    if isinstance(youtube_package, dict):
        try:
            _render_youtube_package(task_id, youtube_package)
        except Exception as exc:
            logger.exception(f"failed to render YouTube package: task_id={task_id}, error={exc}")

    _render_generation_logs(task_id)
    if (
        state == const.TASK_STATE_COMPLETE
        and st.session_state.get("handled_generation_task_id") != task_id
    ):
        # The Fragment may render the same finished task repeatedly. Whether or not
        # auto-opening the folder is enabled, handle the completion event only once
        # per task, so the file manager doesn't pop up or log entries aren't written
        # repeatedly.
        st.session_state["handled_generation_task_id"] = task_id
        if config.ui.get("open_task_folder_on_completion", True):
            open_task_folder(task_id)
        logger.info(f"{tr('Video Generation Completed')}: task_id={task_id}")


@st.fragment(run_every=webui_task.TASK_LOG_REFRESH_INTERVAL_SECONDS)
def _render_running_generation_task(task_id):
    """
    Poll only while the task is running; afterwards switch back to a static result
    and stop the unnecessary timed refresh.
    """
    try:
        task = sm.state.get_task(task_id)
    except Exception as exc:
        logger.exception(
            f"failed to query WebUI generation task: task_id={task_id}, error={exc}"
        )
        st.warning(tr("Generation Status Unavailable"))
        return

    if not task and not webui_task.is_generation_active(task_id):
        st.warning(tr("Generation Task Unavailable"))
        return
    state = _normalize_task_state((task or {}).get("state"))
    if state in {const.TASK_STATE_COMPLETE, const.TASK_STATE_FAILED}:
        _remove_active_generation_task(task_id)
        # The full page script no longer contains slow generation logic, so it can
        # safely rerun and render the result statically. This way the browser doesn't
        # keep a Fragment polling every two seconds forever after the task ends.
        st.rerun(scope="app")

    _render_generation_task_snapshot(task_id, task)
    if not webui_task.is_generation_active(task_id):
        # The persisted state may belong to a process from before a restart or to
        # another service process, so we can't claim the remote task has stopped.
        # Only allow untracking it on this page; don't cancel the task or rewrite its
        # real state.
        st.warning(tr("Generation Untracked Worker Hint"))
        if st.button(tr("Stop Tracking Generation"), key=f"stop_tracking_generation_{task_id}"):
            _remove_active_generation_task(task_id)
            st.session_state["current_generation_task_id"] = ""
            st.query_params.pop("generation_task", None)
            st.rerun(scope="app")


def _render_current_generation_task():
    """
    Restore the queryable UI of this page's most recently submitted task below the
    generate button.
    """
    task_id = _current_generation_task_id()
    if not task_id:
        return

    try:
        task = sm.state.get_task(task_id)
    except Exception as exc:
        logger.exception(
            f"failed to query current WebUI task: task_id={task_id}, error={exc}"
        )
        # Register the Fragment even if the first read fails, so it continues
        # automatically once the state backend recovers.
        _render_running_generation_task(task_id)
        return

    if not task and not webui_task.is_generation_active(task_id):
        st.warning(tr("Generation Task Unavailable"))
        return
    state = _normalize_task_state((task or {}).get("state"))
    if state in {const.TASK_STATE_COMPLETE, const.TASK_STATE_FAILED}:
        _remove_active_generation_task(task_id)
        _render_generation_task_snapshot(task_id, task)
        return

    _render_running_generation_task(task_id)
