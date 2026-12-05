"""Video material cache statistics and the cache section of the settings dialog."""

import webbrowser
from datetime import datetime
from pathlib import Path

import streamlit as st

from app.services import cache_manager

from webui.components.common import _format_file_size, tr


@st.cache_data(ttl=30, show_spinner=False)
def _get_video_cache_stats_data(max_age_days=None):
    """
    Short-lived cache of directory stats, so ordinary widget interactions in the
    settings dialog don't rescan large numbers of files.

    The cache key includes the cleanup age in days, so switching ranges scans each
    range only once. It is cleared explicitly after a manual refresh or cleanup, and
    the cache of at most 30 seconds doesn't affect the second scan during the actual
    deletion.

    Only a plain dict is cached here, not a VideoCacheStats instance: st.cache_data
    serializes return values with pickle, and pickle stores custom classes by
    reference ("module name + class name") and verifies that the resolved class is
    the same object as the instance's class. When a local source file changes
    (including sporadic events caused by antivirus software or indexers on Windows),
    the Streamlit source watcher clears the watched modules from sys.modules and
    re-imports them. A settings dialog that is still open (Dialog inherits fragment
    behavior, so interactions inside it don't rebuild the page's top-level
    references) still holds the class from the old module, so pickle raises
    PicklingError: it's not the same object as ..., which Streamlit wraps as
    UnserializableReturnValueError (the known bug in Streamlit's official issue
    #14593). A plain dict is serialized by value and holds no class references, so
    it is unaffected by module re-imports.
    """
    stats = cache_manager.get_video_cache_stats(max_age_days=max_age_days)
    # Field names match VideoCacheStats exactly, so _get_video_cache_stats below can
    # unpack them directly. If VideoCacheStats gains or loses fields in the future,
    # this field mapping must be updated accordingly.
    return {
        "file_count": stats.file_count,
        "total_size": stats.total_size,
        "oldest_mtime": stats.oldest_mtime,
        "newest_mtime": stats.newest_mtime,
    }


def _get_video_cache_stats(max_age_days=None) -> cache_manager.VideoCacheStats:
    """
    Rebuild VideoCacheStats from plain data outside the cache boundary, so callers
    keep using attribute access unchanged.
    """

    # Use the currently active cache_manager module for the rebuild. Even if the
    # module was re-imported, this only rebuilds a lightweight dataclass and no
    # longer triggers pickle's class identity check.
    return cache_manager.VideoCacheStats(
        **_get_video_cache_stats_data(max_age_days=max_age_days)
    )


def _render_cache_management_settings(panel):
    """Render stats, preview and safe cleanup of the default online material cache."""
    with panel:
        cleanup_message = st.session_state.pop("video_cache_cleanup_message", None)
        if cleanup_message:
            message_type, message = cleanup_message
            if message_type == "success":
                st.success(message)
            else:
                st.warning(message)

        st.caption(tr("Video Cache Directory"))
        st.code(cache_manager.video_cache_dir(), language="text")

        total_stats = _get_video_cache_stats()
        metric_count, metric_size, metric_oldest = st.columns(3)
        metric_count.metric(tr("Cache File Count"), total_stats.file_count)
        metric_size.metric(
            tr("Cache Total Size"), _format_file_size(total_stats.total_size)
        )
        oldest_text = (
            datetime.fromtimestamp(total_stats.oldest_mtime).strftime("%Y-%m-%d")
            if total_stats.oldest_mtime is not None
            else "-"
        )
        metric_oldest.metric(tr("Oldest Cache Date"), oldest_text)

        st.caption(tr("Video Cache Management Help"))
        cleanup_options = (30, 7, 90, None)
        cleanup_labels = {
            30: tr("Cache Older Than 30 Days"),
            7: tr("Cache Older Than 7 Days"),
            90: tr("Cache Older Than 90 Days"),
            None: tr("All Video Cache"),
        }
        max_age_days = st.selectbox(
            tr("Cache Cleanup Range"),
            options=cleanup_options,
            format_func=lambda value: cleanup_labels[value],
            key="video_cache_cleanup_range",
        )
        cleanup_preview = _get_video_cache_stats(max_age_days=max_age_days)
        st.info(
            tr("Cache Cleanup Preview").format(
                count=cleanup_preview.file_count,
                size=_format_file_size(cleanup_preview.total_size),
            )
        )

        confirm_nonce = st.session_state.get("video_cache_cleanup_confirm_nonce", 0)
        confirmed = st.checkbox(
            tr("Confirm Cache Cleanup"),
            key=f"video_cache_cleanup_confirm_{confirm_nonce}",
        )
        refresh_col, open_col, cleanup_col = st.columns(3)
        if refresh_col.button(
            tr("Refresh Cache Stats"),
            key="refresh_video_cache_stats",
            use_container_width=True,
            icon=":material/refresh:",
        ):
            _get_video_cache_stats_data.clear()
            st.rerun(scope="fragment")

        if open_col.button(
            tr("Open Cache Directory"),
            key="open_video_cache_directory",
            use_container_width=True,
            icon=":material/folder_open:",
        ):
            webbrowser.open(Path(cache_manager.video_cache_dir()).as_uri())

        cleanup_disabled = not confirmed or cleanup_preview.file_count == 0
        if cleanup_col.button(
            tr("Clean Cache Now"),
            key="clean_video_cache_now",
            type="primary",
            disabled=cleanup_disabled,
            use_container_width=True,
            icon=":material/delete_sweep:",
        ):
            result = cache_manager.clean_video_cache(max_age_days=max_age_days)
            message_key = (
                "Cache Cleanup Completed With Failures"
                if result.failed_count
                else "Cache Cleanup Completed"
            )
            st.session_state["video_cache_cleanup_message"] = (
                "warning" if result.failed_count else "success",
                tr(message_key).format(
                    count=result.deleted_count,
                    size=_format_file_size(result.deleted_size),
                    failed=result.failed_count,
                ),
            )
            # Streamlit doesn't allow modifying a same-named session_state entry
            # after the widget is instantiated. Incrementing the nonce makes the next
            # fragment rerun create a new unchecked widget, so the dangerous
            # confirmation state isn't kept after the cleanup completes.
            st.session_state["video_cache_cleanup_confirm_nonce"] = confirm_nonce + 1
            _get_video_cache_stats_data.clear()
            st.rerun(scope="fragment")
