import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

# add project root to python path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.utils import utils


class TestCheckFfmpegReady(unittest.TestCase):
    """Cover the four probe outcomes of utils.check_ffmpeg_ready()."""

    def test_returns_true_when_ffmpeg_probe_succeeds(self):
        completed = subprocess.CompletedProcess(args=["ffmpeg", "-version"], returncode=0)
        with (
            patch.object(utils, "get_ffmpeg_binary", return_value="/usr/bin/ffmpeg"),
            patch.object(utils.subprocess, "run", return_value=completed) as run,
        ):
            self.assertTrue(utils.check_ffmpeg_ready())

        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["/usr/bin/ffmpeg", "-version"])

    def test_returns_false_when_executable_is_missing(self):
        with (
            patch.object(utils, "get_ffmpeg_binary", return_value="ffmpeg"),
            patch.object(utils.subprocess, "run", side_effect=FileNotFoundError()),
            patch.object(utils.logger, "warning") as warning,
        ):
            self.assertFalse(utils.check_ffmpeg_ready())

        warning.assert_called_once()
        self.assertIn("no usable ffmpeg executable found", warning.call_args.args[0])

    def test_returns_false_on_non_zero_exit_code(self):
        completed = subprocess.CompletedProcess(args=["ffmpeg", "-version"], returncode=1)
        with (
            patch.object(utils, "get_ffmpeg_binary", return_value="/usr/bin/ffmpeg"),
            patch.object(utils.subprocess, "run", return_value=completed),
            patch.object(utils.logger, "warning") as warning,
        ):
            self.assertFalse(utils.check_ffmpeg_ready())

        warning.assert_called_once()
        self.assertIn("exited with status 1", warning.call_args.args[0])

    def test_returns_false_on_timeout(self):
        with (
            patch.object(utils, "get_ffmpeg_binary", return_value="/usr/bin/ffmpeg"),
            patch.object(
                utils.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd="ffmpeg", timeout=10),
            ),
            patch.object(utils.logger, "warning") as warning,
        ):
            self.assertFalse(utils.check_ffmpeg_ready(timeout=10))

        warning.assert_called_once()
        self.assertIn("failed to probe ffmpeg", warning.call_args.args[0])



class TestGetFfmpegBinaryEnvExpansion(unittest.TestCase):
    """Verify get_ffmpeg_binary() expands the IMAGEIO_FFMPEG_EXE value."""

    def test_expands_user_home(self):
        with patch.dict(os.environ, {"IMAGEIO_FFMPEG_EXE": "~/bin/ffmpeg"}):
            self.assertEqual(
                utils.get_ffmpeg_binary(),
                os.path.expanduser("~/bin/ffmpeg"),
            )

    def test_expands_environment_variable(self):
        with patch.dict(
            os.environ,
            {"IMAGEIO_FFMPEG_EXE": "${FFMPEG_BIN}/ffmpeg", "FFMPEG_BIN": "/opt/ffmpeg"},
        ):
            self.assertEqual(
                utils.get_ffmpeg_binary(),
                "/opt/ffmpeg/ffmpeg",
            )

    def test_absolute_path_is_unchanged(self):
        with patch.dict(
            os.environ, {"IMAGEIO_FFMPEG_EXE": "/usr/local/bin/ffmpeg"}
        ):
            self.assertEqual(
                utils.get_ffmpeg_binary(),
                "/usr/local/bin/ffmpeg",
            )

    def test_normalizes_home_path_in_os_environ(self):
        """get_ffmpeg_binary() must write the expanded path back to the environment.

        MoviePy/imageio read os.environ["IMAGEIO_FFMPEG_EXE"] directly, so expanding
        only the return value lets the preflight check pass while MoviePy encoding
        still fails (issue #1662).
        """
        home = tempfile.mkdtemp(prefix="ffmpeg-home-")
        try:
            # Windows expands "~" from USERPROFILE, not HOME.
            with patch.dict(
                os.environ,
                {"HOME": home, "USERPROFILE": home, "IMAGEIO_FFMPEG_EXE": "~/bin/ffmpeg"},
            ):
                expanded = utils.get_ffmpeg_binary()
                self.assertEqual(
                    os.path.normpath(expanded), os.path.join(home, "bin", "ffmpeg")
                )
                self.assertEqual(os.environ["IMAGEIO_FFMPEG_EXE"], expanded)
        finally:
            shutil.rmtree(home, ignore_errors=True)

    def test_normalizes_env_var_references_in_os_environ(self):
        with patch.dict(
            os.environ,
            {"IMAGEIO_FFMPEG_EXE": "${FFMPEG_BIN}/ffmpeg", "FFMPEG_BIN": "/opt/ffmpeg"},
        ):
            utils.get_ffmpeg_binary()
            self.assertEqual(os.environ["IMAGEIO_FFMPEG_EXE"], "/opt/ffmpeg/ffmpeg")

    def test_absolute_path_leaves_os_environ_unchanged(self):
        with patch.dict(
            os.environ, {"IMAGEIO_FFMPEG_EXE": "/usr/local/bin/ffmpeg"}
        ):
            utils.get_ffmpeg_binary()
            self.assertEqual(
                os.environ["IMAGEIO_FFMPEG_EXE"], "/usr/local/bin/ffmpeg"
            )


@unittest.skipUnless(
    shutil.which("ffmpeg"), "the encoding regression needs a real ffmpeg on the system"
)
class TestMoviePyEncodeWithExpandedEnv(unittest.TestCase):
    """issue #1662 regression: the real MoviePy encoding path.

    MoviePy 2.x resolves the ffmpeg path once through imageio at import time and
    caches it as moviepy.config.FFMPEG_BINARY. The test process has long since
    imported moviepy, so writing a video in this process cannot reproduce the
    problem. Instead, a subprocess runs in the real startup order: first load
    app.config (which normalizes IMAGEIO_FFMPEG_EXE), then import moviepy and encode.
    The "~", environment-variable, and absolute-path forms must all produce a real
    video file.
    """

    PROJECT_ROOT = str(Path(__file__).parent.parent.parent)

    def setUp(self):
        self.bin_dir = tempfile.mkdtemp(prefix="ffmpeg-regression-")
        self.linked_ffmpeg = os.path.join(self.bin_dir, "ffmpeg")
        try:
            os.symlink(shutil.which("ffmpeg"), self.linked_ffmpeg)
        except OSError:
            shutil.rmtree(self.bin_dir, ignore_errors=True)
            self.skipTest("cannot create symlinks in this environment")

    def tearDown(self):
        shutil.rmtree(self.bin_dir, ignore_errors=True)

    def _encode_with_imageio_env(self, imageio_value, extra_env):
        script = textwrap.dedent(
            f"""
            import sys
            sys.path.insert(0, {self.PROJECT_ROOT!r})
            import app.config.config  # noqa: F401  normalize before moviepy initializes
            from moviepy import ColorClip

            clip = ColorClip(size=(8, 8), color=(0, 128, 255), duration=0.2)
            try:
                clip.write_videofile(
                    sys.argv[1], codec="mpeg4", fps=8, audio=False, logger=None
                )
            finally:
                clip.close()
            """
        )
        env = dict(os.environ)
        env["IMAGEIO_FFMPEG_EXE"] = imageio_value
        env.update(extra_env)
        with tempfile.TemporaryDirectory() as tmp_dir:
            output = os.path.join(tmp_dir, "regression.mp4")
            proc = subprocess.run(
                [sys.executable, "-c", script, output],
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr[-2000:]}")
            self.assertTrue(os.path.isfile(output))
            self.assertGreater(os.path.getsize(output), 0)

    def test_encode_with_tilde_path(self):
        # Windows expands "~" from USERPROFILE, not HOME.
        self._encode_with_imageio_env(
            "~/ffmpeg", {"HOME": self.bin_dir, "USERPROFILE": self.bin_dir}
        )

    def test_encode_with_env_var_path(self):
        self._encode_with_imageio_env(
            "${FFMPEG_REGRESSION_BIN}/ffmpeg",
            {"FFMPEG_REGRESSION_BIN": self.bin_dir},
        )

    def test_encode_with_absolute_path(self):
        self._encode_with_imageio_env(self.linked_ffmpeg, {})

if __name__ == "__main__":
    unittest.main()
