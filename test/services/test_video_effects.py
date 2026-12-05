import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from moviepy import CompositeVideoClip, ImageClip

from app.models.schema import VideoTransitionMode
from app.services.utils import video_effects


def _gradient_clip(width=64, height=48, duration=1.0):
    """Create a non-uniform gradient frame so pixel differences before and after
    scaling can be detected reliably."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    frame = np.stack(np.meshgrid(x, y), axis=-1).sum(axis=-1) % 256
    rgb = np.stack([frame] * 3, axis=-1).astype(np.uint8)
    return ImageClip(rgb).with_duration(duration)


def _detail_frame(width=128, height=96):
    """Create an RGB frame with high-frequency detail to observe whether sub-pixel
    scaling responds continuously."""
    x = np.arange(width, dtype=np.int16)
    y = np.arange(height, dtype=np.int16)[:, None]
    return np.stack(
        (
            (x + y) % 256,
            (3 * x + y) % 256,
            (x + 3 * y) % 256,
        ),
        axis=-1,
    ).astype(np.uint8)


class TestFadeAndSlideTransitions(unittest.TestCase):
    def test_fade_transitions_apply_requested_duration(self):
        """Fades must pass the caller's duration to the MoviePy effect unchanged."""
        clip = _gradient_clip()
        self.addCleanup(clip.close)

        fade_in = video_effects.fadein_transition(clip, 0.25)
        fade_out = video_effects.fadeout_transition(clip, 0.75)
        self.addCleanup(fade_in.close)
        self.addCleanup(fade_out.close)

        self.assertEqual(fade_in.duration, clip.duration)
        self.assertEqual(fade_out.duration, clip.duration)
        frame_difference = np.abs(
            fade_in.get_frame(0).astype(int) - clip.get_frame(0).astype(int)
        )
        self.assertGreater(
            frame_difference.max(),
            0,
        )
        np.testing.assert_allclose(
            fade_out.get_frame(0),
            clip.get_frame(0),
            atol=1,
        )

    def test_slidein_positions_cover_all_directions_and_unknown_side(self):
        """The four slide-in directions, the end positions, and the fallback for an
        unknown direction should all stay stable."""
        clip = _gradient_clip(width=60, height=40, duration=2)
        self.addCleanup(clip.close)
        expected_starts = {
            "left": (-60, 0),
            "right": (60, 0),
            "top": (0, -40),
            "bottom": (0, 40),
            "unknown": (0, 0),
        }

        for side, expected_start in expected_starts.items():
            with self.subTest(side=side):
                transitioned = video_effects.slidein_transition(clip, 1, side)
                self.addCleanup(transitioned.close)
                # The black background is opaque, so no per-frame mask.
                self.assertIsNone(transitioned.mask)
                moving_clip = transitioned.clips[0]
                self.assertEqual(moving_clip.pos(0), expected_start)
                self.assertEqual(moving_clip.pos(1), (0, 0))

    def test_slideout_positions_cover_timing_and_all_directions(self):
        """
        A slide-out should only start moving at the end of the clip; all four
        directions, times past the end, and a zero duration must be clamped to avoid
        division by zero or the clip leaving the frame early.
        """
        clip = _gradient_clip(width=60, height=40, duration=2)
        self.addCleanup(clip.close)
        expected_ends = {
            "left": (-60, 0),
            "right": (60, 0),
            "top": (0, -40),
            "bottom": (0, 40),
            "unknown": (0, 0),
        }

        for side, expected_end in expected_ends.items():
            with self.subTest(side=side):
                transitioned = video_effects.slideout_transition(clip, 1, side)
                self.addCleanup(transitioned.close)
                self.assertIsNone(transitioned.mask)
                moving_clip = transitioned.clips[0]
                self.assertEqual(moving_clip.pos(0.5), (0, 0))
                self.assertEqual(moving_clip.pos(2.5), expected_end)

        zero_duration = video_effects.slideout_transition(clip, 0, "right")
        self.addCleanup(zero_duration.close)
        self.assertEqual(zero_duration.clips[0].pos(2), (0, 0))
        self.assertEqual(zero_duration.clips[0].pos(2.1), (60, 0))


class TestOpaqueCompositeVideoClip(unittest.TestCase):
    def test_frames_match_moviepy_composite(self):
        """
        Blending each layer only inside its box must give MoviePy's frames:
        layers cut off at every edge, a layer outside the canvas, overlapping
        layers, masks larger and smaller than their layer, opaque layers,
        partial alpha and times when the base clip or a layer is not playing.
        """
        rng = np.random.default_rng(7)
        width, height = 48, 36

        def random_layer(layer_width, layer_height, start, end, position, alpha=True):
            color = rng.integers(0, 256, (layer_height, layer_width, 3), dtype=np.uint8)
            clip = ImageClip(color).with_start(start).with_end(end).with_position(position)
            if alpha:
                mask = rng.integers(0, 256, (layer_height, layer_width)) / 255
                clip = clip.with_mask(ImageClip(mask, is_mask=True))
            return clip

        base = random_layer(width, height, 0, 2.5, (0, 0), alpha=False)
        oversized_mask = ImageClip(rng.integers(0, 256, (12, 30)) / 255, is_mask=True)
        undersized_mask = ImageClip(rng.integers(0, 256, (5, 7)) / 255, is_mask=True)
        layers = [
            base,
            random_layer(20, 10, 0, 3, ("center", 30)),
            random_layer(20, 10, 0.5, 3, (-6, -4)),
            random_layer(18, 14, 0, 1.5, (36, 28)),
            random_layer(10, 10, 0, 3, (60, 5)),
            random_layer(12, 8, 1, 3, ("left", "top"), alpha=False),
            random_layer(16, 12, 0, 3, (-5, -3), alpha=False),
            random_layer(16, 12, 0, 3, (40, 30), alpha=False),
            random_layer(24, 9, 0, 3, (0.25, 0.5)).with_position(
                (0.25, 0.5), relative=True
            ),
            random_layer(26, 10, 0, 3, (10, 2), alpha=False).with_mask(oversized_mask),
            random_layer(14, 9, 0, 3, (30, 12), alpha=False).with_mask(undersized_mask),
        ]
        # The base clip ends at 2.5 s, so the background shows at 2.75 s.
        for bg_color in ((0, 0, 0), (12, 34, 56)):
            expected = CompositeVideoClip(layers, bg_color=bg_color)
            actual = video_effects.OpaqueCompositeVideoClip(layers, bg_color=bg_color)

            self.assertIsNone(actual.mask)
            self.assertEqual(actual.size, expected.size)
            self.assertEqual(actual.duration, expected.duration)
            for t in (0, 0.75, 1.25, 2, 2.75):
                frame = actual.get_frame(t)
                self.assertEqual(frame.dtype, np.uint8)
                np.testing.assert_array_equal(
                    frame, expected.get_frame(t), err_msg=f"bg_color={bg_color}, t={t}"
                )


class TestZoomTransitions(unittest.TestCase):
    def test_schema_has_zoom_members(self):
        self.assertEqual(VideoTransitionMode.zoom_in.value, "ZoomIn")
        self.assertEqual(VideoTransitionMode.zoom_out.value, "ZoomOut")

    def test_zoomin_preserves_geometry_and_zooms_over_time(self):
        clip = _gradient_clip()
        zoomed = video_effects.zoomin_transition(clip, 1)
        self.addCleanup(zoomed.close)
        self.addCleanup(clip.close)

        self.assertEqual(zoomed.size, clip.size)
        self.assertEqual(zoomed.duration, clip.duration)

        first = zoomed.get_frame(0)
        last = zoomed.get_frame(clip.duration - 0.01)
        original = clip.get_frame(0)

        self.assertEqual(first.shape, original.shape)
        self.assertEqual(first.dtype, np.uint8)
        # The zoom-in starts at 1x, so the first frame should match the original.
        np.testing.assert_allclose(first, original, atol=2)
        # The last frame comes from the center crop scaled up, so it should differ
        # clearly from the original.
        self.assertGreater(np.abs(last.astype(int) - original.astype(int)).max(), 2)

    def test_zoomout_starts_zoomed_and_returns_to_source(self):
        clip = _gradient_clip()
        zoomed = video_effects.zoomout_transition(clip, 1)
        self.addCleanup(zoomed.close)
        self.addCleanup(clip.close)

        self.assertEqual(zoomed.size, clip.size)

        first = zoomed.get_frame(0)
        last = zoomed.get_frame(clip.duration)
        original = clip.get_frame(0)

        # The zoom-out's first frame is at 1.2x and it ends exactly at the original scale.
        self.assertGreater(np.abs(first.astype(int) - original.astype(int)).max(), 2)
        np.testing.assert_allclose(last, original, atol=2)

    def test_zoom_frame_rejects_invalid_scale_factor(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "scale_factor"):
            video_effects._zoom_frame(frame, 0)

    def test_zoom_frame_responds_to_subpixel_scale_changes(self):
        frame = _detail_frame()

        first = video_effects._zoom_frame(frame, 1.1)
        second = video_effects._zoom_frame(frame, 1.1001)

        # With the old integer crop algorithm these two ratios map to the same crop size
        # and produce identical frames, then jump suddenly when crossing an integer
        # boundary. Sub-pixel sampling should respond to such a tiny ratio change.
        self.assertGreater(np.count_nonzero(first != second), 0)
        self.assertLessEqual(
            np.abs(first.astype(np.int16) - second.astype(np.int16)).max(),
            1,
        )

    def test_zoom_frame_keeps_center_stable_for_odd_resolution(self):
        width, height = 59, 75
        center_x, center_y = width // 2, height // 2
        x = np.arange(width, dtype=np.int16) - center_x
        y = np.arange(height, dtype=np.int16)[:, None] - center_y
        radial = np.clip(x**2 + y**2, 0, 255).astype(np.uint8)
        frame = np.stack((radial, radial, radial), axis=-1)

        zoomed = video_effects._zoom_frame(frame, 1.2)

        self.assertEqual(zoomed.shape, frame.shape)
        self.assertEqual(zoomed.dtype, frame.dtype)
        # With odd width and height there is exactly one center pixel; after scaling it
        # must not drift horizontally or vertically.
        np.testing.assert_allclose(
            zoomed[center_y, center_x],
            frame[center_y, center_x],
            atol=1,
        )


if __name__ == "__main__":
    unittest.main()


def test_slideout_short_scene_completes_requested_direction():
    """A one-second transition must finish inside a 0.2-second scene."""
    for side in ("left", "right", "top", "bottom"):
        clip = ImageClip(np.full((64, 64, 3), 255, dtype=np.uint8)).with_duration(0.2)
        outgoing = video_effects.slideout_transition(clip, 1.0, side)
        try:
            assert np.mean(outgoing.get_frame(0.0)) == 255
            assert np.mean(outgoing.get_frame(0.199)) < 10
            assert outgoing.duration == 0.2
        finally:
            outgoing.close()
            clip.close()
