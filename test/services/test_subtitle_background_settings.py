import json
from pathlib import Path
import unittest

import numpy as np

from app.models.schema import SubtitleRequest, VideoParams
from app.services import video


class TestSubtitleBackgroundSettings(unittest.TestCase):
    def test_subtitle_background_is_disabled_by_default(self):
        """Neither new tasks nor the standalone subtitle endpoint render a subtitle
        background unless the user asks for one."""
        video_params = VideoParams(video_subject="default subtitle background")
        subtitle_request = SubtitleRequest(video_script="default subtitle background")

        self.assertFalse(video_params.text_background_color)
        self.assertFalse(subtitle_request.text_background_color)

    def test_all_locales_include_subtitle_background_labels(self):
        """
        Since the WebUI added the subtitle background toggle and color picker, every
        existing locale must contain the matching translation keys; otherwise some
        language UIs would show the raw internal English key.
        """
        i18n_dir = Path(__file__).parent.parent.parent / "webui" / "i18n"
        required_keys = {
            "Enable Subtitle Background",
            "Subtitle Background Color",
            "Subtitle Colors Are Indistinguishable",
            "Subtitle Font Does Not Support Text",
            "No Voice",
        }

        for locale_file in i18n_dir.glob("*.json"):
            with self.subTest(locale=locale_file.name):
                data = json.loads(locale_file.read_text(encoding="utf-8"))
                translations = data.get("Translation", {})
                missing_keys = required_keys - translations.keys()

                self.assertEqual(missing_keys, set())

    def test_video_params_accepts_disabled_and_colored_subtitle_background(self):
        """
        Depending on the toggle, the UI sends the backend either False or a color
        string. Verify that the schema still accepts both, so later dependency or
        type changes do not break the contract between the WebUI and the compositing
        logic.
        """
        base_params = {
            "video_subject": "subtitle background smoke",
        }

        disabled_params = VideoParams(
            **base_params,
            text_background_color=False,
        )
        colored_params = VideoParams(
            **base_params,
            text_background_color="#123456",
        )

        self.assertFalse(disabled_params.text_background_color)
        self.assertEqual(colored_params.text_background_color, "#123456")

    def test_visible_text_position_centers_actual_mask_bounds(self):
        """
        A TextClip canvas includes the font's line height and the space below the
        baseline, so centering the canvas directly makes the subtitle look too low
        inside its background. Use a fake mask to simulate "the visible text pixels
        sit in the lower half of the canvas" and verify that the helper recomputes y
        from the actual visible area.
        """

        class FakeMask:
            def get_frame(self, _):
                mask = np.zeros((46, 100), dtype=float)
                mask[12:46, 10:90] = 1.0
                return mask

        class FakeTextClip:
            w = 100
            h = 46
            mask = FakeMask()

        x, y = video._get_visible_center_position(
            FakeTextClip(), container_width=100, container_height=93
        )

        self.assertEqual(x, 0)
        # The visible pixels are 34px tall, so in a 93px container there should be
        # about 29px above and below. Because the mask starts 12px from the top, the
        # TextClip itself has to move up to 18px.
        self.assertEqual(y, 18)

    def test_detects_indistinguishable_subtitle_colors(self):
        invisible_params = VideoParams(
            video_subject="subtitle color validation",
            text_fore_color="#000000",
            text_background_color="#000000",
            stroke_color="#000000",
            stroke_width=1.5,
        )
        different_outline_params = VideoParams(
            video_subject="subtitle color validation",
            text_fore_color="#000000",
            text_background_color="#000000",
            stroke_color="#FFFFFF",
            stroke_width=1.5,
        )
        background_disabled_params = VideoParams(
            video_subject="subtitle color validation",
            text_fore_color="#000000",
            text_background_color=False,
            stroke_color="#000000",
            stroke_width=1.5,
        )

        self.assertTrue(
            video.subtitle_colors_are_indistinguishable(invisible_params)
        )
        self.assertTrue(
            video.subtitle_colors_are_indistinguishable(different_outline_params)
        )
        self.assertFalse(
            video.subtitle_colors_are_indistinguishable(background_disabled_params)
        )

    def test_detects_font_without_script_glyphs(self):
        fonts_dir = (
            Path(__file__).parent.parent.parent / "resource" / "fonts"
        )

        self.assertFalse(
            video.subtitle_font_supports_text(
                # Bengali has no bundled fallback font.
                str(fonts_dir / "BeVietnamPro-Bold.ttf"), "কৃত্রিম বুদ্ধিমত্তা"
            )
        )
        self.assertTrue(
            video.subtitle_font_supports_text(
                # Hindi is drawn with the bundled Noto Sans Devanagari fallback.
                str(fonts_dir / "NotoSans-Bold.ttf"), "कृत्रिम बुद्धि जीवन बदल रही है"
            )
        )
        self.assertTrue(
            video.subtitle_font_supports_text(
                str(fonts_dir / "BeVietnamPro-Bold.ttf"), "Artificial intelligence"
            )
        )

    def test_wrap_text_keeps_closing_punctuation_with_text(self):
        """
        When a long sentence wraps, closing punctuation such as the Hindi full stop
        (danda) must not end up alone on a line; otherwise a lone small mark makes the
        subtitle background taller. This reproduces a long Hindi sentence at a large
        font size.
        """
        font_path = (
            Path(__file__).parent.parent.parent
            / "resource"
            / "fonts"
            / "NotoSans-Bold.ttf"
        )

        wrapped_text, _ = video.wrap_text(
            "अगर आप फ़ॉन्ट का आकार बदलते हैं, तो अक्षर काली पृष्ठभूमि से नहीं ढकने चाहिए।",
            max_width=900,
            font=str(font_path),
            fontsize=72,
        )

        self.assertIn("\n", wrapped_text)
        self.assertNotIn("\n।", wrapped_text)
        self.assertIn("चाहिए।", wrapped_text)
