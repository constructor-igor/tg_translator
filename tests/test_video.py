import tempfile
import unittest
from pathlib import Path

from video import subtitle_enable_expression


class SubtitleBackgroundTests(unittest.TestCase):
    def test_background_is_enabled_for_subtitle_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            srt = Path(directory) / "subtitles.srt"
            srt.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nFirst\n\n"
                "2\n00:00:01,000 --> 00:00:02,500\nSecond\n\n"
                "3\n01:00:00,000 --> 01:00:01,000\nThird\n",
                encoding="utf-8",
            )

            self.assertEqual(
                subtitle_enable_expression(srt),
                r"between(t\,0.000\,2.500)+between(t\,3600.000\,3601.000)",
            )

    def test_empty_srt_keeps_background_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            srt = Path(directory) / "subtitles.srt"
            srt.write_text("", encoding="utf-8")

            self.assertEqual(subtitle_enable_expression(srt), "0")


if __name__ == "__main__":
    unittest.main()
