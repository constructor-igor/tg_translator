import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

with patch.dict(os.environ, {
    "TG_API_ID": "1",
    "TG_API_HASH": "test",
    "SOURCE_CHANNEL": "source",
    "GEMINI_API_KEY": "test",
    "MODIINBOT_CONFIG": r"D:\missing-test-config.json",
}):
    import main
from gemini_ai import Segment

main.log.disabled = True


def make_translator(language="he"):
    t = main.Translator.__new__(main.Translator)
    segments = [Segment(start=0, end=2, source_text="שלום", russian="Привет")]
    t.gemini = SimpleNamespace(
        transcribe=AsyncMock(return_value=SimpleNamespace(has_speech=True, segments=segments, language=language)),
        translate_subtitles=AsyncMock(return_value=segments),
        summarize_video=AsyncMock(return_value="Пересказ"),
    )
    return t


class VideoSummaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.msg = SimpleNamespace(id=7, file=SimpleNamespace(duration=10, width=0, height=0))
        self.tmp = tempfile.TemporaryDirectory()
        self.workdir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.multiple(main.video, extract_audio=AsyncMock(return_value=True),
                                 burn=AsyncMock(return_value=self.workdir / "out.mp4"))
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_no_summary_when_subtitled_and_post_has_text(self):
        t = make_translator()
        out, summary = await t.subtitle_video(Path("v.mp4"), self.workdir, self.msg, "טקסט")
        self.assertEqual(out, self.workdir / "out.mp4")
        self.assertEqual(summary, "")
        t.gemini.summarize_video.assert_not_awaited()

    async def test_summary_when_post_has_no_text(self):
        t = make_translator()
        _, summary = await t.subtitle_video(Path("v.mp4"), self.workdir, self.msg, "")
        self.assertEqual(summary, "Пересказ")

    async def test_russian_video_with_text_has_no_summary(self):
        t = make_translator("ru")
        out, summary = await t.subtitle_video(Path("v.mp4"), self.workdir, self.msg, "טקסט")
        self.assertEqual((out, summary), (Path("v.mp4"), ""))
        t.gemini.translate_subtitles.assert_not_awaited()

    def test_summary_html_is_escaped_with_header(self):
        self.assertEqual(main.video_summary_html(" a < b "), "🎬 <b>О чём видео:</b>\na &lt; b")


if __name__ == "__main__":
    unittest.main()
