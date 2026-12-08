import os
import unittest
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

main.log.disabled = True


class MentionReportTests(unittest.IsolatedAsyncioTestCase):
    def test_tone_mark_scale(self):
        self.assertEqual(main.tone_mark(50), "🟡5")
        self.assertEqual(main.tone_mark(40), "🟡4")
        self.assertEqual(main.tone_mark(34), "🔴3")
        self.assertEqual(main.tone_mark(65), "🟢7")
        self.assertEqual(main.tone_mark(100), "🟢10")
        self.assertEqual(main.tone_mark(0), "🔴0")
        self.assertEqual(main.tone_mark(None), "")

    def test_report_format(self):
        html = main.format_mention_report("Кого упоминал Амит Сегаль 07.12.2026", [
            ("Гади Айзенкот", 8, 50.0),
            ("Давид Зини", 1, 40.0),
            ("Без <оценки>", 2, None),
        ])
        self.assertEqual(html.split("\n"), [
            "📊 <b>Кого упоминал Амит Сегаль 07.12.2026</b>",
            "",
            "1. <b>Гади Айзенкот</b> — 8 упоминаний · 🟡5",
            "2. <b>Давид Зини</b> — 1 упоминание · 🟡4",
            "3. <b>Без &lt;оценки&gt;</b> — 2 упоминания",
            "",
            *main.TONE_LEGEND.split("\n"),
        ])

    def test_empty_report(self):
        html = main.format_mention_report("T", [])
        self.assertIn("упоминаний не найдено", html)
        self.assertNotIn(main.TONE_LEGEND, html)

    async def test_hebrew_names_are_translated(self):
        translator = main.Translator.__new__(main.Translator)
        translator.gemini = SimpleNamespace(translate_html=AsyncMock(return_value="Авиад ха-Коэн"))
        self.assertEqual(await translator.russian_name("אביעד הכהן"), "Авиад ха-Коэн")
        self.assertEqual(await translator.russian_name("Гади Айзенкот"), "Гади Айзенкот")
        translator.gemini.translate_html.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
