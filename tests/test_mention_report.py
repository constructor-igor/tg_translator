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
    def test_unresolved_names_are_counted_per_post(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = main.Store(Path(tmp) / "state.db")
            store.record_unresolved("פרץ", 1, 100)
            store.record_unresolved("פרץ", 1, 100)  # тот же пост — один раз
            store.record_unresolved("פרץ", 5, 200)
            store.record_unresolved("שרעבי", 3, 150)
            store.record_unresolved("ישן", 2, 10)  # вне периода
            self.assertEqual(store.unresolved_stats(50, 300, 10), [("פרץ", 2, 5), ("שרעבי", 1, 3)])
            store.db.close()

    def test_unresolved_report_format(self):
        from datetime import datetime
        start, end = datetime(2026, 12, 6), datetime(2026, 12, 13)
        html = main.format_unresolved_report([("פרץ", 6, "https://t.me/amitsegal/5"), ("<x>", 1, "https://t.me/amitsegal/6")],
                                             start, end)
        self.assertTrue(html.startswith("🔎 <b>Не распознаны за неделю 06.12 — 13.12.2026</b>"))
        self.assertIn('1. <a href="https://t.me/amitsegal/5">פרץ</a> — 6 постов', html)
        self.assertIn("&lt;x&gt;</a> — 1 пост", html)
        self.assertIn("KNOWN_PEOPLE", html)
        self.assertIn("Все упомянутые люди распознаны", main.format_unresolved_report([], start, end))

    def test_tone_mark_scale(self):
        self.assertEqual(main.tone_mark(50), "🟡5")
        self.assertEqual(main.tone_mark(40), "🟡4")
        self.assertEqual(main.tone_mark(34), "🔴3")
        self.assertEqual(main.tone_mark(65), "🟢7")
        self.assertEqual(main.tone_mark(100), "🟢10")
        self.assertEqual(main.tone_mark(0), "🔴0")
        self.assertEqual(main.tone_mark(None), "")

    def test_report_format(self):
        html = main.format_mention_report("Кто упоминался в канале Амита Сегаля 07.12.2026", [
            ("Гади Айзенкот", 8, 50.0),
            ("Давид Зини", 1, 40.0),
            ("Без <оценки>", 2, None),
        ])
        self.assertEqual(html.split("\n"), [
            "📊 <b>Кто упоминался в канале Амита Сегаля 07.12.2026</b>",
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
