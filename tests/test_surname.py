import os
import tempfile
import unittest
from datetime import datetime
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
from gemini_ai import SurnameCheck, SurnameResearch, SurnameStory

main.log.disabled = True
REAL_FETCH = main.fetch_source_text  # в setUp подменяется заглушкой
TZ = main.REPORT_TIMEZONE
STORY = SurnameStory(surname_hebrew="נתניהו", surname_russian="Нетаньяху", origin="«Бог дал» <да>.",
                     surname_type="ивритская", same_root=["מתנה — матана — подарок", " "], sources=[0, 1])
SOURCES = [("https://example.org/a", "Haaretz"), (None, "Без ссылки")]


class SurnameTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.store = main.Store(Path(self.tmp.name) / "state.db")
        self.addCleanup(self.store.db.close)
        evening = patch.object(main, "EVENING_DIR", Path(self.tmp.name) / "evening")
        evening.start()
        self.addCleanup(evening.stop)
        pages = {"https://g/redirect1": ("https://www.haaretz.com/x", "текст статьи")}  # redirect2 отброшен
        fetch = patch.object(main, "fetch_source_text", side_effect=lambda url: pages.get(url))
        fetch.start()
        self.addCleanup(fetch.stop)

    def make_translator(self, stories, wiki=None, checks=None):
        t = main.Translator.__new__(main.Translator)
        t.store = self.store
        t.signature = ""
        t.client = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(id=900)))
        t.target = "target"
        t.gemini = SimpleNamespace(
            surname_research=AsyncMock(return_value=SurnameResearch(
                notes="заметки", sources=[("https://g/redirect1", "Haaretz"), ("https://g/redirect2", "Ancestry")]),
            ),
            surname_story=AsyncMock(side_effect=stories),
            surname_check=AsyncMock(side_effect=checks or [SurnameCheck(ok=True)] * 5),
        )
        wiki = {"he": ("https://he.wikipedia.org/wiki/X", "text")} if wiki is None else wiki
        t.entity_profiles = SimpleNamespace(wikipedia_texts=lambda qid: wiki)
        t.russian_name = AsyncMock(side_effect=lambda name: name)
        return t

    def add_mentions(self, entity_id, name, count, ts):
        for i in range(count):
            self.store.record_entity_mention(entity_id, name, "person", hash((entity_id, i)) % 10**6, ts, 50, "l")

    def test_format(self):
        html = main.format_surname_post("Биньямин Нетаньяху", STORY, SOURCES)
        self.assertTrue(html.startswith(f"{main.SURNAME_STRIPE}\n🔤 <b>Откуда фамилия: Биньямин Нетаньяху</b>"))
        self.assertIn("<b>נתניהו</b> (Нетаньяху)", html)
        self.assertIn("«Бог дал» &lt;да&gt;.", html)
        self.assertIn("🌍 <b>Тип фамилии:</b> ивритская", html)
        self.assertIn("• מתנה — матана — подарок", html)
        self.assertNotIn("• \n", html)
        self.assertIn('📚 <b>Источники:</b> <a href="https://example.org/a">Haaretz</a> · Без ссылки', html)
        self.assertTrue(html.endswith("<i>Текст подготовлен ИИ только по указанным источникам и проверен по ним.</i>"))

    def test_time_window(self):
        self.assertTrue(main.surname_time_allowed(datetime(2026, 12, 7, 12, 0, tzinfo=TZ)))   # пн
        self.assertFalse(main.surname_time_allowed(datetime(2026, 12, 7, 20, 0, tzinfo=TZ)))
        self.assertFalse(main.surname_time_allowed(datetime(2026, 12, 7, 11, 59, tzinfo=TZ)))
        self.assertTrue(main.surname_time_allowed(datetime(2026, 12, 11, 14, 0, tzinfo=TZ)))  # пт
        self.assertFalse(main.surname_time_allowed(datetime(2026, 12, 11, 15, 0, tzinfo=TZ)))
        self.assertFalse(main.surname_time_allowed(datetime(2026, 12, 12, 13, 0, tzinfo=TZ)))  # сб

    async def test_publishes_most_mentioned_and_skips_unreliable(self):
        now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
        self.add_mentions("Q1", "Первый", 5, now.timestamp() - 3600)
        self.add_mentions("Q2", "Второй", 3, now.timestamp() - 3600)
        t = self.make_translator([SurnameStory(skip=True), STORY])

        self.assertTrue(await t.publish_surname_post(now))

        self.assertEqual(self.store.db.execute("SELECT entity_id, message_id FROM surname_posts ORDER BY entity_id")
                         .fetchall(), [("Q1", 0), ("Q2", 900)])
        text = t.client.send_message.await_args.args[1]
        self.assertIn("Откуда фамилия: Второй", text)
        self.assertIn("#фамилия", text)
        # Через день оба уже учтены в этом месяце — кандидатов нет.
        self.assertFalse(await self.make_translator([STORY]).publish_surname_post(now))

    async def test_story_uses_only_downloaded_sources_and_failed_check_blocks_post(self):
        now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
        self.add_mentions("Q1", "Первый", 2, now.timestamp() - 3600)
        story = SurnameStory(surname_hebrew="א", origin="Слово.", sources=[0])
        t = self.make_translator([story], checks=[SurnameCheck(ok=False, unsupported=["ташельхит"])])

        self.assertFalse(await t.publish_surname_post(now))

        texts = t.gemini.surname_story.await_args.args[1]
        self.assertEqual(texts, [("Haaretz", "текст статьи"), ("Википедия (he)", "text")])
        self.assertEqual(t.gemini.surname_check.await_args.args[1], [("Haaretz", "текст статьи")])
        t.client.send_message.assert_not_awaited()
        self.assertTrue(self.store.surname_done("Q1", "2026-12"))

    def test_fetch_rejects_genealogy_sites_and_strips_html(self):
        class Response:
            def __init__(self, url, body):
                self.url, self.body = url, body
                self.headers = SimpleNamespace(get_content_type=lambda: "text/html", get_content_charset=lambda: "utf-8")

            def geturl(self):
                return self.url

            def read(self, n):
                return self.body

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        body = ("<html><script>evil()</script><p>" + "Азенкот — от берберского слова. " * 20 + "</p></html>").encode()
        with patch.object(main.urllib.request, "urlopen", return_value=Response("https://www.forebears.io/x", body)):
            self.assertIsNone(REAL_FETCH("https://g/r"))
        with patch.object(main.urllib.request, "urlopen", return_value=Response("https://www.haaretz.com/x", body)):
            url, text = REAL_FETCH("https://g/r")
        self.assertEqual(url, "https://www.haaretz.com/x")
        self.assertNotIn("evil", text)
        self.assertTrue(text.startswith("Азенкот — от берберского слова."))

    async def test_no_wikipedia_means_skip(self):
        now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
        self.add_mentions("Q1", "Первый", 2, now.timestamp() - 3600)
        t = self.make_translator([STORY], wiki={})
        self.assertFalse(await t.publish_surname_post(now))
        t.gemini.surname_story.assert_not_awaited()
        self.assertTrue(self.store.surname_done("Q1", "2026-12"))


if __name__ == "__main__":
    unittest.main()


class SurnameRootTests(unittest.TestCase):
    def test_root_line_in_hebrew_letters(self):
        story = SurnameStory(surname_hebrew="גולן", surname_russian="Голан", origin="Город <Башан>.",
                             root="ג.ו.ל", root_meaning="ходить по кругу", sources=[0])
        html = main.format_surname_post("Яир Голан", story, [("https://x.org", "x.org")])
        self.assertIn("🧬 <b>Корень:</b> <b>ג.ו.ל</b> — «ходить по кругу»", html)
        self.assertLess(html.index("Корень"), html.index("Источники"))

    def test_no_root_line_without_root(self):
        story = SurnameStory(surname_hebrew="גולן", origin="Слово.", sources=[0])
        self.assertNotIn("Корень", main.format_surname_post("Яир Голан", story, [(None, "x")]))
