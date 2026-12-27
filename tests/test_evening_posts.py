import os
import tempfile
import unittest
from datetime import datetime, timedelta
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
import json

from gemini_ai import FactOfDay, Gemini, SameRootWord, WordOfDay, hebrew_key

main.log.disabled = True

WORD = WordOfDay(
    hebrew_with_nikud="עָרִיק", transliteration="арик", root="ע.ר.ק",
    literal_meaning="дезертир", political_meaning="перебежчик",
    explanation="Депутат <который> уходит из фракции.",
    quote_hebrew="מחשש לעריקים", quote_russian="Из опасений перед перебежчиками",
    post_id=2, same_root=[SameRootWord(hebrew="לערוק", transliteration="лаарок", russian="дезертировать")],
)
FACT = FactOfDay(title="Мне удалось", fact="Айзенкот сообщил президенту.", why_it_matters="Конец переговоров.",
                 post_id=3)


class EveningPostTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.dir_patch = patch.object(main, "EVENING_DIR", Path(self.dir.name))
        self.dir_patch.start()
        self.addCleanup(self.dir.cleanup)
        self.addCleanup(self.dir_patch.stop)

    def make_translator(self, posts_count):
        start = datetime(2026, 12, 7, tzinfo=main.REPORT_TIMEZONE)
        messages = [
            SimpleNamespace(id=i, date=start + timedelta(hours=i), raw_text=f"post {i}", grouped_id=None)
            for i in range(posts_count, 0, -1)
        ] + [SimpleNamespace(id=0, date=start - timedelta(hours=1), raw_text="yesterday", grouped_id=None)]

        async def iter_messages(source, offset_date):
            for m in messages:
                yield m

        translator = main.Translator.__new__(main.Translator)
        translator.client = SimpleNamespace(send_message=AsyncMock(), iter_messages=iter_messages)
        translator.source = SimpleNamespace(username="amitsegal", id=1)
        translator.target = "target"
        translator.gemini = SimpleNamespace(
            word_of_day=AsyncMock(return_value=WORD), fact_of_day=AsyncMock(return_value=FACT))
        translator.notify = AsyncMock()
        return translator, start

    def test_word_format_escapes_and_links(self):
        html = main.format_word_of_day(WORD, "https://t.me/amitsegal/2")
        self.assertIn("<b>עָרִיק</b>", html)
        self.assertIn("Корень: <b>ע.ר.ק</b>", html)
        self.assertIn("&lt;который&gt;", html)
        self.assertIn('href="https://t.me/amitsegal/2"', html)
        self.assertIn("• לערוק (<i>лаарок</i>) — дезертировать", html)

    def test_fact_format(self):
        html = main.format_fact_of_day(FACT, "https://t.me/amitsegal/3")
        self.assertTrue(html.startswith(f"{main.FACT_STRIPE}\n💡 <b>Факт дня</b>\n{main.FACT_STRIPE}\n"))
        self.assertEqual(main.FACT_STRIPE, "🟧" * 10)
        self.assertIn("<b>Почему это важно:</b> Конец переговоров.", html)

    async def test_publishes_word_and_fact_from_different_posts(self):
        translator, start = self.make_translator(6)
        await translator.publish_evening_posts(start, start + timedelta(hours=22))

        posts = translator.gemini.word_of_day.await_args.args[0]
        self.assertEqual(sorted(posts), [1, 2, 3, 4, 5, 6])  # вчерашний пост не попал
        translator.gemini.fact_of_day.assert_awaited_once_with(posts, {2})
        self.assertEqual(translator.client.send_message.await_count, 2)
        self.assertTrue((Path(self.dir.name) / "2026-12-07_word.json").exists())
        translator.notify.assert_not_awaited()

    async def test_skips_day_with_few_posts(self):
        translator, start = self.make_translator(main.EVENING_MIN_POSTS - 1)
        await translator.publish_evening_posts(start, start + timedelta(hours=22))

        translator.gemini.word_of_day.assert_not_awaited()
        translator.client.send_message.assert_not_awaited()

    async def test_fact_still_published_when_word_fails(self):
        translator, start = self.make_translator(6)
        translator.gemini.word_of_day = AsyncMock(side_effect=ValueError("boom"))
        await translator.publish_evening_posts(start, start + timedelta(hours=22))

        translator.gemini.fact_of_day.assert_awaited_once()
        self.assertEqual(translator.client.send_message.await_count, 1)
        translator.notify.assert_awaited_once()

    async def test_passes_words_of_last_year_to_gemini(self):
        archive = Path(self.dir.name)
        for day, word, root in [("2025-12-06", "ישן", "י.ש.ן"), ("2025-12-08", "מַהְפָּךְ", "ה.פ.ך"),
                                ("2026-12-07", "היום", "י.ו.ם")]:
            (archive / f"{day}_word.json").write_text(
                json.dumps({"date": day, "hebrew_with_nikud": word, "root": root}), encoding="utf-8")
        translator, start = self.make_translator(6)
        await translator.publish_evening_posts(start, start + timedelta(hours=22))

        self.assertEqual(translator.gemini.word_of_day.await_args.args[1], [("מַהְפָּךְ", "ה.פ.ך")])


class WordRepeatTests(unittest.IsolatedAsyncioTestCase):
    def test_hebrew_key_ignores_nikud_and_final_letters(self):
        self.assertEqual(hebrew_key("מַהְפָּךְ"), hebrew_key("מהפכ"))
        self.assertEqual(hebrew_key("ע.ר.ק"), "ערק")

    async def test_repeated_word_or_root_is_asked_again(self):
        gemini = Gemini.__new__(Gemini)
        same_root = WORD.model_copy(update={"hebrew_with_nikud": "עֲרִיקוֹת"})
        fresh = WORD.model_copy(update={"hebrew_with_nikud": "כַּוֶּרֶת", "root": "כ.ו.ר"})
        gemini._evening_json = AsyncMock(side_effect=[WORD, same_root, fresh])
        word = await gemini.word_of_day({2: "post"}, [("עריק", "ע.ר.ק")])
        self.assertEqual(word.hebrew_with_nikud, "כַּוֶּרֶת")
        payload = json.loads(gemini._evening_json.await_args.args[2])
        self.assertEqual(payload["used_words"], ["עריק"])
        self.assertEqual(payload["used_roots"], ["ע.ר.ק"])

    async def test_gives_up_after_three_repeats(self):
        gemini = Gemini.__new__(Gemini)
        gemini._evening_json = AsyncMock(return_value=WORD)
        with self.assertRaises(ValueError):
            await gemini.word_of_day({2: "post"}, [("עָרִיק", "ע.ר.ק")])


class ChannelSignatureTests(unittest.IsolatedAsyncioTestCase):
    CHANNEL = SimpleNamespace(title="Amit <RU>", username="amit_segal_ru")

    def test_signature_has_line_title_and_link(self):
        sig = main.channel_signature(self.CHANNEL)
        self.assertEqual(
            sig, main.SIGNATURE_LINE + '\n📢 <a href="https://t.me/amit_segal_ru">Amit &lt;RU&gt;</a>')
        self.assertEqual(main.channel_signature(None), "")

    async def test_post_footer_and_separate_posts_are_signed(self):
        translator = main.Translator.__new__(main.Translator)
        translator.signature = main.channel_signature(self.CHANNEL)
        translator.source = SimpleNamespace(username="amitsegal", id=1)
        translator.target = "target"
        translator.client = SimpleNamespace(send_message=AsyncMock())

        footer = translator.footer(5)
        self.assertTrue(footer.startswith('🔗 <a href="https://t.me/amitsegal/5">'))
        self.assertTrue(footer.endswith(translator.signature))

        await translator.send_signed("<b>report</b>")
        sent = translator.client.send_message.await_args.args[1]
        self.assertEqual(sent, "<b>report</b>\n\n" + translator.signature)

    async def test_tags(self):
        translator = main.Translator.__new__(main.Translator)
        translator.signature = main.channel_signature(self.CHANNEL)
        translator.source = SimpleNamespace(username="amitsegal", id=1)
        translator.target = "target"
        translator.client = SimpleNamespace(send_message=AsyncMock())

        self.assertIn('</a> · #перевод\n' + main.SIGNATURE_LINE, translator.footer(5))

        await translator.send_signed("<b>report</b>", main.TAGS["stats"])
        sent = translator.client.send_message.await_args.args[1]
        self.assertEqual(sent, "<b>report</b>\n\n#статистика\n" + translator.signature)


if __name__ == "__main__":
    unittest.main()
