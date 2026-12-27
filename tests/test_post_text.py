import os
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from telethon.tl import types as tl_types

with patch.dict(os.environ, {
    "TG_API_ID": "1",
    "TG_API_HASH": "test",
    "SOURCE_CHANNEL": "source",
    "GEMINI_API_KEY": "test",
    "MODIINBOT_CONFIG": r"D:\missing-test-config.json",
}):
    import main

main.log.disabled = True


class FakeStore:
    def __init__(self):
        self.entity_posts = set()
        self.mentions = set()
        self.teasers = {}
        self.fulfilled = {}

    def seen(self, msg_id):
        return msg_id == 0

    def entity_posted(self, entity_id, month):
        return any(saved_entity == entity_id and saved_month == month
                   for saved_entity, saved_month, _ in self.entity_posts)

    def mark_entity_posted(self, entity_id, month, message_id):
        self.entity_posts.add((entity_id, month, message_id))

    def record_entity_mention(self, entity_id, name, kind, message_id, source_ts, positivity, source_link):
        self.mentions.add((entity_id, name, kind, message_id, source_ts, positivity, source_link))

    def add_teaser(self, source_id, target_id, text, source_ts):
        self.teasers[source_id] = (target_id, text)

    def open_teasers(self, since_ts):
        return {k: v for k, v in self.teasers.items() if k not in self.fulfilled}

    def fulfill_teaser(self, source_id, by_source_id):
        self.fulfilled[source_id] = by_source_id


class PostTextTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.archive_dir = tempfile.TemporaryDirectory()
        self.archive_patch = patch.object(main, "POSTS_DIR", Path(self.archive_dir.name))
        self.archive_patch.start()
        self.entities_dir = tempfile.TemporaryDirectory()
        self.entities_patch = patch.object(main, "ENTITIES_DIR", Path(self.entities_dir.name))
        self.entities_patch.start()
        self.addCleanup(self.archive_dir.cleanup)
        self.addCleanup(self.archive_patch.stop)
        self.addCleanup(self.entities_dir.cleanup)
        self.addCleanup(self.entities_patch.stop)

    def make_translator(self, translated):
        translator = main.Translator.__new__(main.Translator)
        translator.client = SimpleNamespace(send_message=AsyncMock())
        translator.source = SimpleNamespace(username="source", id=123)
        translator.target = "target"
        translator.store = FakeStore()
        translator.gemini = SimpleNamespace(
            translate_html=AsyncMock(return_value=translated),
            extract_entities=AsyncMock(return_value=[]),
            score_entity_sentiment=AsyncMock(return_value={}),
            teaser_check=AsyncMock(return_value=main.TeaserCheck()),
        )
        translator.entity_profiles = SimpleNamespace(lookup=AsyncMock(return_value=None))
        return translator

    def message(self, msg_id, text):
        return SimpleNamespace(id=msg_id, text=text, media=None, web_preview=False,
                               date=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc))

    async def test_teaser_is_highlighted_and_follow_up_replies_to_it(self):
        translator = self.make_translator("Скоро: документ, который вы все захотите прочесть")
        translator.client.send_message = AsyncMock(side_effect=[SimpleNamespace(id=500), SimpleNamespace(id=501)])
        translator.gemini.teaser_check = AsyncMock(side_effect=[
            main.TeaserCheck(is_teaser=True),
            main.TeaserCheck(fulfills_teaser_id=10),
        ])

        await translator.process([self.message(10, "עוד מעט: מסמך שכולכם תרצו לקרוא")])
        teaser_call = translator.client.send_message.await_args_list[0]
        self.assertTrue(teaser_call.args[1].startswith("🔜 <b>АНОНС</b>\n\n<b>Скоро: документ"))
        self.assertIn("#перевод #анонс", teaser_call.args[1])
        self.assertIsNone(teaser_call.kwargs["reply_to"])

        await translator.process([self.message(11, "הנה המסמך המלא")])
        follow_call = translator.client.send_message.await_args_list[1]
        self.assertEqual(follow_call.kwargs["reply_to"], 500)
        self.assertNotIn("АНОНС", follow_call.args[1])
        self.assertEqual(translator.store.open_teasers(0), {})
        # Второй вызов получил открытый анонс как кандидата.
        self.assertEqual(translator.gemini.teaser_check.await_args_list[1].args[1], {10: "עוד מעט: מסמך שכולכם תרצו לקרוא"})

    async def test_reply_failure_falls_back_to_plain_post(self):
        translator = self.make_translator("Документ")
        translator.store.add_teaser(10, 500, "עוד מעט", 0)
        translator.client.send_message = AsyncMock(side_effect=[RuntimeError("reply gone"), SimpleNamespace(id=502)])
        translator.gemini.teaser_check = AsyncMock(return_value=main.TeaserCheck(fulfills_teaser_id=10))

        await translator.process([self.message(11, "הנה המסמך")])

        self.assertIsNone(translator.client.send_message.await_args_list[1].kwargs.get("reply_to"))
        self.assertEqual(translator.store.open_teasers(0), {10: (500, "עוד מעט")})

    async def test_long_post_without_open_teasers_skips_check(self):
        translator = self.make_translator("Перевод")
        long_text = " ".join(f"משפט {i}." for i in range(8))
        await translator.process([self.message(12, long_text)])
        translator.gemini.teaser_check.assert_not_awaited()

    async def test_empty_source_without_media_is_not_published(self):
        translator = self.make_translator("")

        with self.assertRaisesRegex(RuntimeError, "не содержит текста и медиа"):
            await translator.process([self.message(13, "")])

        translator.gemini.translate_html.assert_not_awaited()
        translator.client.send_message.assert_not_awaited()

    async def test_rich_message_list_is_extracted_and_translated(self):
        translator = self.make_translator("Перевод списка.")
        message = self.message(14, "")
        message.rich_message = tl_types.RichMessage(
            blocks=[
                tl_types.PageBlockParagraph(tl_types.TextPlain("הממשלה אישרה.")),
                tl_types.PageBlockParagraph(tl_types.TextEmpty()),
                tl_types.PageBlockParagraph(tl_types.TextPlain("הרכב ועדת השרים:")),
                tl_types.PageBlockList([
                    tl_types.PageListItemText(tl_types.TextPlain(f"שר {index}"))
                    for index in range(5)
                ]),
            ],
            photos=[],
            documents=[],
        )

        await translator.process([message])

        source = translator.gemini.translate_html.await_args.args[0]
        self.assertEqual(
            source,
            "הממשלה אישרה.\n\nהרכב ועדת השרים:\n\n"
            "• שר 0\n• שר 1\n• שר 2\n• שר 3\n• שר 4",
        )
        published = translator.client.send_message.await_args.args[1]
        self.assertIn("Перевод списка.", published)
        self.assertNotIn("הממשלה אישרה", published)

    async def test_empty_translation_is_not_published(self):
        translator = self.make_translator("")

        with self.assertRaisesRegex(RuntimeError, "пустой перевод"):
            await translator.process([self.message(15, "הודעה חשובה.")])

        translator.client.send_message.assert_not_awaited()

    async def publish_text(self, source, translated):
        translator = self.make_translator(translated)
        message = SimpleNamespace(id=1, text=source, media=None, web_preview=False,
                                  date=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc))
        await translator.process([message])
        return translator.client.send_message.await_args.args[1]

    def test_short_hebrew_post_has_at_most_four_sentences(self):
        self.assertTrue(main.is_short_hebrew_post("אחד. שניים? שלושה! ארבעה."))
        self.assertFalse(main.is_short_hebrew_post("אחד. שניים. שלושה. ארבעה. חמישה."))
        self.assertFalse(main.is_short_hebrew_post(
            "כותרת:\n• פריט ראשון\n• פריט שני\n• פריט שלישי\n• פריט רביעי\n• פריט חמישי"))
        self.assertFalse(main.is_short_hebrew_post("One. Two. Three. Four."))

    async def test_short_hebrew_post_publishes_original_and_translation(self):
        source = "שלום עולם. מה נשמע?"
        published = await self.publish_text(source, "Привет, мир. Как дела?")

        self.assertTrue(published.startswith(f"Привет, мир. Как дела?\n\n<i>{source}</i>"))
        self.assertNotIn("Оригинал:", published)
        self.assertNotIn("Перевод:", published)
        archive = json.loads((main.POSTS_DIR / "2026-12-06" / "1.json").read_text(encoding="utf-8"))
        self.assertEqual(archive["original_text"], source)
        self.assertEqual(archive["translation_text"], "Привет, мир. Как дела?")
        self.assertIn(f"<i>{source}</i>", archive["published_html"])

    async def test_long_hebrew_post_publishes_translation_only(self):
        source = "אחד. שניים. שלושה. ארבעה. חמישה."
        published = await self.publish_text(source, "Перевод.")

        self.assertNotIn(source, published)
        self.assertIn("Перевод.", published)

    async def test_original_is_archived_when_translation_fails(self):
        translator = self.make_translator("")
        translator.gemini.translate_html.side_effect = RuntimeError("translation failed")
        source = "מקור בעברית."
        # 22:30 UTC — это уже 00:30 следующего дня по Израилю
        message = SimpleNamespace(id=1, text=source, media=None, web_preview=False,
                                  date=datetime(2026, 12, 6, 22, 30, tzinfo=timezone.utc))

        with self.assertRaisesRegex(RuntimeError, "translation failed"):
            await translator.process([message])

        archive = json.loads((main.POSTS_DIR / "2026-12-07" / "1.json").read_text(encoding="utf-8"))
        self.assertEqual(archive["original_text"], source)
        self.assertIsNone(archive["translation_text"])

    async def test_short_hebrew_media_post_keeps_both_texts_in_reply(self):
        source = ("שלום " + "מילה " * 70 + ". ") * 4
        translated = "перевод " * 130
        translator = self.make_translator(translated)
        translator.client.send_file = AsyncMock(return_value=SimpleNamespace(id=99))
        translator.prepare_media = AsyncMock(return_value=(Path("image.jpg"), False, ""))
        message = SimpleNamespace(id=900001, text=source, media=object(), web_preview=False)

        await translator.process([message])

        reply = translator.client.send_message.await_args
        self.assertIn(source, reply.args[1])
        self.assertIn(translated, reply.args[1])
        self.assertEqual(reply.kwargs["reply_to"], 99)

    async def test_first_entity_mention_posts_a_licensed_profile(self):
        mention = main.EntityMention(name="דוד", kind="person", context="השר דוד")
        profile = main.EntityProfile(
            qid="Q123",
            name="דוד",
            kind="person",
            html="<b>דוד</b>\nפרופיל מאומת.",
            source_url="https://www.wikidata.org/wiki/Q123",
            photo_url="https://upload.wikimedia.org/example.jpg",
            photo_page_url="https://commons.wikimedia.org/wiki/File:Example.jpg",
            photo_license="CC BY 4.0",
            photo_license_url="https://creativecommons.org/licenses/by/4.0/",
            photo_credit="צלם",
        )
        translator = self.make_translator(profile.html)
        translator.gemini.extract_entities = AsyncMock(return_value=[mention])
        translator.gemini.score_entity_sentiment = AsyncMock(return_value={"דוד": 87})
        translator.entity_profiles.lookup = AsyncMock(return_value=profile)
        translator.client.send_file = AsyncMock(return_value=SimpleNamespace(id=900))
        message = SimpleNamespace(id=42, date=datetime(2026, 1, 15, tzinfo=timezone.utc))

        with patch.object(main, "download_photo", return_value=(b"image-bytes", ".jpg")):
            await translator.publish_entity_posts([message], "דוד")
            await translator.publish_entity_posts([message], "דוד")
            message.date = datetime(2026, 2, 15, tzinfo=timezone.utc)
            await translator.publish_entity_posts([message], "דוד")

        self.assertEqual(translator.client.send_file.await_count, 2)
        self.assertIn(("Q123", "2026-01", 42), translator.store.entity_posts)
        self.assertIn(("Q123", "2026-02", 42), translator.store.entity_posts)
        archive = json.loads(
            (main.ENTITIES_DIR / "entity_Q123_2026-01.json").read_text(encoding="utf-8")
        )
        self.assertEqual(archive["status"], "published")
        self.assertEqual(archive["photo_license"], "CC BY 4.0")
        self.assertEqual(archive["mention_index"], 1)
        self.assertEqual(archive["positivity_index"], 87)
        self.assertNotIn("Индекс", archive["published_html"])
        self.assertTrue(any(row[0] == "Q123" and row[3] == 42 and row[5] == 87
                            for row in translator.store.mentions))

    async def test_person_without_photo_gets_text_card_once_per_month(self):
        mention = main.EntityMention(name="דוד", kind="person", context="השר דוד")
        profile = main.EntityProfile(
            qid="Q123",
            name="דוד",
            kind="person",
            html="<b>דוד</b>",
            source_url="https://www.wikidata.org/wiki/Q123",
            photo_url=None,
            photo_page_url=None,
            photo_license=None,
            photo_license_url=None,
            photo_credit="",
        )
        translator = self.make_translator("<b>Давид</b>")
        translator.gemini.extract_entities = AsyncMock(return_value=[mention])
        translator.gemini.score_entity_sentiment = AsyncMock(return_value={"דוד": 50})
        translator.entity_profiles.lookup = AsyncMock(return_value=profile)
        translator.client.send_file = AsyncMock()
        message = SimpleNamespace(id=42, date=datetime(2026, 1, 15, tzinfo=timezone.utc))

        await translator.publish_entity_posts([message], "דוד")
        await translator.publish_entity_posts([message], "דוד")

        self.assertEqual(len(translator.store.mentions), 1)
        translator.client.send_file.assert_not_awaited()
        translator.client.send_message.assert_awaited_once()
        self.assertIn(("Q123", "2026-01", 42), translator.store.entity_posts)

    async def test_retry_entity_post_does_not_republish_translation(self):
        translator = self.make_translator("")
        message = SimpleNamespace(id=68085, text="исходный пост")
        translator.client.get_messages = AsyncMock(return_value=[message])
        translator.publish_entity_posts = AsyncMock()

        await translator.retry_entity_post(68085)

        translator.client.get_messages.assert_awaited_once_with(translator.source, ids=[68085])
        translator.publish_entity_posts.assert_awaited_once_with([message], "исходный пост")

    def test_entity_dedupe_is_scoped_to_calendar_month(self):
        store = main.Store(Path(self.archive_dir.name) / "state.db")
        try:
            self.assertFalse(store.entity_posted("Q123", "2026-01"))
            store.mark_entity_posted("Q123", "2026-01", 42)
            self.assertTrue(store.entity_posted("Q123", "2026-01"))
            self.assertFalse(store.entity_posted("Q123", "2026-02"))
        finally:
            store.db.close()

    def test_daily_and_weekly_report_queries_aggregate_person_mentions(self):
        store = main.Store(Path(self.archive_dir.name) / "reports.db")
        try:
            store.record_entity_mention("Q1", "Алиса", "person", 1, 100, 80, "https://t.me/x/1")
            store.record_entity_mention("Q1", "Алиса", "person", 1, 100, 20, "https://t.me/x/1")
            store.record_entity_mention("Q1", "Алиса", "person", 2, 200, 60, "https://t.me/x/2")
            store.record_entity_mention("Q2", "Организация", "organization", 3, 200, 100, "https://t.me/x/3")
            for index in range(10):
                store.record_entity_mention(
                    f"Q{index + 10}", f"Человек {index}", "person",
                    index + 10, 200, 50, f"https://t.me/x/{index + 10}")

            rows = store.entity_mention_stats(0, 300, 10)

            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[0][1:5], ("Алиса", 2, 70.0, 2))
            self.assertEqual(rows[0][5], "https://t.me/x/2")
            self.assertNotIn("Организация", [row[1] for row in rows])
        finally:
            store.db.close()

    def test_report_periods_use_jerusalem_calendar_and_last_seven_days(self):
        now = datetime(2026, 12, 6, 10, 0, tzinfo=main.REPORT_TIMEZONE)
        daily_start, daily_end = main.daily_report_window(now)
        weekly_start, weekly_end = main.weekly_report_window(now)

        self.assertEqual(daily_start.isoformat(), "2026-12-05T00:00:00+02:00")
        self.assertEqual(daily_end.isoformat(), "2026-12-06T00:00:00+02:00")
        self.assertEqual(weekly_end.isoformat(), "2026-12-06T10:00:00+02:00")
        self.assertEqual(weekly_end.timestamp() - weekly_start.timestamp(), 7 * 24 * 60 * 60)


if __name__ == "__main__":
    unittest.main()
