import glob
import json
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
import entity_profiles
from entity_profiles import EntityProfile, EntityProfileSource

main.log.disabled = True

PROFILE = EntityProfile(
    qid="Q796885", name="Гади Айзенкот", kind="person", html="<b>Гади Айзенкот</b>",
    source_url="https://www.wikidata.org/wiki/Q796885", photo_url=None, photo_page_url=None,
    photo_license=None, photo_license_url=None, photo_credit="",
)


class AdvertisementTests(unittest.IsolatedAsyncioTestCase):
    def test_detects_marked_ads(self):
        self.assertTrue(main.is_advertisement("קבלו את העיתון חודש חינם\n#תוכן_שיווקי"))
        self.assertTrue(main.is_advertisement("תוכן ממומן: הצטרפו עכשיו"))
        self.assertTrue(main.is_advertisement("# פרסומת"))
        self.assertFalse(main.is_advertisement("איזנקוט נפגש עם פרץ. #עדכון"))
        self.assertFalse(main.is_advertisement("שיווק פוליטי של הקואליציה"))

    async def test_ad_post_is_not_translated_or_published(self):
        translator = main.Translator.__new__(main.Translator)
        translator.store = SimpleNamespace(seen=lambda msg_id: False)
        translator.gemini = SimpleNamespace(translate_html=AsyncMock())
        translator.client = SimpleNamespace(send_message=AsyncMock(), send_file=AsyncMock())
        message = SimpleNamespace(id=68182, text="עיתון מקור ראשון חודש חינם #תוכן_שיווקי", media=None)

        await translator.process([message])

        translator.gemini.translate_html.assert_not_awaited()
        translator.client.send_message.assert_not_awaited()


class ProfileCacheTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "cache.db"
        self.sources = []

    def tearDown(self):
        for source in self.sources:
            source._cache.close()

    def make_source(self):
        source = EntityProfileSource(self.path)
        self.sources.append(source)
        return source

    def test_profile_is_read_from_wikidata_once(self):
        source = self.make_source()
        with patch.object(EntityProfileSource, "_lookup", return_value=PROFILE) as lookup:
            self.assertEqual(source._cached_lookup("איזנקוט", "person"), PROFILE)
            # новый объект — как после перезапуска бота: данные берутся из файла кэша
            self.assertEqual(self.make_source()._cached_lookup("איזנקוט", "person"), PROFILE)
        lookup.assert_called_once()

    def test_not_found_is_cached_and_expires(self):
        source = self.make_source()
        with patch.object(EntityProfileSource, "_lookup", return_value=None) as lookup:
            self.assertIsNone(source._cached_lookup("הרב לנדו", "person"))
            self.assertIsNone(source._cached_lookup("הרב לנדו", "person"))
            self.assertEqual(lookup.call_count, 1)
            later = entity_profiles.time.time() + (entity_profiles.CACHE_MISS_TTL_DAYS + 1) * 86400
            with patch.object(entity_profiles.time, "time", return_value=later):
                source._cached_lookup("הרב לנדו", "person")
            self.assertEqual(lookup.call_count, 2)

    def test_network_errors_are_not_cached(self):
        source = self.make_source()
        with patch.object(EntityProfileSource, "_lookup", side_effect=[RuntimeError("429"), PROFILE]):
            with self.assertRaises(RuntimeError):
                source._cached_lookup("איזנקוט", "person")
            self.assertEqual(source._cached_lookup("איזנקוט", "person"), PROFILE)

    def test_known_person_overrides_wrong_cached_profile(self):
        source = self.make_source()
        singer = EntityProfile(**{**PROFILE.__dict__, "qid": "Q165911", "name": "Ашер"})
        politician = EntityProfile(**{**PROFILE.__dict__, "qid": "Q2899261", "name": "Яаков Ашер"})
        source._cache.put("person", source._normalize("אשר"), singer)
        with patch.object(EntityProfileSource, "_lookup", return_value=politician) as lookup:
            self.assertEqual(source._cached_lookup("אשר", "person"), politician)
            self.assertEqual(source._cached_lookup("אשר", "person"), politician)  # исправленный кэш
        lookup.assert_called_once()

    def test_known_people_by_surname(self):
        self.assertEqual(EntityProfileSource.known_qid("איזנקוט"), "Q796885")
        self.assertEqual(EntityProfileSource.known_qid("סמוטריץ׳"), "Q18759744")  # с гершем
        self.assertEqual(EntityProfileSource.known_qid("בן-גביר"), "Q12403861")
        self.assertIsNone(EntityProfileSource.known_qid("פרץ"))


if __name__ == "__main__":
    unittest.main()
