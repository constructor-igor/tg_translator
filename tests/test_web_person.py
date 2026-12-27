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
from entity_profiles import EntityProfileSource
from gemini_ai import EntityMention, SurnameResearch, WebPersonCard

main.log.disabled = True

MENTION = EntityMention(name="נעם בר-לב", kind="person", context="תמונה ליועצת בכירה לראש הממשלה")
RESEARCH = SurnameResearch(notes="...", sources=[("https://g/1", "Ynet"), ("https://g/2", "Bad")])
PAGES = {"https://g/1": ("https://www.ynet.co.il/a", "x" * 400), "https://g/2": None}


class WebPersonTests(unittest.IsolatedAsyncioTestCase):
    def make_translator(self, card):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.dir.cleanup)
        translator = main.Translator.__new__(main.Translator)
        translator.entity_profiles = EntityProfileSource(Path(self.dir.name) / "cache.db")
        self.addCleanup(translator.entity_profiles._cache.close)
        translator.gemini = SimpleNamespace(
            person_research=AsyncMock(return_value=RESEARCH),
            web_person_card=AsyncMock(return_value=card),
        )
        return translator

    async def test_card_is_built_from_downloaded_sources_and_cached(self):
        card = WebPersonCard(found=True, name_russian="Ноам Бар-Лев", role="старший советник премьер-министра",
                             facts=["Возглавит медийный штаб"], sources=[0])
        translator = self.make_translator(card)
        with patch.object(main, "fetch_source_text", side_effect=PAGES.get):
            profile = await translator.web_person_profile(MENTION)
            again = await translator.web_person_profile(MENTION)

        self.assertEqual(profile.name, "Ноам Бар-Лев")
        self.assertTrue(profile.qid.startswith("web-"))
        self.assertNotIn(":", profile.qid)
        self.assertIn('<a href="https://www.ynet.co.il/a">Ynet</a>', profile.html)
        self.assertIn("собрана ИИ", profile.html)
        self.assertEqual(again, profile)
        translator.gemini.person_research.assert_awaited_once()
        # В карточку уходят только скачанные тексты.
        self.assertEqual(translator.gemini.web_person_card.await_args.args[2], [("Ynet", "x" * 400)])

    async def test_not_found_is_cached_and_surname_alone_is_skipped(self):
        translator = self.make_translator(WebPersonCard(found=False))
        with patch.object(main, "fetch_source_text", side_effect=PAGES.get):
            self.assertIsNone(await translator.web_person_profile(MENTION))
            self.assertIsNone(await translator.web_person_profile(MENTION))
            self.assertIsNone(await translator.web_person_profile(EntityMention(name="גולן", kind="person")))
        translator.gemini.person_research.assert_awaited_once()

    async def test_search_error_is_not_cached(self):
        translator = self.make_translator(WebPersonCard(found=False))
        translator.gemini.person_research = AsyncMock(side_effect=[RuntimeError("429"), RESEARCH])
        with patch.object(main, "fetch_source_text", side_effect=PAGES.get):
            self.assertIsNone(await translator.web_person_profile(MENTION))
            await translator.web_person_profile(MENTION)
        self.assertEqual(translator.gemini.person_research.await_count, 2)


if __name__ == "__main__":
    unittest.main()
