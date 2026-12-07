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
from gemini_ai import ImageText

main.log.disabled = True


class ImageTextTests(unittest.IsolatedAsyncioTestCase):
    def test_single_image_block_is_separate_quote(self):
        html = main.with_image_texts("Перевод подписи", ["Ликуд 24\n<Яшар> 21"])
        self.assertEqual(
            html,
            "Перевод подписи\n\n🖼 <b>Текст на картинке:</b>\n<blockquote>Ликуд 24\n&lt;Яшар&gt; 21</blockquote>",
        )

    def test_numbered_blocks_and_no_caption(self):
        html = main.with_image_texts("", ["один", "два"])
        self.assertTrue(html.startswith("🖼 <b>Текст на картинке 1:</b>"))
        self.assertIn("🖼 <b>Текст на картинке 2:</b>\n<blockquote>два</blockquote>", html)

    async def test_read_image_texts_skips_russian_empty_and_errors(self):
        translator = main.Translator.__new__(main.Translator)
        translator.source = SimpleNamespace(username="amitsegal", id=1)
        translator.notify = AsyncMock()
        translator.gemini = SimpleNamespace(image_text=AsyncMock(side_effect=[
            ImageText(has_text=True, language="he", original="שלום", russian="Привет"),
            ImageText(has_text=True, language="ru", original="Привет", russian="Привет"),
            ImageText(has_text=False),
            RuntimeError("boom"),
        ]))
        photos = [(SimpleNamespace(id=i), f"{i}.jpg") for i in range(4)]

        texts = await translator.read_image_texts(photos)

        self.assertEqual(texts, ["Привет"])
        translator.notify.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
