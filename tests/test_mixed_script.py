import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from gemini_ai import Gemini, mixed_script_words


class MixedScriptTests(unittest.IsolatedAsyncioTestCase):
    def test_detects_hebrew_letter_inside_russian_word(self):
        self.assertEqual(mixed_script_words("Ашер и Гольдקнопф утвердят назначение?"), ["Гольдקнопф"])
        self.assertEqual(mixed_script_words("Гольдкнопф (גולדקנופף) и Ашер"), [])

    async def test_translation_is_requested_again(self):
        generate_content = AsyncMock(side_effect=[
            SimpleNamespace(text="Ашер и Гольдקнопф утвердят назначение?"),
            SimpleNamespace(text="Ашер и Гольдкнопф утвердят назначение?"),
        ])
        gemini = Gemini.__new__(Gemini)
        gemini.model = "test-model"
        gemini.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))

        out = await gemini.translate_html("אשר וגולדקנופף יאשרו את המינוי?")

        self.assertEqual(out, "Ашер и Гольдкнопф утвердят назначение?")
        self.assertEqual(generate_content.await_count, 2)
        prompt = generate_content.await_args_list[0].kwargs["config"].system_instruction
        self.assertIn("יאח״ה", prompt)
        self.assertIn("Lahav 433 unit", prompt)
        self.assertIn("standalone organization named ЯХАХ", prompt)
        self.assertIn("מבצע עם כלביא", prompt)
        self.assertIn("Операция „Народ как лев“", prompt)
        self.assertIn("Эм калвиа", prompt)

    async def test_empty_translation_is_retried(self):
        generate_content = AsyncMock(side_effect=[
            SimpleNamespace(text=" \n"),
            SimpleNamespace(text="Перевод."),
        ])
        gemini = Gemini.__new__(Gemini)
        gemini.model = "test-model"
        gemini.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))

        with patch("gemini_ai.asyncio.sleep", new_callable=AsyncMock):
            out = await gemini.translate_html("מקור.")

        self.assertEqual(out, "Перевод.")
        self.assertEqual(generate_content.await_count, 2)


if __name__ == "__main__":
    unittest.main()
