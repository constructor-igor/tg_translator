import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from gemini_ai import (
    EntityMention,
    EntityMentions,
    EntitySentiment,
    EntitySentiments,
    Gemini,
)


class GeminiEntityTests(unittest.IsolatedAsyncioTestCase):
    def make_gemini(self, parsed):
        generate_content = AsyncMock(return_value=SimpleNamespace(parsed=parsed, text="{}"))
        gemini = Gemini.__new__(Gemini)
        gemini.model = "test-model"
        gemini.client = SimpleNamespace(
            aio=SimpleNamespace(
                models=SimpleNamespace(generate_content=generate_content),
            ),
        )
        return gemini, generate_content

    async def test_entity_extraction_deduplicates_names_and_rejects_unknown_kinds(self):
        gemini, _ = self.make_gemini(EntityMentions(entities=[
            EntityMention(name="Person", kind="person"),
            EntityMention(name=" Person ", kind="person"),
            EntityMention(name="Unknown", kind="private"),
        ]))

        entities = await gemini.extract_entities("source text")

        self.assertEqual([(entity.name, entity.kind) for entity in entities], [("Person", "person")])

    async def test_sentiment_keeps_only_requested_entities_and_valid_scores(self):
        gemini, _ = self.make_gemini(EntitySentiments(sentiments=[
            EntitySentiment(name="Person", score=72),
            EntitySentiment(name="Other", score=95),
            EntitySentiment(name="Person", score=101),
        ]))

        scores = await gemini.score_entity_sentiment(
            "source text", [EntityMention(name="Person", kind="person")])

        self.assertEqual(scores, {"person": 72})


if __name__ == "__main__":
    unittest.main()
