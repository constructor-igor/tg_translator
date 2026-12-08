import unittest
from unittest.mock import patch

from entity_profiles import EntityProfileSource


class EntityProfileSourceTests(unittest.TestCase):
    def setUp(self):
        self.source = EntityProfileSource()

    def test_only_public_people_with_wikipedia_pages_are_eligible(self):
        public_person = {
            "claims": {"P31": [{"mainsnak": {"snaktype": "value", "datavalue": {
                "value": {"id": "Q5"},
            }}}]},
            "sitelinks": {"hewiki": {"url": "https://he.wikipedia.org/wiki/Example"}},
        }
        private_person = {
            **public_person,
            "sitelinks": {},
        }

        self.assertTrue(self.source._is_public_entity(public_person, "person", {}))
        self.assertFalse(self.source._is_public_entity(private_person, "person", {}))

    def test_public_organization_is_recognized_from_its_wikidata_type(self):
        organization = {
            "claims": {"P31": [{"mainsnak": {"snaktype": "value", "datavalue": {
                "value": {"id": "Q43229"},
            }}}]},
            "sitelinks": {"enwiki": {"url": "https://en.wikipedia.org/wiki/Example"}},
        }
        types = {
            "Q43229": {"labels": {"en": {"value": "organization"}}, "descriptions": {}},
        }

        self.assertTrue(self.source._is_public_entity(organization, "organization", types))

    def test_historical_people_are_rejected(self):
        def person(birth):
            return {
                "claims": {
                    "P31": [{"mainsnak": {"snaktype": "value", "datavalue": {"value": {"id": "Q5"}}}}],
                    "P569": [{"mainsnak": {"snaktype": "value", "datavalue": {"value": {"time": birth}}}}],
                },
                "sitelinks": {"hewiki": {"url": "https://he.wikipedia.org/wiki/Example"}},
            }

        self.assertFalse(self.source._is_public_entity(person("+0880-00-00T00:00:00Z"), "person", {}))  # Папа Ландон
        self.assertTrue(self.source._is_public_entity(person("+1930-04-05T00:00:00Z"), "person", {}))

    def test_surname_only_person_is_not_searched_unless_known(self):
        with patch.object(self.source, "_search") as search, \
                patch.object(self.source, "_get_items", return_value={}) as get_items:
            self.assertIsNone(self.source._lookup("שרעבי", "person"))
            search.assert_not_called()
            get_items.assert_not_called()

            self.source._lookup("הרב לנדו", "person")
            search.assert_not_called()
            get_items.assert_called_once()
            self.assertEqual(get_items.call_args.args[0], {"Q6637865"})

    def test_landau_spellings_map_to_rabbi_dov_lando(self):
        for name in ("לנדו", "הרב לנדו", "מרן הרב לנדו", "דב לנדו"):
            self.assertEqual(EntityProfileSource.known_qid(name), "Q6637865")
        self.assertIsNone(EntityProfileSource.known_qid("לנדאו"))  # Узи Ландау — другой человек

    def test_quote_marks_do_not_break_known_names(self):
        for name in ('ישראל כ"ץ', "ישראל כ״ץ", "ישראל כץ"):
            self.assertEqual(EntityProfileSource.known_qid(name), "Q487304")
        self.assertEqual(EntityProfileSource.known_qid("האדמו״ר מגור"), "Q2566141")
        self.assertEqual(EntityProfileSource.known_qid("טרופר"), "Q6940081")
        self.assertIsNone(EntityProfileSource.known_qid("כהנא"))
        self.assertIsNone(EntityProfileSource.known_qid("הירש"))

    def test_photo_license_is_a_real_link(self):
        item = {
            "id": "Q100", "labels": {"ru": {"value": "Тестовый политик"}},
            "descriptions": {"ru": {"value": "Политик"}},
            "sitelinks": {"hewiki": {"url": "https://he.wikipedia.org/wiki/Example"}},
            "claims": {"P31": [{"mainsnak": {"snaktype": "value", "datavalue": {"value": {"id": "Q5"}}}}]},
        }
        with (
            patch.object(self.source, "_search", return_value={"Q100"}),
            patch.object(self.source, "_get_items", side_effect=[{"Q100": item}, {}]),
            patch.object(self.source, "_licensed_photo", return_value=(
                "https://upload.wikimedia.org/x.jpg", "https://commons.wikimedia.org/wiki/File:X.jpg",
                "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0", "A & B")),
        ):
            profile = self.source._lookup("Тестовый политик", "person")
        self.assertIn('(Лицензия: <a href="https://creativecommons.org/licenses/by-sa/4.0">CC BY-SA 4.0</a>; '
                      "автор: A &amp; B)", profile.html)
        self.assertNotIn("&lt;a", profile.html)

    def test_only_reusable_photo_licenses_are_accepted(self):
        self.assertTrue(self.source._license_allowed("CC BY-SA 4.0"))
        self.assertTrue(self.source._license_allowed("Public domain"))
        self.assertFalse(self.source._license_allowed("CC BY-NC 4.0"))
        self.assertFalse(self.source._license_allowed("CC BY-ND 4.0"))

    def test_attribution_required_licenses_need_an_author(self):
        response = {
            "query": {"pages": {"1": {"imageinfo": [{
                "thumburl": "https://upload.wikimedia.org/example.jpg",
                "descriptionurl": "https://commons.wikimedia.org/wiki/File:Example.jpg",
                "extmetadata": {
                    "LicenseShortName": {"value": "CC BY 4.0"},
                    "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/4.0/"},
                    "Artist": {"value": ""},
                },
            }]}}},
        }
        with patch.object(self.source, "_api_json", return_value=response):
            self.assertIsNone(self.source._licensed_photo({
                "P18": [{"mainsnak": {"datavalue": {"value": "Example.jpg"}}}],
            }))

    def test_family_claims_without_references_are_not_used(self):
        claims = {
            "P26": [
                {"mainsnak": {"snaktype": "value", "datavalue": {"value": {"id": "Q1"}}}},
                {"references": [{}], "mainsnak": {
                    "snaktype": "value", "datavalue": {"value": {"id": "Q2"}},
                }},
            ],
        }

        self.assertEqual(self.source._claim_ids(claims, "P26"), ["Q2"])

    def test_politician_profile_includes_party_and_only_referenced_family(self):
        def claim(qid, referenced=True):
            statement = {
                "mainsnak": {
                    "snaktype": "value",
                    "datavalue": {"value": {"id": qid}},
                },
            }
            if referenced:
                statement["references"] = [{}]
            return statement

        item = {
            "id": "Q100",
            "labels": {"ru": {"value": "Тестовый политик"}},
            "descriptions": {"ru": {"value": "Политик"}},
            "sitelinks": {
                "hewiki": {"url": "https://he.wikipedia.org/wiki/Example"},
            },
            "claims": {
                "P31": [claim("Q5", referenced=False)],
                "P106": [claim("Q82955")],
                "P102": [claim("Q200")],
                "P26": [claim("Q300")],
                "P25": [claim("Q400", referenced=False)],
            },
        }
        labels = {
            "Q5": {"labels": {"en": {"value": "human"}}, "descriptions": {}},
            "Q82955": {"labels": {"ru": {"value": "политик"}}, "descriptions": {}},
            "Q200": {"labels": {"ru": {"value": "Партия примера"}}, "descriptions": {}},
            "Q300": {"labels": {"ru": {"value": "Супруг(а)"}}, "descriptions": {}},
            "Q400": {"labels": {"ru": {"value": "Родитель без источника"}}, "descriptions": {}},
        }
        with (
            patch.object(self.source, "_search", return_value={"Q100"}),
            patch.object(self.source, "_get_items", side_effect=[{"Q100": item}, labels]) as get_items,
            patch.object(self.source, "_licensed_photo", return_value=(
                "https://upload.wikimedia.org/example.jpg",
                "https://commons.wikimedia.org/wiki/File:Example.jpg",
                "CC BY 4.0",
                "https://creativecommons.org/licenses/by/4.0/",
                "Автор",
            )),
        ):
            profile = self.source._lookup("Тестовый политик", "person")

        self.assertIsNotNone(profile)
        get_items.assert_any_call({"Q100"}, "labels|descriptions|claims|sitelinks/urls")
        self.assertIn("Партия примера", profile.html)
        self.assertIn("Супруг(а)", profile.html)
        self.assertNotIn("Родитель без источника", profile.html)


if __name__ == "__main__":
    unittest.main()
