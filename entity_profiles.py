import asyncio
import html
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from urllib.parse import quote, urlencode, urlsplit
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gemini_ai import EntityMention


_WIKIDATA_API = "www.wikidata.org"
_COMMONS_API = "commons.wikimedia.org"
_ORGANIZATION_PROPERTIES = {"P112", "P127", "P159", "P452", "P463", "P749"}
_ORGANIZATION_TERMS = (
    "organization", "organisation", "company", "business", "political party",
    "political organization", "university", "institution", "agency", "association",
    "corporation", "foundation", "school", "museum", "sports team", "nonprofit", "non-profit",
    "организац", "компани", "партия", "университет", "учреждени", "предприяти", "фонд", "музей",
    "ארגון", "חברה", "מפלגה",
)
_POLITICAL_ROLE_TERMS = (
    "politician", "president", "prime minister", "member of parliament", "minister",
    "mayor", "senator", "governor", "political leader", "политик", "президент",
    "премьер-министр", "министр", "депутат", "ראש הממשלה", "נשיא", "חבר הכנסת", "שר",
)


# Известные политики: фамилия или полное имя на иврите → запись Wikidata. Так упоминания только по фамилии
# («איזנקוט») находят нужного человека без поиска. Неоднозначные фамилии (פרץ, עבאס) — только полным именем.
KNOWN_PEOPLE = {
    "Q796885": ("איזנקוט", "גדי איזנקוט"),
    "Q43723": ("נתניהו", "בנימין נתניהו", "ביבי"),
    "Q1396120": ("לפיד", "יאיר לפיד"),
    "Q557436": ("גנץ", "בני גנץ"),
    "Q39318": ("בנט", "נפתלי בנט"),
    "Q58311": ("ליברמן", "אביגדור ליברמן"),
    "Q18759744": ("סמוטריץ'", "בצלאל סמוטריץ'"),
    "Q12403861": ("בן גביר", "איתמר בן גביר"),
    "Q2670985": ("דרעי", "אריה דרעי"),
    "Q113045208": ("גולדקנופף", "יצחק גולדקנופף"),
    "Q983258": ("הרצוג", "יצחק הרצוג", "הנשיא הרצוג"),
    "Q2330458": ("לוין", "יריב לוין"),
    "Q1711779": ("אדלשטיין", "יולי אדלשטיין"),
    "Q569975": ("יאיר גולן",),
    "Q966349": ("סער", "גדעון סער"),
    "Q110612168": ("בהרב-מיארה", "גלי בהרב-מיארה"),
    "Q472117": ("עמיר פרץ",),
    "Q62394296": ("מנסור עבאס",),
    "Q2386604": ("גפני", "משה גפני"),
    "Q3593944": ("סטרוק", "אורית סטרוק"),
    "Q723506": ("גלנט", "יואב גלנט"),
    "Q487304": ("ישראל כ\"ץ", "השר כ\"ץ"),  # «כ"ץ» без имени может быть и Хаимом Кацем; кавычки при сравнении не важны
    "Q2420712": ("טיבי", "אחמד טיבי"),
    # Рав Дов Ландо, лидер литовских харедим. Без этой записи «לנדו» находился как Папа Ландон (Q104798).
    # Узи Ландау пишется иначе — לנדאו.
    "Q6637865": ("לנדו", "הרב לנדו", "מרן הרב לנדו", "דב לנדו", "דוב לנדו", "הרב דב לנדו", "הרב דוב לנדו"),
    # Рав Моше Гилель Гирш (второй лидер литовцев). «הירש» без «הרב» — слишком распространённая фамилия.
    "Q6621930": ("הרב הירש", "מרן הרב הירש", "משה הלל הירש", "הרב משה הלל הירש"),
    "Q2566141": ("האדמו\"ר מגור", "יעקב אריה אלתר", "הרבי מגור"),
    "Q6940081": ("טרופר", "חילי טרופר"),
    "Q1391548": ("פרוש", "מאיר פרוש", "השר פרוש"),  # в нынешнем Кнессете «פרוש» — Меир Поруш
    "Q141911313": ("שטארק", "אליקים שטארק"),
    "Q60951122": ("מתן כהנא",),  # «כהנא» без имени может быть Меиром Кахане
    "Q3594005": ("רוזין", "מיכל רוזין"),
    # Яаков Ашер («Дегель ха-Тора»). Без этой записи «אשר» находился как певец Ашер (Q165911).
    "Q2899261": ("אשר", "יעקב אשר", "ח\"כ אשר", "השר אשר"),
}

# Персоны, родившиеся раньше, — исторические (папы, цари и т.п.): в постах о политике это всегда ошибка поиска.
MIN_BIRTH_YEAR = 1850

CACHE_TTL_DAYS = 30  # найденная справка
CACHE_MISS_TTL_DAYS = 7  # «не найдено» — перепроверяем чаще: в Wikidata могут появиться данные


class ProfileCache:
    """Кэш справок в SQLite: имя → справка (или «не найдено»), чтобы не ходить в Wikidata повторно."""

    def __init__(self, path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS profiles (kind TEXT NOT NULL, name_key TEXT NOT NULL, "
            "profile TEXT, saved_ts REAL NOT NULL, PRIMARY KEY (kind, name_key))"
        )
        self._db.commit()

    def get(self, kind: str, name_key: str):
        """(True, справка или None) если в кэше и не устарело, иначе (False, None)."""
        with self._lock:
            row = self._db.execute(
                "SELECT profile, saved_ts FROM profiles WHERE kind=? AND name_key=?", (kind, name_key)
            ).fetchone()
        if row is None:
            return False, None
        profile_json, saved_ts = row
        ttl = CACHE_TTL_DAYS if profile_json else CACHE_MISS_TTL_DAYS
        if time.time() - saved_ts > ttl * 86400:
            return False, None
        return True, EntityProfile(**json.loads(profile_json)) if profile_json else None

    def close(self):
        with self._lock:
            self._db.close()

    def put(self, kind: str, name_key: str, profile: "EntityProfile | None"):
        profile_json = json.dumps(asdict(profile), ensure_ascii=False) if profile else None
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO profiles VALUES (?, ?, ?, ?)",
                (kind, name_key, profile_json, time.time()),
            )
            self._db.commit()


@dataclass(frozen=True)
class EntityProfile:
    qid: str
    name: str
    kind: str
    html: str
    source_url: str
    photo_url: str | None
    photo_page_url: str | None
    photo_license: str | None
    photo_license_url: str | None
    photo_credit: str


_KNOWN_BY_NAME: dict[str, str] = {}


class EntityProfileSource:
    def __init__(self, cache_path=None):
        self._cache = ProfileCache(cache_path) if cache_path else None

    def cached(self, kind: str, name: str):
        """(True, справка или None), если есть свежая запись в кэше, иначе (False, None)."""
        return self._cache.get(kind, self._normalize(name)) if self._cache else (False, None)

    def remember(self, kind: str, name: str, profile: "EntityProfile | None"):
        if self._cache is not None:
            self._cache.put(kind, self._normalize(name), profile)

    async def lookup(self, mention: EntityMention) -> EntityProfile | None:
        return await asyncio.to_thread(self._cached_lookup, mention.name, mention.kind)

    def _cached_lookup(self, name: str, kind: str) -> EntityProfile | None:
        name_key = self._normalize(name)
        if self._cache is not None:
            found, profile = self._cache.get(kind, name_key)
            known = self.known_qid(name) if kind == "person" else None
            # Запись в KNOWN_PEOPLE важнее кэша: в кэше может лежать ошибка, найденная до её добавления.
            if found and not (known and profile is not None and profile.qid != known):
                return profile
        profile = self._lookup(name, kind)  # ошибки сети не кэшируются — пробуем в следующий раз
        if self._cache is not None:
            self._cache.put(kind, name_key, profile)
        return profile

    @classmethod
    def known_qid(cls, name: str) -> str | None:
        if not _KNOWN_BY_NAME:
            for qid, names in KNOWN_PEOPLE.items():
                for known_name in names:
                    _KNOWN_BY_NAME[cls._normalize(known_name)] = qid
        return _KNOWN_BY_NAME.get(cls._normalize(name))

    @lru_cache(maxsize=256)
    def _lookup(self, name: str, kind: str) -> EntityProfile | None:
        known = self.known_qid(name) if kind == "person" else None
        if kind == "person" and not known and len(self._normalize(name).split()) < 2:
            # Одна фамилия неоднозначна (לנדו → Папа Ландон): ищем только полное имя или известных из KNOWN_PEOPLE.
            return None
        candidates = {known} if known else self._search(name)
        if not candidates:
            return None

        items = self._get_items(candidates, "labels|descriptions|claims|sitelinks/urls")
        relevant_props = ("P31", "P106", "P102", "P39", "P26", "P22", "P25",
                          "P3373", "P17", "P452")
        related_ids = {
            value_id
            for item in items.values()
            for prop in relevant_props
            for value_id in self._claim_ids(
                item.get("claims", {}), prop, require_reference=prop != "P31")
        }
        labels = self._get_items(related_ids, "labels|descriptions") if related_ids else {}
        eligible = [
            item for item in items.values()
            if self._is_public_entity(item, kind, labels)
        ]
        if len(eligible) != 1:
            return None

        item = eligible[0]
        qid = item["id"]
        claims = item.get("claims", {})

        name_label = self._localized(item.get("labels", {})) or name
        description = self._localized(item.get("descriptions", {}))
        has_factual_info = bool(description)
        lines = [f"<b>{html.escape(name_label)}</b>"]
        if description:
            lines.append(html.escape(description))

        if kind == "person":
            occupations = self._claim_labels(claims, "P106", labels)
            parties = self._claim_labels(claims, "P102", labels)
            roles = self._claim_labels(claims, "P39", labels)
            if occupations:
                has_factual_info = True
                lines.append(f"<b>Род деятельности:</b> {html.escape(', '.join(occupations[:4]))}")
            is_politician = (
                "Q82955" in self._claim_ids(claims, "P106")
                or bool(parties)
                or any(term in " ".join(roles).casefold() for term in _POLITICAL_ROLE_TERMS)
            )
            if is_politician:
                party_text = ", ".join(parties) if parties else "не указана в источнике"
                lines.append(f"<b>Партия:</b> {html.escape(party_text)}")
                has_factual_info = has_factual_info or bool(parties)

            family = []
            for prop, label in (("P26", "Супруг(а)"), ("P22", "Отец"),
                                ("P25", "Мать"), ("P3373", "Братья/сёстры")):
                values = self._claim_labels(claims, prop, labels)
                if values:
                    has_factual_info = True
                    family.append(f"{label}: {', '.join(values[:4])}")
            family_text = "; ".join(family) or "подтверждённые публичные сведения не найдены"
            lines.append(f"<b>Семья:</b> {html.escape(family_text)}")
        else:
            for prop, label in (("P452", "Сфера деятельности"), ("P17", "Страна")):
                values = self._claim_labels(claims, prop, labels)
                if values:
                    has_factual_info = True
                    lines.append(f"<b>{label}:</b> {html.escape(', '.join(values[:4]))}")

        if not has_factual_info:
            return None
        source_url = f"https://www.wikidata.org/wiki/{qid}"
        lines.append(f'<a href="{source_url}">Источник сведений: Wikidata</a>')
        photo = self._licensed_photo(claims)
        if photo is None:
            photo_url = photo_page_url = license_name = license_url = None
            credit = ""
        else:
            photo_url, photo_page_url, license_name, license_url, credit = photo
            license_html = html.escape(license_name)
            if self._is_creative_commons_url(license_url):
                license_html = f'<a href="{html.escape(license_url, quote=True)}">{license_html}</a>'
            attribution = f"Лицензия: {license_html}"  # license_html уже экранирован и может быть ссылкой
            if credit:
                attribution += f"; автор: {html.escape(credit)}"
            lines.append(
                f'<a href="{html.escape(photo_page_url, quote=True)}">Фото: Wikimedia Commons</a> '
                f"({attribution})"
            )
        return EntityProfile(
            qid=qid,
            name=name_label,
            kind=kind,
            html="\n".join(lines),
            source_url=source_url,
            photo_url=photo_url,
            photo_page_url=photo_page_url,
            photo_license=license_name,
            photo_license_url=license_url,
            photo_credit=credit,
        )

    def wikipedia_texts(self, qid: str, max_chars: int = 12000) -> dict[str, tuple[str, str]]:
        """Тексты статей Википедии о записи (he/ru/en): язык -> (url статьи, текст без разметки)."""
        item = self._get_items([qid], "sitelinks").get(qid, {})
        texts = {}
        for lang in ("he", "ru", "en"):
            title = item.get("sitelinks", {}).get(f"{lang}wiki", {}).get("title")
            if not title:
                continue
            payload = self._api_json(f"{lang}.wikipedia.org", {
                "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title,
            })
            for page in payload.get("query", {}).get("pages", {}).values():
                text = (page.get("extract") or "").strip()
                if text:
                    url = f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
                    texts[lang] = (url, text[:max_chars])
        return texts

    def _search(self, name: str) -> set[str]:
        normalized = self._normalize(name)
        results = set()
        for language in ("he", "ru", "en"):
            payload = self._api_json(_WIKIDATA_API, {
                "action": "wbsearchentities",
                "search": name,
                "language": language,
                "uselang": language,
                "type": "item",
                "limit": 10,
            })
            for entry in payload.get("search", []):
                match_text = entry.get("match", {}).get("text", "")
                label = entry.get("label", "")
                if normalized in {self._normalize(match_text), self._normalize(label)}:
                    qid = entry.get("id", "")
                    if re.fullmatch(r"Q\d+", qid):
                        results.add(qid)
            if results:
                break
        return results

    def _is_public_entity(self, item: dict, kind: str, type_items: dict) -> bool:
        if not any(
            ".wikipedia.org/" in link.get("url", "")
            for link in item.get("sitelinks", {}).values()
        ):
            return False
        claims = item.get("claims", {})
        instance_ids = self._claim_ids(claims, "P31", require_reference=False)
        is_person = "Q5" in instance_ids
        if kind == "person":
            birth_year = self._birth_year(claims)
            return is_person and (birth_year is None or birth_year >= MIN_BIRTH_YEAR)
        if is_person:
            return False
        type_text = " ".join(
            self._localized(type_items.get(qid, {}).get("labels", {}))
            + " "
            + self._localized(type_items.get(qid, {}).get("descriptions", {}))
            for qid in instance_ids
        ).casefold()
        has_org_type = any(term in type_text for term in _ORGANIZATION_TERMS)
        has_org_properties = any(claims.get(prop) for prop in _ORGANIZATION_PROPERTIES)
        return has_org_type or has_org_properties

    def _licensed_photo(self, claims: dict):
        files = []
        for statement in claims.get("P18", []):
            value = statement.get("mainsnak", {}).get("datavalue", {}).get("value")
            if isinstance(value, str) and value:
                files.append(value)
        for file_name in files[:3]:
            payload = self._api_json(_COMMONS_API, {
                "action": "query",
                "titles": f"File:{file_name}",
                "prop": "imageinfo",
                "iiprop": "url|extmetadata",
                "iiurlwidth": 1000,
            })
            pages = payload.get("query", {}).get("pages", {})
            for page in pages.values():
                image_info = (page.get("imageinfo") or [{}])[0]
                metadata = image_info.get("extmetadata", {})
                license_name = self._metadata_text(metadata, "LicenseShortName")
                if not self._license_allowed(license_name):
                    continue
                photo_url = image_info.get("thumburl") or image_info.get("url")
                page_url = image_info.get("descriptionurl")
                if not self._is_commons_upload_url(photo_url) or not self._is_commons_page_url(page_url):
                    continue
                license_url = self._metadata_text(metadata, "LicenseUrl")
                credit = (self._metadata_text(metadata, "Artist")
                          or self._metadata_text(metadata, "Credit"))
                if re.match(r"^CC\s*BY(?:-SA)?\b", license_name, re.IGNORECASE) and not credit:
                    continue
                return photo_url, page_url, license_name, license_url, credit
        return None

    @staticmethod
    def _claim_ids(claims: dict, prop: str, require_reference: bool = True) -> list[str]:
        values = []
        for statement in claims.get(prop, []):
            if require_reference and not statement.get("references"):
                continue
            snak = statement.get("mainsnak", {})
            if snak.get("snaktype") != "value":
                continue
            value = snak.get("datavalue", {}).get("value", {})
            qid = value.get("id") if isinstance(value, dict) else None
            if qid and re.fullmatch(r"Q\d+", qid) and qid not in values:
                values.append(qid)
        return values

    @staticmethod
    def _birth_year(claims: dict) -> int | None:
        """Самый ранний год рождения (P569); None, если не указан."""
        years = []
        for statement in claims.get("P569", []):
            snak = statement.get("mainsnak", {})
            value = snak.get("datavalue", {}).get("value", {}) if snak.get("snaktype") == "value" else {}
            match = re.match(r"([+-]\d+)-", value.get("time", "") if isinstance(value, dict) else "")
            if match:
                years.append(int(match.group(1)))
        return min(years) if years else None

    def _claim_labels(self, claims: dict, prop: str, labels: dict) -> list[str]:
        return [
            self._localized(labels.get(qid, {}).get("labels", {})) or qid
            for qid in self._claim_ids(claims, prop)
        ]

    @staticmethod
    def _localized(values: dict) -> str:
        for language in ("ru", "he", "en"):
            value = values.get(language, {}).get("value")
            if value:
                return value
        return ""

    def _get_items(self, qids, props: str) -> dict:
        qids = sorted(qid for qid in qids if re.fullmatch(r"Q\d+", qid))
        if not qids:
            return {}
        payload = self._api_json(_WIKIDATA_API, {
            "action": "wbgetentities",
            "ids": "|".join(qids[:50]),
            "languages": "ru|he|en",
            "props": props,
        })
        return payload.get("entities", {})

    @staticmethod
    def _normalize(value: str) -> str:
        # Кавычки внутри слова убираем без пробела: כ"ץ = כ״ץ = כץ, האדמו"ר = האדמור.
        value = re.sub(r"[\"'׳״`’‘”“]", "", value)
        return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)).strip().casefold()

    @staticmethod
    def _metadata_text(metadata: dict, key: str) -> str:
        value = metadata.get(key, {}).get("value", "")
        return html.unescape(re.sub(r"<[^>]+>", "", value)).strip()

    @staticmethod
    def _license_allowed(name: str) -> bool:
        if re.search(r"\b(?:NC|ND)\b", name, re.IGNORECASE):
            return False
        return bool(
            re.match(r"^(?:CC0\b|CC\s*BY(?:-SA)?(?:\s|$)|Public domain\b)", name, re.IGNORECASE)
        )

    @staticmethod
    def _is_commons_upload_url(value: str | None) -> bool:
        if not value:
            return False
        parsed = urlsplit(value)
        return parsed.scheme == "https" and parsed.hostname in {"upload.wikimedia.org", "thumb.wikimedia.org"}

    @staticmethod
    def _is_commons_page_url(value: str | None) -> bool:
        if not value:
            return False
        parsed = urlsplit(value)
        return parsed.scheme == "https" and parsed.hostname == "commons.wikimedia.org"

    @staticmethod
    def _is_creative_commons_url(value: str | None) -> bool:
        if not value:
            return False
        parsed = urlsplit(value)
        return parsed.scheme == "https" and parsed.hostname == "creativecommons.org"

    @staticmethod
    def _api_json(host: str, params: dict) -> dict:
        params["format"] = "json"
        params["maxlag"] = 5
        url = f"https://{host}/w/api.php?{urlencode(params)}"
        for attempt in range(3):
            request = Request(
                url,
                headers={"User-Agent": user_agent()},
            )
            try:
                with urlopen(request, timeout=20) as response:
                    data = response.read(4 * 1024 * 1024 + 1)
                break
            except HTTPError as error:
                if error.code not in {429, 503} or attempt == 2:
                    raise
                retry_after = error.headers.get("Retry-After")
                try:
                    delay = min(float(retry_after), 10) if retry_after else 2 ** (attempt + 1)
                except ValueError:
                    delay = 2 ** (attempt + 1)
                time.sleep(delay)
        if len(data) > 4 * 1024 * 1024:
            raise ValueError(f"Wikimedia API response from {host} is too large")
        return json.loads(data)


def user_agent() -> str:
    """User-Agent по правилам Wikimedia: имя бота и публичный контакт (ссылка на канал из TARGET_LINK)."""
    contact = os.environ.get("TARGET_LINK", "").strip()
    details = f"{contact}; public figures lookup" if contact else "public figures lookup"
    return f"AmitSegalRuTranslator/1.0 ({details})"


def download_photo(url: str) -> tuple[bytes, str]:
    if not EntityProfileSource._is_commons_upload_url(url):
        raise ValueError("Photo URL is not a Wikimedia Commons upload URL")
    request = Request(url, headers={"User-Agent": user_agent()})
    with urlopen(request, timeout=25) as response:
        content_type = response.headers.get_content_type()
        data = response.read(8 * 1024 * 1024 + 1)
    if not content_type.startswith("image/"):
        raise ValueError(f"Wikimedia returned a non-image content type: {content_type}")
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Wikimedia profile photo exceeds 8 MB")
    suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(content_type, ".img")
    return data, suffix
