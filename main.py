"""Авто-перевод постов Telegram-канала на русский (текст + видео с вшитыми субтитрами).

Запуск:
    python main.py                 # слушать новые посты и публиковать в TARGET_CHANNEL
    python main.py --dry-run       # публиковать в «Избранное» (для проверки)
    python main.py --backfill 3    # сразу обработать 3 последних поста, потом слушать
"""
import argparse
import asyncio
import html as htmlmod
import json
import logging
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, time as datetime_time, timedelta, timezone
from urllib.parse import urlsplit
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from telethon import TelegramClient, events
from telethon.tl.types import MessageMediaWebPage

from entity_profiles import EntityProfile, EntityProfileSource, download_photo
import video
from gemini_ai import WORD_REPEAT_DAYS, EntityMention, Gemini, Segment, TeaserCheck, clean_segments, to_srt

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")           # свои секреты (необязательно)
load_dotenv(BASE / "settings.env")   # настройки без секретов

# Ключи, которых нет в .env, берём из config.json ModiinBot (там уже есть Telegram API и Gemini)
MODIINBOT_CONFIG = Path(os.getenv("MODIINBOT_CONFIG", r"D:\ig\myprojects\github\ModiinBot\config.json"))
if MODIINBOT_CONFIG.exists():
    _cfg = json.loads(MODIINBOT_CONFIG.read_text(encoding="utf-8"))
    for _name, _value in (("TG_API_ID", _cfg.get("telegram", {}).get("api_id")),
                          ("TG_API_HASH", _cfg.get("telegram", {}).get("api_hash")),
                          ("GEMINI_API_KEY", _cfg.get("AI", {}).get("gemini_api_key"))):
        if _value and not os.getenv(_name):
            os.environ[_name] = str(_value)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def env(name, default=None, required=False):
    v = os.getenv(name, default)
    if required and not v:
        sys.exit(f"Не задан {name}: впиши в settings.env (или ключ в .env / ModiinBot config.json)")
    return v


API_ID = int(env("TG_API_ID", required=True))
API_HASH = env("TG_API_HASH", required=True)
SOURCE = env("SOURCE_CHANNEL", required=True)
TARGET = env("TARGET_CHANNEL", "")
GEMINI_KEY = env("GEMINI_API_KEY", required=True)
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-2.5-flash")
EVENING_MODEL = env("EVENING_MODEL", "gemini-3.8-flash")  # слово и факт дня
IMAGE_MODEL = env("IMAGE_MODEL", "gemini-3.8-flash")  # текст на картинках
MAX_VIDEO_MIN = float(env("MAX_VIDEO_MINUTES", "10"))
MAX_VIDEO_MB = float(env("MAX_VIDEO_MB", "1500"))
LINK_TEXT = env("SOURCE_LINK_TEXT", "Оригинал")
ERROR_CHAT = env("ERROR_CHAT", "me")
TELEGRAM_POST_TEXT_LIMIT = 4096
VIDEO_SUMMARY_TEXT_LIMIT = int(TELEGRAM_POST_TEXT_LIMIT * 0.75)
REPORT_TIMEZONE = ZoneInfo("Asia/Jerusalem")
REPORT_TOP_LIMIT = 10
REPORT_HOUR = 10  # дневная (кроме субботы) и недельная (воскресенье) статистика
EVENING_POST_HOUR = int(env("EVENING_POST_HOUR", "22"))
EVENING_MIN_POSTS = 5  # если за день постов меньше, вечерние посты не публикуются
# Карточки упомянутых персон/организаций — комментарием к переведённому посту. Включать (=1), только когда
# у канала есть группа обсуждений; если комментарий не получился, карточка выходит отдельным постом.
ENTITY_CARDS_AS_COMMENTS = env("ENTITY_CARDS_AS_COMMENTS", "0") not in ("0", "false", "no", "")

TMP = BASE / "tmp"
TMP.mkdir(exist_ok=True)
POSTS_DIR = BASE / "@experiments" / "posts"
ENTITIES_DIR = BASE / "@experiments" / "entities"
EVENING_DIR = BASE / "@experiments" / "evening"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(BASE / "translator.log", encoding="utf-8")],
)
logging.getLogger("telethon").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("translator")


def tg_len(html_text: str) -> int:
    """Длина видимого текста так, как её считает Telegram (UTF-16)."""
    plain = htmlmod.unescape(re.sub(r"<[^>]+>", "", html_text))
    return len(plain.encode("utf-16-le")) // 2


def is_short_hebrew_post(html_text: str) -> bool:
    plain = htmlmod.unescape(re.sub(r"<[^>]+>", "", html_text)).strip()
    if not re.search(r"[\u05D0-\u05EA\u05F0-\u05F2]", plain):
        return False
    endings = re.findall(r"[.!?…׃][\"'”’»)\]]*(?=\s|$)", plain)
    list_items = len(re.findall(r"(?m)^\s*•\s+", plain))
    return max(len(endings), list_items, 1) <= 4


def rich_text_html(text) -> str:
    kind = type(text).__name__
    if kind == "TextEmpty":
        return ""
    if kind == "TextConcat":
        return "".join(rich_text_html(part) for part in text.texts)

    value = getattr(text, "text", None)
    if value is None:
        raise ValueError(f"Неподдерживаемый тип RichText: {kind}")
    inner = htmlmod.escape(value) if isinstance(value, str) else rich_text_html(value)
    tags = {
        "TextBold": "b",
        "TextItalic": "i",
        "TextUnderline": "u",
        "TextStrike": "s",
        "TextFixed": "code",
    }
    if kind in tags:
        tag = tags[kind]
        return f"<{tag}>{inner}</{tag}>"
    if kind == "TextUrl":
        url = getattr(text, "url", "")
        if url.startswith(("http://", "https://")):
            return f'<a href="{htmlmod.escape(url, quote=True)}">{inner}</a>'
    return inner


def rich_message_html(rich_message) -> str:
    blocks = []
    for block in rich_message.blocks:
        if type(block).__name__ == "PageBlockList":
            items = []
            for item in block.items:
                item_text = getattr(item, "text", None)
                if item_text is None:
                    raise ValueError(f"Неподдерживаемый элемент RichMessage: {type(item).__name__}")
                rendered = rich_text_html(item_text)
                if rendered.strip():
                    items.append(f"• {rendered}")
            content = "\n".join(items)
        else:
            block_text = getattr(block, "text", None)
            if block_text is None:
                raise ValueError(f"Неподдерживаемый блок RichMessage: {type(block).__name__}")
            content = rich_text_html(block_text)
        if content.strip():
            blocks.append(content)
    return "\n\n".join(blocks)


def message_text_html(message) -> str:
    text = message.text or ""
    if text.strip():
        return text
    rich_message = getattr(message, "rich_message", None)
    return rich_message_html(rich_message) if rich_message else text


def as_id(value: str):
    return int(value) if re.fullmatch(r"-?\d+", value.strip()) else value.strip()


def video_summary_html(summary: str) -> str:
    """Пересказ видео (обычный текст от Gemini) отдельным сообщением-ответом на видео."""
    return f"🎬 <b>О чём видео:</b>\n{htmlmod.escape(summary.strip())}"


def with_image_texts(post_text: str, image_texts: list[str]) -> str:
    """Добавляет к посту перевод текста с картинок отдельным блоком-цитатой."""
    blocks = []
    for index, text in enumerate(image_texts, start=1):
        title = "Текст на картинке" if len(image_texts) == 1 else f"Текст на картинке {index}"
        blocks.append(f"🖼 <b>{title}:</b>\n<blockquote>{htmlmod.escape(text)}</blockquote>")
    return "\n\n".join(([post_text] if post_text else []) + blocks)


# Теги внизу постов — по ним в канале можно найти все посты одного вида.
TAGS = {
    "translation": "#перевод",
    "person": "#персона",
    "organization": "#организация",
    "word": "#слово_дня",
    "fact": "#факт_дня",
    "stats": "#статистика",
    "teaser": "#анонс",
    "surname": "#фамилия",
}
TEASER_WINDOW_HOURS = 24  # сколько ждём, что Амит выпустит обещанное в анонсе


def teaser_html(translated: str) -> str:
    """Перевод анонса (вариант Б): заголовок «АНОНС» и жирный текст."""
    return f"🔜 <b>АНОНС</b>\n\n<b>{translated}</b>"

SIGNATURE_LINE = "──────────────"


def channel_signature(channel) -> str:
    """Линия + название канала со ссылкой: t.me/<username>, иначе TARGET_LINK из настроек."""
    if channel is None:
        return ""
    title = htmlmod.escape(getattr(channel, "title", "") or "")
    if not title:
        return ""
    username = getattr(channel, "username", None)
    link = f"https://t.me/{username}" if username else env("TARGET_LINK", "")
    name = f'<a href="{htmlmod.escape(link, quote=True)}">{title}</a>' if link else title
    return f"{SIGNATURE_LINE}\n📢 {name}"


# Цветные полосы выделяют вечерние посты в ленте: синяя — слово дня, оранжевая — факт дня.
WORD_STRIPE = "🟦" * 10
FACT_STRIPE = "🟧" * 10
SURNAME_STRIPE = "🟩" * 10
# «Откуда фамилия»: в паузу, когда Амит молчит дольше SURNAME_QUIET_MINUTES, в окне часов; раз в день.
SURNAME_HOURS = (12, 20)
SURNAME_FRIDAY_END_HOUR = 15  # в пятницу — до шаббата
SURNAME_QUIET_MINUTES = 60
SURNAME_CANDIDATE_DAYS = 7  # берём самых упоминаемых за неделю
SURNAME_MAX_ATTEMPTS = 3  # сколько кандидатов пробуем за раз (пропуски тоже засчитываются на месяц)


# Сайты-генераторы родословных и «значений фамилий» — не источник для этимологии.
UNRELIABLE_SOURCE_DOMAINS = (
    "ancestry.", "forebears.io", "mynamestats.com", "houseofnames.com", "surnamedb.com", "familysearch.org",
    "myheritage.", "geni.com", "behindthename.com", "namecensus.com", "wikitree.com", "facebook.com",
    "instagram.com", "tiktok.com", "youtube.com", "reddit.com", "quora.com", "pinterest.",
)


def fetch_source_text(url: str, max_chars: int = 20000) -> tuple[str, str] | None:
    """Скачивает страницу из поиска (ссылка Google — редирект): (настоящий url, текст) или None."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=15) as response:
            final = response.geturl()
            if "html" not in (response.headers.get_content_type() or ""):
                return None
            raw = response.read(3 * 1024 * 1024)
            charset = response.headers.get_content_charset() or "utf-8"
    except Exception:
        return None
    host = (urlsplit(final).hostname or "").lower()
    if not final.startswith("https://") or "vertexaisearch" in host:
        return None
    if any(bad in host for bad in UNRELIABLE_SOURCE_DOMAINS):
        return None
    page = raw.decode(charset, errors="replace")
    page = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", page)
    text = htmlmod.unescape(re.sub(r"<[^>]+>", " ", page))
    text = re.sub(r"\s+", " ", text).strip()
    return (final, text[:max_chars]) if len(text) > 300 else None


WEB_PROFILE_KIND = "web_person"  # ключ кэша справок из интернета (люди без записи в Wikidata)
WEB_PROFILE_MAX_SOURCES = 6


def format_web_person_card(card, sources: list[tuple[str, str]]) -> str:
    """Карточка человека по найденным в интернете источникам. sources — (url, название) по номерам."""
    e = htmlmod.escape
    lines = [f"<b>{e(card.name_russian.strip())}</b>", e(card.role.strip())]
    facts = [f.strip() for f in card.facts if f.strip()][:3]
    if facts:
        lines += [""] + [f"• {e(fact)}" for fact in facts]
    links = [f'<a href="{e(sources[i][0], quote=True)}">{e(sources[i][1])}</a>' for i in card.sources]
    lines += ["", "<b>Источники:</b> " + ", ".join(links),
              "<i>Справка по данным из интернета, собрана ИИ — в Wikidata записи нет.</i>"]
    return "\n".join(lines)


def format_surname_post(name: str, story, sources: list[tuple[str | None, str]] = ()) -> str:
    """sources — список (url или None, название) по номерам, на которые ссылается story.sources."""
    e = htmlmod.escape
    surname = f"<b>{e(story.surname_hebrew)}</b>" if story.surname_hebrew else ""
    if story.surname_russian:
        surname += f" ({e(story.surname_russian)})" if surname else f"<b>{e(story.surname_russian)}</b>"
    lines = [SURNAME_STRIPE, f"🔤 <b>Откуда фамилия: {e(name)}</b>", SURNAME_STRIPE, ""]
    if surname:
        lines += [surname, ""]
    lines.append(e(story.origin))
    if story.root.strip():
        root_line = f"🧬 <b>Корень:</b> <b>{e(story.root.strip())}</b>"
        if story.root_meaning.strip():
            root_line += f" — «{e(story.root_meaning.strip())}»"
        lines += ["", root_line]
    if story.surname_type:
        lines += ["", f"🌍 <b>Тип фамилии:</b> {e(story.surname_type)}"]
    same_root = [w.strip() for w in story.same_root if w.strip()]
    if same_root:
        lines += ["", "🌱 <b>Связанные слова на иврите:</b>", *(f"• {e(w)}" for w in same_root)]
    used = [sources[i] for i in story.sources if 0 <= i < len(sources)]
    if used:
        links = [f'<a href="{e(url, quote=True)}">{e(title)}</a>' if url else e(title) for url, title in used]
        lines += ["", "📚 <b>Источники:</b> " + " · ".join(links)]
    lines += ["", "<i>Текст подготовлен ИИ только по указанным источникам и проверен по ним.</i>"]
    return "\n".join(lines)


def surname_time_allowed(now: datetime) -> bool:
    if now.weekday() == 5:  # суббота
        return False
    end = SURNAME_FRIDAY_END_HOUR if now.weekday() == 4 else SURNAME_HOURS[1]
    return SURNAME_HOURS[0] <= now.hour < end


def format_word_of_day(word, post_link: str) -> str:
    e = htmlmod.escape
    lines = [
        WORD_STRIPE,
        "📖 <b>Слово дня из лексикона Сегала</b>",
        WORD_STRIPE,
        "",
        f"<b>{e(word.hebrew_with_nikud)}</b> — <i>{e(word.transliteration)}</i>",
        f"Корень: <b>{e(word.root)}</b>",
        "",
        f"<b>Буквально:</b> {e(word.literal_meaning)}",
        f"<b>В политике:</b> {e(word.political_meaning)}",
        "",
        e(word.explanation),
        "",
        "<b>У Сегала сегодня:</b>",
        f"<i>{e(word.quote_hebrew)}</i>",
        f'{e(word.quote_russian)} <a href="{e(post_link, quote=True)}">→ пост</a>',
    ]
    if word.same_root:
        lines += ["", "<b>Слова с тем же корнем:</b>"]
        lines += [
            f"• {e(w.hebrew)} (<i>{e(w.transliteration)}</i>) — {e(w.russian)}"
            for w in word.same_root[:4]
        ]
    return "\n".join(lines)


def format_fact_of_day(fact, post_link: str) -> str:
    e = htmlmod.escape
    return "\n".join([
        FACT_STRIPE,
        "💡 <b>Факт дня</b>",
        FACT_STRIPE,
        "",
        f"<b>{e(fact.title)}</b>",
        "",
        e(fact.fact),
        "",
        f"<b>Почему это важно:</b> {e(fact.why_it_matters)}",
        "",
        f'🔗 <a href="{e(post_link, quote=True)}">Пост Амита</a>',
    ])


def russian_plural(count: int, one: str, few: str, many: str) -> str:
    last_two = count % 100
    last = count % 10
    if 11 <= last_two <= 14:
        return many
    if last == 1:
        return one
    if 2 <= last <= 4:
        return few
    return many


def russian_post_word(count: int) -> str:
    return russian_plural(count, "пост", "поста", "постов")


HEBREW_RE = re.compile(r"[֐-׿]")
# Рекламные посты канала (их не переводим и не публикуем): помечены хэштегом или фразой «рекламный материал».
AD_RE = re.compile(
    r"#\s*(?:תוכן_שיווקי|תוכן_ממומן|פרסומת|ממומן|בשיתוף)\b"
    r"|תוכן\s+(?:שיווקי|ממומן)",
)


def is_advertisement(text: str) -> bool:
    return bool(AD_RE.search(text or ""))


TONE_LEGEND = (
    "Тон (оценка ИИ): 🔴 0–3 · 🟡 4–6 · 🟢 7–10\n"
    "<i>Тон рассчитан искусственным интеллектом по текстам опубликованных постов, среди которых есть "
    "цитаты других людей. Это не мнение Амита Сегаля.</i>"
)


LETTER_RE = re.compile(r"[א-תA-Za-zА-Яа-яЁё]")  # настоящие буквы, а не одни огласовки/знаки
UNRESOLVED_REPORT_LIMIT = 15


def format_unresolved_report(rows: list[tuple[str, int, str]], start: datetime, end: datetime) -> str:
    """Отчёт админу: кого бот не распознал за неделю. rows: (имя, число постов, ссылка на последний пост)."""
    header = f"🔎 <b>Не распознаны за неделю {start:%d.%m} — {end:%d.%m.%Y}</b>"
    if not rows:
        return f"{header}\n\nВсе упомянутые люди распознаны."
    lines = [
        f'{i}. <a href="{htmlmod.escape(link, quote=True)}">{htmlmod.escape(name)}</a> — '
        f"{count} {russian_post_word(count)}"
        for i, (name, count, link) in enumerate(rows, 1)
    ]
    return (f"{header}\n\n" + "\n".join(lines)
            + "\n\nЧтобы бот узнавал кого-то из них по фамилии, его нужно добавить в KNOWN_PEOPLE "
              "(entity_profiles.py).")


def tone_mark(positivity: float | None) -> str:
    """Индекс позитива 0–100 → кружок + число 0–10 (🔴 0–3, 🟡 4–6, 🟢 7–10)."""
    if positivity is None:
        return ""
    score = max(0, min(10, int(positivity / 10 + 0.5)))
    circle = "🔴" if score <= 3 else ("🟡" if score <= 6 else "🟢")
    return f"{circle}{score}"


def format_mention_report(title: str, people: list[tuple[str, int, float | None]]) -> str:
    """people: (имя, число упоминаний, средний индекс позитива 0–100 или None), уже отсортированы."""
    lines = [f"📊 <b>{htmlmod.escape(title)}</b>", ""]
    if not people:
        lines.append("За этот период упоминаний не найдено.")
        return "\n".join(lines)
    for index, (name, count, positivity) in enumerate(people, start=1):
        line = (f"{index}. <b>{htmlmod.escape(name)}</b> — {count} "
                f"{russian_plural(count, 'упоминание', 'упоминания', 'упоминаний')}")
        mark = tone_mark(positivity)
        if mark:
            line += f" · {mark}"
        lines.append(line)
    lines += ["", TONE_LEGEND]
    return "\n".join(lines)


class Store:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS processed (msg_id INTEGER PRIMARY KEY, ts INTEGER)")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS entity_posts "
            "(entity_id TEXT NOT NULL, month TEXT NOT NULL, message_id INTEGER NOT NULL, "
            "PRIMARY KEY (entity_id, month))"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS entity_mentions "
            "(entity_id TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL, "
            "message_id INTEGER NOT NULL, source_ts REAL NOT NULL, positivity REAL, source_link TEXT NOT NULL, "
            "PRIMARY KEY (entity_id, message_id))"
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS entity_mentions_by_time "
            "ON entity_mentions (kind, source_ts)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS report_runs "
            "(report_type TEXT NOT NULL, period_key TEXT NOT NULL, sent_ts REAL NOT NULL, "
            "PRIMARY KEY (report_type, period_key))"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS teasers "
            "(source_id INTEGER PRIMARY KEY, target_id INTEGER NOT NULL, text TEXT NOT NULL, "
            "source_ts REAL NOT NULL, fulfilled_by INTEGER)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS unresolved_names "
            "(name TEXT NOT NULL, message_id INTEGER NOT NULL, source_ts REAL NOT NULL, "
            "PRIMARY KEY (name, message_id))"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS surname_posts "
            "(entity_id TEXT NOT NULL, month TEXT NOT NULL, message_id INTEGER NOT NULL, "
            "PRIMARY KEY (entity_id, month))"
        )
        self.db.commit()

    def surname_done(self, entity_id: str, month: str) -> bool:
        return self.db.execute("SELECT 1 FROM surname_posts WHERE entity_id=? AND month=?",
                               (entity_id, month)).fetchone() is not None

    def mark_surname(self, entity_id: str, month: str, message_id: int):
        """message_id=0 — человек пропущен (нечего надёжно рассказать), до следующего месяца не пробуем."""
        self.db.execute("INSERT OR REPLACE INTO surname_posts VALUES (?, ?, ?)", (entity_id, month, message_id))
        self.db.commit()

    def record_unresolved(self, name: str, message_id: int, source_ts: float):
        self.db.execute("INSERT OR IGNORE INTO unresolved_names VALUES (?, ?, ?)", (name, message_id, source_ts))
        self.db.commit()

    def unresolved_stats(self, start_ts: float, end_ts: float, limit: int) -> list[tuple[str, int, int]]:
        """Нераспознанные имена за период: (имя, сколько постов, последний пост)."""
        return self.db.execute(
            "SELECT name, COUNT(*) AS cnt, MAX(message_id) FROM unresolved_names "
            "WHERE source_ts>=? AND source_ts<? GROUP BY name ORDER BY cnt DESC, name LIMIT ?",
            (start_ts, end_ts, limit)).fetchall()

    def add_teaser(self, source_id: int, target_id: int, text: str, source_ts: float):
        self.db.execute("INSERT OR REPLACE INTO teasers VALUES (?, ?, ?, ?, NULL)",
                        (source_id, target_id, text, source_ts))
        self.db.commit()

    def open_teasers(self, since_ts: float) -> dict[int, tuple[int, str]]:
        """Невыполненные анонсы: id в источнике -> (id в нашем канале, текст)."""
        rows = self.db.execute(
            "SELECT source_id, target_id, text FROM teasers WHERE fulfilled_by IS NULL AND source_ts>=?",
            (since_ts,)).fetchall()
        return {source_id: (target_id, text) for source_id, target_id, text in rows}

    def fulfill_teaser(self, source_id: int, by_source_id: int):
        self.db.execute("UPDATE teasers SET fulfilled_by=? WHERE source_id=?", (by_source_id, source_id))
        self.db.commit()

    def seen(self, msg_id: int) -> bool:
        return self.db.execute("SELECT 1 FROM processed WHERE msg_id=?", (msg_id,)).fetchone() is not None

    def mark(self, ids):
        self.db.executemany("INSERT OR IGNORE INTO processed VALUES (?, ?)",
                            [(i, int(time.time())) for i in ids])
        self.db.commit()

    def max_id(self) -> int:
        return self.db.execute("SELECT COALESCE(MAX(msg_id), 0) FROM processed").fetchone()[0]

    def entity_posted(self, entity_id: str, month: str) -> bool:
        return self.db.execute(
            "SELECT 1 FROM entity_posts WHERE entity_id=? AND month=?", (entity_id, month)
        ).fetchone() is not None

    def mark_entity_posted(self, entity_id: str, month: str, message_id: int):
        self.db.execute(
            "INSERT OR IGNORE INTO entity_posts VALUES (?, ?, ?)", (entity_id, month, message_id)
        )
        self.db.commit()

    def record_entity_mention(self, entity_id: str, name: str, kind: str, message_id: int,
                              source_ts: float, positivity: float | None, source_link: str):
        self.db.execute(
            "INSERT OR IGNORE INTO entity_mentions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (entity_id, name, kind, message_id, source_ts, positivity, source_link),
        )
        self.db.commit()

    def entity_mention_stats(self, start_ts: float, end_ts: float, limit: int):
        return self.db.execute(
            "SELECT e.entity_id, e.name, COUNT(*) AS mention_count, "
            "AVG(e.positivity) AS positivity, COUNT(e.positivity) AS scored_count, "
            "(SELECT latest.source_link FROM entity_mentions latest "
            "WHERE latest.entity_id=e.entity_id AND latest.source_ts>=? AND latest.source_ts<? "
            "ORDER BY latest.source_ts DESC LIMIT 1) "
            "FROM entity_mentions e "
            "WHERE e.kind='person' AND e.source_ts>=? AND e.source_ts<? "
            "GROUP BY e.entity_id "
            "ORDER BY mention_count DESC, e.name COLLATE NOCASE ASC LIMIT ?",
            (start_ts, end_ts, start_ts, end_ts, limit),
        ).fetchall()

    def report_sent(self, report_type: str, period_key: str) -> bool:
        return self.db.execute(
            "SELECT 1 FROM report_runs WHERE report_type=? AND period_key=?",
            (report_type, period_key),
        ).fetchone() is not None

    def mark_report_sent(self, report_type: str, period_key: str):
        self.db.execute(
            "INSERT OR IGNORE INTO report_runs VALUES (?, ?, ?)",
            (report_type, period_key, int(time.time())),
        )
        self.db.commit()


class Translator:
    signature = ""  # линия + название канала внизу постов; задаётся в __init__
    def __init__(self, client: TelegramClient, source, target, store: Store, channel=None):
        self.client = client
        self.source = source
        self.target = target
        self.store = store
        self.signature = channel_signature(channel)
        self.gemini = Gemini(GEMINI_KEY, GEMINI_MODEL, EVENING_MODEL, IMAGE_MODEL)
        self.entity_profiles = EntityProfileSource(BASE / "entity_cache.db")
        self.queue: asyncio.Queue[list] = asyncio.Queue()

    # ---------- ссылки ----------
    def original_link(self, msg_id: int) -> str:
        uname = getattr(self.source, "username", None)
        if uname:
            return f"https://t.me/{uname}/{msg_id}"
        return f"https://t.me/c/{self.source.id}/{msg_id}"

    def footer(self, msg_id: int, teaser: bool = False) -> str:
        tags = f"{TAGS['translation']} {TAGS['teaser']}" if teaser else TAGS["translation"]
        link = (f'🔗 <a href="{self.original_link(msg_id)}">{htmlmod.escape(LINK_TEXT)}</a>'
                f" · {tags}")
        return f"{link}\n{self.signature}" if self.signature else link

    def tail(self, tag: str | None = None) -> str:
        """Низ отдельного поста: тег, линия и название канала."""
        return "\n".join(part for part in (tag, self.signature) if part)

    def signed(self, html: str, tag: str | None = None) -> str:
        tail = self.tail(tag)
        return f"{html}\n\n{tail}" if tail else html

    async def send_signed(self, html: str, tag: str | None = None, reply_to=None):
        """Отдельный пост (карточка, статистика, вечерние) с тегом и подписью канала внизу."""
        return await self.send_text(self.signed(html, tag), html, self.tail(tag) or None, reply_to=reply_to)

    def archive_post(self, msgs: list, original_html: str, translated: str | None = None,
                     published_html: str | None = None):
        first = msgs[0]
        # Подпапка по дню публикации исходного поста (по израильскому времени).
        post_date = getattr(first, "date", None) or datetime.now(timezone.utc)
        day_dir = POSTS_DIR / post_date.astimezone(REPORT_TIMEZONE).date().isoformat()
        day_dir.mkdir(parents=True, exist_ok=True)
        original_text = htmlmod.unescape(re.sub(r"<[^>]+>", "", original_html))
        translated_text = htmlmod.unescape(re.sub(r"<[^>]+>", "", translated or ""))
        record = {
            "message_ids": [m.id for m in msgs],
            "source_link": self.original_link(first.id),
            "original_text": original_text,
            "original_html": original_html,
            "translation_text": translated_text if translated is not None else None,
            "translation_html": translated,
            "published_html": published_html,
        }
        path = day_dir / f"{first.id}.json"
        temporary_path = day_dir / f".{first.id}.json.tmp"
        temporary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(path)

    def archive_entity_post(self, profile: EntityProfile, mention: EntityMention, month: str,
                            message_id: int, published_html: str, mention_index: int,
                            positivity_index: float | None, status: str):
        ENTITIES_DIR.mkdir(parents=True, exist_ok=True)
        record = {
            "type": "entity_profile",
            "entity_id": profile.qid,
            "name": profile.name,
            "kind": profile.kind,
            "month": month,
            "source_message_id": message_id,
            "original_mention": mention.name,
            "published_html": published_html,
            "mention_index": mention_index,
            "positivity_index": positivity_index,
            "source_url": profile.source_url,
            "photo_page_url": profile.photo_page_url,
            "photo_license": profile.photo_license,
            "photo_license_url": profile.photo_license_url,
            "photo_credit": profile.photo_credit,
            "status": status,
        }
        path = ENTITIES_DIR / f"entity_{profile.qid}_{month}.json"
        temporary_path = ENTITIES_DIR / f".entity_{profile.qid}_{month}.json.tmp"
        temporary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(path)

    async def publish_entity_posts(self, msgs: list, source_html: str, comment_to: int | None = None):
        """comment_to — id переведённого поста в канале: карточки идут комментариями к нему."""
        if not source_html.strip():
            return
        first = msgs[0]
        try:
            mentions = await self.gemini.extract_entities(source_html)
        except Exception as e:
            log.exception("Не удалось найти упомянутых персон и организации в посте %s", first.id)
            await self.notify(f"⚠️ Не удалось найти упомянутых персон/организации: "
                              f"{self.original_link(first.id)}\n{e!s:.500}")
            return

        message_date = getattr(first, "date", None) or datetime.now(timezone.utc)
        message_date = message_date.astimezone(REPORT_TIMEZONE)
        month = message_date.strftime("%Y-%m")
        profiles = []
        seen_ids = set()
        for mention in mentions:
            try:
                profile = await self.entity_profiles.lookup(mention)
                if profile is None:
                    log.info("Не удалось однозначно подтвердить публичную запись для %r", mention.name)
                    # Люди без записи — кандидаты в KNOWN_PEOPLE для еженедельного отчёта админу.
                    if mention.kind == "person" and LETTER_RE.search(mention.name):
                        self.store.record_unresolved(mention.name.strip(), first.id, message_date.timestamp())
                        profile = await self.web_person_profile(mention)
                    if profile is None:
                        continue
                if profile.qid in seen_ids:
                    continue
                seen_ids.add(profile.qid)
                profiles.append((mention, profile))
            except Exception as e:
                log.exception("Не удалось получить справку для %r", mention.name)
                await self.notify(f"⚠️ Не удалось найти публичные данные для {mention.name}: "
                                  f"{self.original_link(first.id)}\n{e!s:.500}")

        if not profiles:
            return
        try:
            sentiment_scores = await self.gemini.score_entity_sentiment(
                source_html, [mention for mention, _ in profiles])
        except Exception as e:
            log.exception("Не удалось рассчитать индекс позитива для поста %s", first.id)
            await self.notify(f"⚠️ Индекс позитива не рассчитан: {self.original_link(first.id)}\n{e!s:.500}")
            sentiment_scores = {}

        for mention, profile in profiles:
            try:
                positivity_index = sentiment_scores.get(mention.name.casefold())
                if profile.kind == "person":
                    self.store.record_entity_mention(
                        profile.qid,
                        profile.name,
                        profile.kind,
                        first.id,
                        message_date.timestamp(),
                        positivity_index,
                        self.original_link(first.id),
                    )
                if self.store.entity_posted(profile.qid, month):
                    continue
                photo_url = profile.photo_url
                source_link = htmlmod.escape(self.original_link(first.id), quote=True)
                profile_source = (
                    f'{profile.html}\n\n<a href="{source_link}">Упоминание в исходном посте</a>'
                )
                # Справка из интернета уже написана по-русски.
                profile_html = (profile_source if profile.qid.startswith("web-")
                                else await self.gemini.translate_html(profile_source))
                if not profile_html:
                    raise RuntimeError(f"Пустой текст карточки для {profile.qid}")

                # Индексы упоминаний и позитива показываются только в ежедневной/еженедельной статистике.
                published_html = profile_html
                entity_tag = TAGS["person"] if profile.kind == "person" else TAGS["organization"]
                self.archive_entity_post(
                    profile, mention, month, first.id, published_html, 1, positivity_index, "prepared")
                as_comment = bool(comment_to and ENTITY_CARDS_AS_COMMENTS and self.target != "me")
                if as_comment:
                    try:
                        await self.send_entity_card(profile, published_html, entity_tag, comment_to)
                    except Exception:
                        log.exception("Карточка %r комментарием не вышла — публикую отдельным постом",
                                      mention.name)
                        as_comment = False
                if not as_comment:
                    await self.send_entity_card(profile, published_html, entity_tag)

                self.store.mark_entity_posted(profile.qid, month, first.id)
                self.archive_entity_post(
                    profile, mention, month, first.id, published_html, 1, positivity_index, "published")
            except Exception as e:
                log.exception("Не удалось опубликовать карточку для %r", mention.name)
                await self.notify(f"⚠️ Не удалось создать карточку для {mention.name}: "
                                  f"{self.original_link(first.id)}\n{e!s:.500}")

    async def web_person_profile(self, mention: EntityMention) -> EntityProfile | None:
        """Человек без записи в Wikidata: ищем в Google и пишем карточку только по скачанным источникам.
        Одну фамилию не ищем — слишком много однофамильцев. Результат (и «не найдено») кэшируется."""
        name = mention.name.strip()
        if len(name.split()) < 2:
            return None
        found, profile = self.entity_profiles.cached(WEB_PROFILE_KIND, name)
        if found:
            return profile
        try:
            research = await self.gemini.person_research(name, mention.context)
            sources: list[tuple[str, str]] = []
            texts: list[tuple[str, str]] = []
            for url, title in research.sources:
                if len(sources) >= WEB_PROFILE_MAX_SOURCES:
                    break
                page = await asyncio.to_thread(fetch_source_text, url)
                if page is None:
                    continue
                real_url, text = page
                sources.append((real_url, title or urlsplit(real_url).hostname or "источник"))
                texts.append((sources[-1][1], text))
            card = await self.gemini.web_person_card(name, mention.context, texts) if texts else None
        except Exception:
            log.exception("Не удалось найти в интернете справку для %r", name)
            return None  # ошибку не кэшируем — попробуем при следующем упоминании
        profile = None
        if card is not None and card.found:
            profile = EntityProfile(
                qid="web-" + EntityProfileSource._normalize(name).replace(" ", "_"), name=card.name_russian.strip(),
                kind="person", html=format_web_person_card(card, sources), source_url=sources[card.sources[0]][0],
                photo_url=None, photo_page_url=None, photo_license=None, photo_license_url=None, photo_credit="",
            )
            log.info("Справка для %r собрана по интернету (%d источн.)", name, len(card.sources))
        else:
            log.info("В интернете нет надёжной справки для %r", name)
        self.entity_profiles.remember(WEB_PROFILE_KIND, name, profile)
        return profile

    async def send_entity_card(self, profile: EntityProfile, card_html: str, tag: str, comment_to=None):
        """Карточка с фото (если есть фото со свободной лицензией) — постом в канал или комментарием.
        В комментарии тег и подпись канала не нужны."""
        signed = (lambda h: h) if comment_to else (lambda h: self.signed(h, tag))
        extra = self.comment_kwargs(comment_to)
        if not profile.photo_url:
            # Нет фото с разрешающей лицензией — публикуем карточку текстом.
            log.info("Карточка %r без фото: нет подходящего фото с разрешающей лицензией", profile.name)
            await self.send_text(signed(card_html), card_html, None if comment_to else (self.tail(tag) or None),
                                 comment_to=comment_to)
            return

        photo_data, suffix = await asyncio.to_thread(download_photo, profile.photo_url)
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=TMP, delete=False) as image_file:
            image_file.write(photo_data)
            image_path = Path(image_file.name)
        try:
            caption = signed(card_html)
            long_caption = tg_len(caption) > 1024
            if long_caption:
                display_name = await self.russian_name(profile.name)  # в Wikidata бывает только иврит
                caption = signed(
                    f'<b>{htmlmod.escape(display_name)}</b>\n'
                    f'<a href="{htmlmod.escape(profile.photo_page_url or profile.source_url, quote=True)}">'
                    f"Фото: Wikimedia Commons</a> — {htmlmod.escape(profile.photo_license or '')}"
                )
            sent = await self.client.send_file(
                self.target, str(image_path), caption=caption, parse_mode="html", **extra)
            if long_caption:
                if comment_to:
                    await self.send_text(card_html, card_html, None, comment_to=comment_to)
                else:
                    await self.send_text(card_html, card_html, None, reply_to=sent.id)
        finally:
            image_path.unlink(missing_ok=True)

    async def retry_entity_post(self, message_id: int):
        messages = await self.client.get_messages(self.source, ids=[message_id])
        if not messages or not messages[0]:
            raise LookupError(f"Исходный пост {message_id} не найден")
        message = messages[0]
        await self.publish_entity_posts([message], message.text or "")

    # ---------- «Откуда фамилия» ----------
    async def last_source_post_time(self) -> datetime:
        """Время последнего поста Амита (запоминается в process; после старта — спрашиваем Telegram)."""
        last = getattr(self, "last_source_ts", None)
        if last is None:
            msgs = await self.client.get_messages(self.source, limit=1)
            last = msgs[0].date if msgs else datetime.now(timezone.utc)
            self.last_source_ts = last
        return last

    async def prepare_surname_post(self, now: datetime):
        """Ищет кандидата и готовит пост. Возвращает (entity_id, html, данные) или None."""
        month = now.strftime("%Y-%m")
        start = now - timedelta(days=SURNAME_CANDIDATE_DAYS)
        rows = self.store.entity_mention_stats(start.timestamp(), now.timestamp(), 30)
        attempts = 0
        for entity_id, name, *_ in rows:
            if self.store.surname_done(entity_id, month):
                continue
            if attempts >= SURNAME_MAX_ATTEMPTS:
                break
            attempts += 1
            wiki = await asyncio.to_thread(self.entity_profiles.wikipedia_texts, entity_id)
            if not wiki:
                log.info("Фамилия %s: нет статьи в Википедии — пропускаю до следующего месяца", name)
                self.store.mark_surname(entity_id, month, 0)
                continue
            display_name = await self.russian_name(name)
            research = await self.gemini.surname_research(display_name)
            # Тексты источников скачиваем сами: пишем и проверяем только по ним, а не по пересказу поиска.
            sources: list[tuple[str | None, str]] = []
            texts: list[tuple[str, str]] = []
            for url, title in research.sources:
                page = await asyncio.to_thread(fetch_source_text, url)
                if page is None:
                    continue
                real_url, text = page
                sources.append((real_url, title or urlsplit(real_url).hostname or "источник"))
                texts.append((sources[-1][1], text))
            for lang, (url, text) in wiki.items():
                sources.append((url, f"Википедия ({lang})"))
                texts.append((sources[-1][1], text))
            story = await self.gemini.surname_story(display_name, texts)
            if not story.skip:
                check = await self.gemini.surname_check(story, [texts[i] for i in story.sources])
                if not check.ok:
                    log.info("Фамилия %s: проверка не прошла, не публикую. Не подтверждено: %s",
                             name, "; ".join(check.unsupported) or "—")
                    story.skip = True
            if story.skip:
                log.info("Фамилия %s: подтверждённых источниками фактов нет — пропускаю до следующего месяца", name)
                self.store.mark_surname(entity_id, month, 0)
                continue
            html = format_surname_post(display_name, story, sources)
            return entity_id, html, {"entity_id": entity_id, "name": display_name, "research": research.notes,
                                     "sources_used": [sources[i] for i in story.sources], **story.model_dump()}
        return None

    async def publish_surname_post(self, now: datetime) -> bool:
        prepared = await self.prepare_surname_post(now)
        if prepared is None:
            log.info("Фамилия: подходящих кандидатов сегодня нет")
            return False
        entity_id, html, data = prepared
        sent = await self.send_signed(html, TAGS["surname"])
        self.store.mark_surname(entity_id, now.strftime("%Y-%m"), sent.id if sent else 0)
        self.archive_evening_post("surname", now.date().isoformat(), data, html)
        log.info("Опубликован пост о фамилии: %s", data["name"])
        return True

    async def send_unresolved_report(self, start: datetime, end: datetime):
        """Админу в личку (ERROR_CHAT), не в канал: кандидаты в KNOWN_PEOPLE за неделю."""
        rows = self.store.unresolved_stats(start.timestamp(), end.timestamp(), UNRESOLVED_REPORT_LIMIT)
        report = format_unresolved_report(
            [(name, count, self.original_link(last_id)) for name, count, last_id in rows], start, end)
        await self.client.send_message(ERROR_CHAT, report, parse_mode="html", link_preview=False)

    async def russian_name(self, name: str) -> str:
        """Имя из Wikidata без русской формы (на иврите) — переводим; при ошибке оставляем как есть."""
        if not HEBREW_RE.search(name):
            return name
        try:
            translated = await self.gemini.translate_html(htmlmod.escape(name))
        except Exception:
            log.exception("Не удалось перевести имя %r для статистики", name)
            return name
        plain = htmlmod.unescape(re.sub(r"<[^>]+>", "", translated or "")).strip()
        return plain or name

    async def publish_mention_report(self, start: datetime, end: datetime, title: str):
        rows = self.store.entity_mention_stats(start.timestamp(), end.timestamp(), REPORT_TOP_LIMIT)
        people = [
            (await self.russian_name(name), mention_count, positivity)
            for _, name, mention_count, positivity, _, _ in rows
        ]
        report_html = format_mention_report(title, people)
        await self.send_signed(report_html, TAGS["stats"])

    # ---------- вечерние посты: слово дня и факт дня ----------
    async def day_posts(self, start: datetime, end: datetime) -> dict[int, str]:
        """Тексты постов исходного канала за период: {id поста: текст}. Альбом — один пост."""
        posts: dict[int, str] = {}
        seen_groups = set()
        async for m in self.client.iter_messages(self.source, offset_date=end):
            if m.date < start:
                break
            text = (m.raw_text or "").strip()
            if not text or is_advertisement(text):
                continue
            if m.grouped_id:
                if m.grouped_id in seen_groups:
                    continue
                seen_groups.add(m.grouped_id)
            posts[m.id] = text
        return posts

    @staticmethod
    def used_words(day: str) -> list[tuple[str, str]]:
        """(слово, корень) из архива слов дня за последние WORD_REPEAT_DAYS дней до day."""
        since = (datetime.fromisoformat(day) - timedelta(days=WORD_REPEAT_DAYS)).date().isoformat()
        used = []
        for path in sorted(EVENING_DIR.glob("*_word.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.exception("Не удалось прочитать архив слова дня %s", path)
                continue
            if since <= record.get("date", "") < day:
                used.append((record.get("hebrew_with_nikud", ""), record.get("root", "")))
        return used

    def archive_evening_post(self, kind: str, day: str, data: dict, published_html: str):
        EVENING_DIR.mkdir(parents=True, exist_ok=True)
        record = {"type": kind, "date": day, "model": EVENING_MODEL, **data, "published_html": published_html}
        (EVENING_DIR / f"{day}_{kind}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    async def publish_evening_posts(self, start: datetime, end: datetime):
        day = start.date().isoformat()
        posts = await self.day_posts(start, end)
        if len(posts) < EVENING_MIN_POSTS:
            log.info("Вечерние посты за %s не публикую: постов %d (нужно %d)",
                     day, len(posts), EVENING_MIN_POSTS)
            return

        word_post_ids = set()
        try:
            word = await self.gemini.word_of_day(posts, self.used_words(day))
            word_post_ids.add(word.post_id)
            word_html = format_word_of_day(word, self.original_link(word.post_id))
            self.archive_evening_post("word", day, word.model_dump(), word_html)
            await self.send_signed(word_html, TAGS["word"])
        except Exception as e:
            log.exception("Не удалось опубликовать слово дня за %s", day)
            await self.notify(f"⚠️ Слово дня за {day} не опубликовано\n{e!s:.500}")

        try:
            fact = await self.gemini.fact_of_day(posts, word_post_ids)
            fact_html = format_fact_of_day(fact, self.original_link(fact.post_id))
            self.archive_evening_post("fact", day, fact.model_dump(), fact_html)
            await self.send_signed(fact_html, TAGS["fact"])
        except Exception as e:
            log.exception("Не удалось опубликовать факт дня за %s", day)
            await self.notify(f"⚠️ Факт дня за {day} не опубликован\n{e!s:.500}")

    # ---------- медиа ----------
    async def read_image_texts(self, photos: list) -> list[str]:
        """Переводы текста с картинок (только значимый текст не на русском); ошибки не мешают публикации."""
        texts = []
        for m, path in photos:
            try:
                result = await self.gemini.image_text(str(path))
            except Exception as e:
                log.exception("Не удалось прочитать текст на картинке %s", m.id)
                await self.notify(f"⚠️ Текст на картинке не переведён: {self.original_link(m.id)}\n{e!s:.500}")
                continue
            if result.has_text and (result.language or "").lower() != "ru":
                texts.append(result.russian.strip())
        return texts

    async def prepare_media(self, m, workdir: Path, post_text: str = ""):
        path = Path(await m.download_media(file=str(workdir / str(m.id))))
        is_video = m.video is not None and not m.gif and m.video_note is None
        if not is_video:
            return path, False, ""
        dur = (m.file.duration or 0) / 60
        size_mb = (m.file.size or 0) / 1_048_576
        if dur > MAX_VIDEO_MIN or size_mb > MAX_VIDEO_MB:
            log.info("Видео %s слишком длинное/большое (%.1f мин, %.0f МБ) — без субтитров", m.id, dur, size_mb)
            summary = await self.summarize_video(path, workdir, m, post_text)
            return path, True, summary
        try:
            processed_path, summary = await self.subtitle_video(path, workdir, m, post_text)
            return processed_path, True, summary
        except Exception as e:
            log.exception("Субтитры для %s не получились", m.id)
            await self.notify(f"⚠️ Субтитры не получились, видео опубликовано без них: "
                              f"{self.original_link(m.id)}\n{e!s:.500}")
            # Без субтитров пересказ — единственный способ понять, что говорят в видео.
            try:
                summary = await self.summarize_video(path, workdir, m, post_text)
            except Exception:
                log.exception("Пересказ видео %s не получился", m.id)
                summary = ""
            return path, True, summary

    async def summarize_video(self, path: Path, workdir: Path, m, post_text: str = "") -> str:
        audio = workdir / f"{m.id}.mp3"
        if not await video.extract_audio(path, audio):
            log.info("Видео %s без звука", m.id)
            return ""
        tr = await self.gemini.transcribe(str(audio))
        segments = clean_segments(tr.segments, m.file.duration) if tr.has_speech else []
        if not segments:
            log.info("В видео %s нет речи", m.id)
            return ""
        if (tr.language or "").lower() == "ru":
            russian_segments = clean_segments([
                Segment(start=s.start, end=s.end, source_text=s.source_text,
                        russian=s.source_text or s.russian)
                for s in segments
            ], m.file.duration)
        else:
            russian_segments = await self.gemini.translate_subtitles(segments)
            russian_segments = clean_segments(russian_segments, m.file.duration)
        summary = await self.gemini.summarize_video(russian_segments, post_text)
        return summary[:VIDEO_SUMMARY_TEXT_LIMIT].rstrip()

    async def subtitle_video(self, path: Path, workdir: Path, m, post_text: str = "") -> tuple[Path, str]:
        audio = workdir / f"{m.id}.mp3"
        if not await video.extract_audio(path, audio):
            log.info("Видео %s без звука", m.id)
            return path, ""
        tr = await self.gemini.transcribe(str(audio))
        segments = clean_segments(tr.segments, m.file.duration) if tr.has_speech else []
        if not segments:
            log.info("В видео %s нет речи", m.id)
            return path, ""
        if (tr.language or "").lower() == "ru":
            russian_segments = clean_segments([
                Segment(start=s.start, end=s.end, source_text=s.source_text,
                        russian=s.source_text or s.russian)
                for s in segments
            ], m.file.duration)
            log.info("Видео %s уже на русском", m.id)
        else:
            russian_segments = await self.gemini.translate_subtitles(segments)
            russian_segments = clean_segments(russian_segments, m.file.duration)

        # Речь понятна из субтитров (или видео на русском): пересказ нужен, только если у поста нет текста.
        summary = ""
        if not post_text.strip():
            summary = await self.gemini.summarize_video(russian_segments, post_text)
            summary = summary[:VIDEO_SUMMARY_TEXT_LIMIT].rstrip()
        if (tr.language or "").lower() == "ru":
            return path, summary
        srt = workdir / f"{m.id}_ru.srt"
        srt.write_text(to_srt(russian_segments), encoding="utf-8")
        log.info("Вшиваю субтитры в %s (%d реплик, язык %s)...", m.id, len(russian_segments), tr.language)
        output = await video.burn(path, srt, workdir / f"{m.id}_ru.mp4",
                                  m.file.width or 0, m.file.height or 0)
        return output, summary

    # ---------- обработка поста/альбома ----------
    async def process(self, msgs: list):
        msgs = [m for m in msgs if not self.store.seen(m.id)]
        if not msgs:
            return
        first = msgs[0]
        post_date = getattr(first, "date", None)
        if post_date and (getattr(self, "last_source_ts", None) is None or post_date > self.last_source_ts):
            self.last_source_ts = post_date  # для паузы перед «Откуда фамилия»
        log.info("Пост %s (%d сообщ.)", first.id, len(msgs))

        src_html = next((text for m in msgs if (text := message_text_html(m)).strip()), "")
        if is_advertisement(src_html):
            log.info("Пост %s — реклама, не перевожу и не публикую", first.id)
            return
        media_msgs = [m for m in msgs if m.media and not isinstance(m.media, MessageMediaWebPage)]
        self.archive_post(msgs, src_html)
        if not src_html.strip() and not media_msgs:
            raise RuntimeError(f"Пост {first.id} не содержит текста и медиа")
        translated = await self.gemini.translate_html(src_html) if src_html.strip() else ""
        if src_html.strip() and not htmlmod.unescape(re.sub(r"<[^>]+>", "", translated or "")).strip():
            raise RuntimeError(f"Gemini вернул пустой перевод для поста {first.id}")
        teaser = await self.check_teaser(first.id, src_html)
        open_teaser = self.open_teasers().get(teaser.fulfills_teaser_id)
        reply_to = open_teaser[0] if open_teaser else None
        if reply_to:
            log.info("Пост %s выполняет анонс %s — публикую ответом", first.id, teaser.fulfills_teaser_id)
        post_text = teaser_html(translated) if translated and teaser.is_teaser else translated
        if translated and is_short_hebrew_post(src_html):
            post_text = f"{post_text}\n\n<i>{src_html}</i>"
        footer = self.footer(first.id, teaser=bool(translated and teaser.is_teaser))
        full = f"{post_text}\n\n{footer}" if post_text else footer
        self.archive_post(msgs, src_html, translated, full)

        if not media_msgs:
            try:
                sent = await self.send_text(full, post_text, footer, link_preview=bool(first.web_preview),
                                            reply_to=reply_to)
            except Exception:
                if not reply_to:
                    raise
                log.exception("Ответ на анонс не получился, публикую пост %s без привязки", first.id)
                reply_to = None
                sent = await self.send_text(full, post_text, footer, link_preview=bool(first.web_preview))
            self.after_publish(first, src_html, teaser, sent, reply_to)
            await self.publish_entity_posts(msgs, src_html, sent.id)
            return

        workdir = TMP / str(first.id)
        workdir.mkdir(exist_ok=True)
        try:
            prepared = [await self.prepare_media(m, workdir, src_html) for m in media_msgs]
            files = [str(p) for p, _, _ in prepared]
            image_texts = await self.read_image_texts(
                [(m, path) for m, (path, is_vid, _) in zip(media_msgs, prepared) if not is_vid and getattr(m, "photo", None)])
            if image_texts:
                post_text = with_image_texts(post_text, image_texts)
                full = f"{post_text}\n\n{footer}"
                self.archive_post(msgs, src_html, translated, full)
            long_caption = tg_len(full) > 1024
            caption = footer if long_caption else full

            thumb = None
            if len(files) == 1 and prepared[0][1]:
                thumb = await video.make_thumb(prepared[0][0], workdir / "thumb.jpg")

            async def send_media(reply):
                if len(files) == 1:
                    return await self.client.send_file(
                        self.target, files[0], caption=caption, parse_mode="html",
                        supports_streaming=True, thumb=str(thumb) if thumb else None, reply_to=reply)
                result = await self.client.send_file(
                    self.target, files, caption=[caption] + [""] * (len(files) - 1),
                    parse_mode="html", supports_streaming=True, reply_to=reply)
                return result[0] if isinstance(result, list) else result

            try:
                sent = await send_media(reply_to)
            except Exception:
                if not reply_to:
                    raise
                log.exception("Ответ на анонс не получился, публикую пост %s без привязки", first.id)
                reply_to = None
                sent = await send_media(None)
            self.after_publish(first, src_html, teaser, sent, reply_to)

            if long_caption and post_text:
                await self.send_text(post_text, post_text, None, reply_to=sent.id)
            for _, is_vid, summary in prepared:
                if is_vid and summary:
                    await self.send_signed(video_summary_html(summary), TAGS["translation"], reply_to=sent.id)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        await self.publish_entity_posts(msgs, src_html, sent.id)

    # ---------- анонсы ----------
    def open_teasers(self) -> dict[int, tuple[int, str]]:
        return self.store.open_teasers(time.time() - TEASER_WINDOW_HOURS * 3600)

    async def check_teaser(self, msg_id: int, src_html: str) -> TeaserCheck:
        """Анонс ли пост и выполняет ли он недавний анонс. Ошибка Gemini — пост выходит как обычно."""
        plain = htmlmod.unescape(re.sub(r"<[^>]+>", "", src_html)).strip()
        if not plain:
            return TeaserCheck()
        teasers = {sid: text for sid, (_, text) in self.open_teasers().items() if sid != msg_id}
        # Анонсы короткие; длинный пост проверяем, только если есть чего ждать.
        if not teasers and not is_short_hebrew_post(src_html):
            return TeaserCheck()
        try:
            return await self.gemini.teaser_check(plain, teasers)
        except Exception:
            log.exception("Не удалось проверить анонс для поста %s", msg_id)
            return TeaserCheck()

    def after_publish(self, first, src_html: str, teaser: TeaserCheck, sent, reply_to):
        if reply_to:
            self.store.fulfill_teaser(teaser.fulfills_teaser_id, first.id)
        if teaser.is_teaser and sent is not None:
            ts = first.date.timestamp() if getattr(first, "date", None) else time.time()
            text = htmlmod.unescape(re.sub(r"<[^>]+>", "", src_html)).strip()
            self.store.add_teaser(first.id, sent.id, text, ts)
            log.info("Пост %s — анонс, жду продолжения %d ч", first.id, TEASER_WINDOW_HOURS)

    def comment_kwargs(self, comment_to) -> dict:
        """Параметры отправки комментарием к посту канала от имени самого канала."""
        return {"comment_to": comment_to, "send_as": self.target} if comment_to else {}

    async def send_text(self, full: str, translated: str, footer: str | None,
                        link_preview: bool = False, reply_to=None, comment_to=None):
        """Публикует текст (при необходимости частями); возвращает первое сообщение."""
        extra = self.comment_kwargs(comment_to)
        if tg_len(full) <= 4096:
            return await self.client.send_message(self.target, full, parse_mode="html",
                                                  link_preview=link_preview, reply_to=reply_to, **extra)
        # Слишком длинно: режем по абзацам без разметки.
        plain = htmlmod.unescape(re.sub(r"<[^>]+>", "", translated))
        chunks, cur = [], ""
        for para in plain.split("\n"):
            if len(cur) + len(para) + 1 > 3900:
                chunks.append(cur)
                cur = ""
            cur += para + "\n"
        chunks.append(cur)
        first_sent = None
        for i, ch in enumerate(chunks):
            last = i == len(chunks) - 1
            text = htmlmod.escape(ch.strip())
            if last and footer:
                text += f"\n\n{footer}"
            sent = await self.client.send_message(self.target, text, parse_mode="html",
                                                  link_preview=False, reply_to=reply_to, **extra)
            first_sent = first_sent or sent
        return first_sent

    async def notify(self, text: str):
        try:
            await self.client.send_message(ERROR_CHAT, text, link_preview=False)
        except Exception:
            log.exception("Не удалось отправить уведомление")

    # ---------- очередь ----------
    async def worker(self):
        while True:
            msgs = await self.queue.get()
            try:
                await self.process(msgs)
            except Exception as e:
                log.exception("Ошибка обработки поста %s", msgs[0].id)
                await self.notify(f"❌ Пост не опубликован: {self.original_link(msgs[0].id)}\n{e!s:.800}")
            finally:
                self.store.mark([m.id for m in msgs])
                self.queue.task_done()

    async def enqueue_history(self, msgs: list):
        msgs = sorted((m for m in msgs if m), key=lambda m: m.id)
        groups: list[list] = []
        for m in msgs:
            if m.grouped_id and groups and groups[-1][0].grouped_id == m.grouped_id:
                groups[-1].append(m)
            else:
                groups.append([m])
        for g in groups:
            await self.queue.put(g)
        if groups:
            log.info("В очередь из истории: %d постов", len(groups))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="публиковать в Избранное")
    ap.add_argument("--backfill", type=int, default=0, help="обработать N последних постов")
    ap.add_argument("--retry-entity-profiles", type=int,
                    help="повторно обработать упоминания и карточки из указанного поста")
    ap.add_argument("--evening-now", action="store_true",
                    help="сразу опубликовать слово дня и факт дня по постам за сегодня и выйти")
    args = ap.parse_args()
    if args.retry_entity_profiles is not None and args.backfill:
        ap.error("--retry-entity-profiles нельзя совмещать с --backfill")

    client = TelegramClient(str(BASE / "session"), API_ID, API_HASH)
    await client.start()  # при первом запуске спросит телефон и код
    client.parse_mode = "html"  # m.text будет отдавать HTML с форматированием

    await client.get_dialogs()  # чтобы клиент «знал» канал по числовому ID
    try:
        source = await client.get_entity(as_id(SOURCE))
    except Exception:
        sys.exit("Не нахожу исходный канал. Аккаунт должен быть на него подписан.")
    if not args.dry_run and not TARGET:
        sys.exit("Не задан TARGET_CHANNEL в .env (для проверки запусти с --dry-run)")
    channel = await client.get_entity(as_id(TARGET)) if TARGET else None
    target = "me" if args.dry_run else channel

    store = Store(BASE / ("state_dry.db" if args.dry_run else "state.db"))
    tr = Translator(client, source, target, store, channel)

    if args.evening_now:
        try:
            now = datetime.now(REPORT_TIMEZONE)
            await tr.publish_evening_posts(
                datetime.combine(now.date(), datetime_time.min, REPORT_TIMEZONE), now)
        finally:
            await client.disconnect()
        return

    if args.retry_entity_profiles is not None:
        try:
            await tr.retry_entity_post(args.retry_entity_profiles)
        finally:
            await client.disconnect()
        return

    async def on_message(e):
        if e.message.grouped_id:
            return  # альбомы ловит отдельный обработчик
        await tr.queue.put([e.message])

    async def on_album(e):
        await tr.queue.put(list(e.messages))

    client.add_event_handler(on_message, events.NewMessage(chats=source))
    client.add_event_handler(on_album, events.Album(chats=source))
    asyncio.create_task(tr.worker())
    asyncio.create_task(report_scheduler(tr))

    if args.backfill:
        await tr.enqueue_history(await client.get_messages(source, limit=args.backfill))
    elif store.max_id():
        # догоняем посты, пропущенные пока скрипт был выключен
        await tr.enqueue_history(await client.get_messages(source, min_id=store.max_id(), limit=50))

    log.info("Слушаю «%s» → %s", getattr(source, "title", SOURCE),
             "Избранное" if args.dry_run else getattr(target, "title", TARGET))
    await client.run_until_disconnected()


def daily_report_window(now: datetime) -> tuple[datetime, datetime]:
    local_today = now.astimezone(REPORT_TIMEZONE).date()
    start = datetime.combine(local_today - timedelta(days=1), datetime_time.min, REPORT_TIMEZONE)
    end = datetime.combine(local_today, datetime_time.min, REPORT_TIMEZONE)
    return start, end


def weekly_report_window(report_at: datetime) -> tuple[datetime, datetime]:
    end = report_at.replace(hour=10, minute=0, second=0, microsecond=0).astimezone(REPORT_TIMEZONE)
    start_utc = end.astimezone(timezone.utc) - timedelta(days=7)
    return start_utc.astimezone(REPORT_TIMEZONE), end


async def report_scheduler(translator: Translator):
    while True:
        now = datetime.now(REPORT_TIMEZONE)
        # Дневная статистика за вчера — в 10:00, кроме субботы. В воскресенье после неё — недельная.
        if now.weekday() != 5 and now.hour >= REPORT_HOUR:
            daily_start, daily_end = daily_report_window(now)
            period_key = daily_start.date().isoformat()
            if not translator.store.report_sent("daily", period_key):
                try:
                    await translator.publish_mention_report(
                        daily_start, daily_end,
                        f"Кто упоминался в канале Амита Сегаля {daily_start:%d.%m.%Y}")
                except Exception as e:
                    log.exception("Не удалось отправить ежедневную статистику за %s", period_key)
                    await translator.notify(f"⚠️ Не удалось отправить ежедневную статистику за "
                                            f"{period_key}\n{e!s:.500}")
                else:
                    translator.store.mark_report_sent("daily", period_key)

        if now.weekday() == 6 and now.hour >= REPORT_HOUR:
            scheduled_at = now.replace(hour=10, minute=0, second=0, microsecond=0)
            weekly_start, weekly_end = weekly_report_window(scheduled_at)
            period_key = weekly_end.strftime("%Y-%m-%dT%H:%M%z")
            if not translator.store.report_sent("weekly", period_key):
                try:
                    title = f"Кто упоминался в канале Амита Сегаля за неделю {weekly_start:%d.%m} — {weekly_end:%d.%m.%Y}"
                    await translator.publish_mention_report(weekly_start, weekly_end, title)
                except Exception as e:
                    log.exception("Не удалось отправить еженедельную статистику за %s", period_key)
                    await translator.notify(f"⚠️ Не удалось отправить еженедельную статистику за "
                                            f"{period_key}\n{e!s:.500}")
                else:
                    translator.store.mark_report_sent("weekly", period_key)

            # Админу: кого бот не распознал за ту же неделю.
            if not translator.store.report_sent("unresolved", period_key):
                translator.store.mark_report_sent("unresolved", period_key)  # не повторять при ошибке
                try:
                    await translator.send_unresolved_report(weekly_start, weekly_end)
                except Exception:
                    log.exception("Не удалось отправить отчёт о нераспознанных именах за %s", period_key)

        # «Откуда фамилия»: раз в день, в паузу у Амита дольше часа, в окне часов (не в шаббат).
        today_key = now.date().isoformat()
        if surname_time_allowed(now) and not translator.store.report_sent("surname", today_key):
            try:
                last_post = await translator.last_source_post_time()
                quiet = now - last_post.astimezone(REPORT_TIMEZONE) >= timedelta(minutes=SURNAME_QUIET_MINUTES)
                if quiet and translator.queue.empty():
                    translator.store.mark_report_sent("surname", today_key)  # одна попытка в день
                    await translator.publish_surname_post(now)
            except Exception as e:
                log.exception("Не удалось опубликовать пост о фамилии")
                await translator.notify(f"⚠️ Пост «Откуда фамилия» не опубликован\n{e!s:.500}")

        # Слово и факт дня: не в пятницу (4) и не в субботу (5).
        if now.weekday() not in (4, 5) and now.hour >= EVENING_POST_HOUR:
            day_start = datetime.combine(now.date(), datetime_time.min, REPORT_TIMEZONE)
            period_key = day_start.date().isoformat()
            if not translator.store.report_sent("evening", period_key):
                # Отмечаем сразу: ошибки уже приходят в «Избранное», повторять каждые 30 секунд не нужно.
                translator.store.mark_report_sent("evening", period_key)
                try:
                    await translator.publish_evening_posts(day_start, now)
                except Exception as e:
                    log.exception("Не удалось подготовить вечерние посты за %s", period_key)
                    await translator.notify(f"⚠️ Вечерние посты за {period_key} не опубликованы\n{e!s:.500}")
        await asyncio.sleep(30)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
