"""RSS news collection, filtering, deduplication, and link verification."""

from __future__ import annotations

import calendar
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from html import unescape
from html.parser import HTMLParser
import logging
import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import feedparser
import requests

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 15
DEFAULT_MAX_AGE_HOURS = 72
DEFAULT_SUMMARY_MAX_CHARS = 500
USER_AGENT = (
    "LinkedInAIAgent/1.0 (+https://github.com/sriram-Kannan-45/LinkedIn_Automation)"
)

TRACKING_QUERY_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "ref",
        "source",
    }
)

# Keywords weighted by alignment with AI, LLMs, Agentic AI, RAG, and AI automation.
KEYWORD_WEIGHTS: dict[str, int] = {
    "agentic ai": 4,
    "ai agent": 4,
    "ai agents": 4,
    "ai automation": 4,
    "retrieval-augmented": 4,
    "rag": 4,
    "model context protocol": 4,
    "mcp": 3,
    "large language model": 3,
    "large language models": 3,
    "llm": 3,
    "llms": 3,
    "foundation model": 3,
    "reasoning model": 3,
    "open weights": 3,
    "fine-tuning": 3,
    "generative ai": 3,
    "multimodal": 3,
    "inference": 3,
    "openai": 2,
    "anthropic": 2,
    "claude": 2,
    "gemini": 2,
    "deepmind": 2,
    "hugging face": 2,
    "nvidia": 2,
    "gpt": 2,
    "llama": 2,
    "mistral": 2,
    "machine learning": 2,
    "deep learning": 2,
    "neural network": 2,
    "artificial intelligence": 2,
    "automation": 2,
    "robotics": 2,
    "transformer": 2,
    "ai": 1,
    "gpu": 1,
}

EXCLUDED_TERMS = (
    "holiday party",
    "gift guide",
    "promo code",
    "coupon",
    "deal of the day",
    "black friday",
    "cyber monday",
    "horoscope",
    "celebrity",
)

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "new",
        "of",
        "on",
        "or",
        "says",
        "say",
        "that",
        "the",
        "their",
        "this",
        "to",
        "using",
        "with",
    }
)

# High-frequency AI domain words excluded from the 3-token shared-topic heuristic
# so unrelated articles on the same broad topic are not collapsed together.
GENERIC_TOPIC_TOKENS = frozenset(
    {
        "agent",
        "agents",
        "ai",
        "app",
        "apps",
        "cloud",
        "code",
        "data",
        "llm",
        "llms",
        "model",
        "models",
        "open",
        "platform",
        "system",
        "systems",
        "tech",
        "tool",
        "tools",
    }
)

_KEYWORD_PATTERNS: tuple[tuple[str, int, re.Pattern[str]], ...] = tuple(
    (
        term,
        weight,
        re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE),
    )
    for term, weight in KEYWORD_WEIGHTS.items()
)

_EXCLUDED_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
    for term in EXCLUDED_TERMS
)


@dataclass(frozen=True)
class FeedSource:
    """Configuration for a single RSS/Atom news source."""

    name: str
    url: str


@dataclass(frozen=True)
class NewsArticle:
    """Normalized, filtered news article ready for downstream steps."""

    title: str
    url: str
    source: str
    published_at: datetime
    summary: str
    matched_keywords: tuple[str, ...]
    relevance_score: int


DEFAULT_FEEDS: tuple[FeedSource, ...] = (
    FeedSource("OpenAI News", "https://openai.com/news/rss.xml"),
    FeedSource("Google AI Blog", "https://blog.google/technology/ai/rss/"),
    FeedSource("Google DeepMind", "https://deepmind.google/blog/rss.xml"),
    FeedSource("Hugging Face Blog", "https://huggingface.co/blog/feed.xml"),
    FeedSource("NVIDIA Developer Blog", "https://developer.nvidia.com/blog/feed/"),
    FeedSource(
        "TechCrunch AI",
        "https://techcrunch.com/category/artificial-intelligence/feed/",
    ),
    FeedSource("MIT Technology Review", "https://www.technologyreview.com/feed/"),
    FeedSource(
        "Ars Technica Tech Lab",
        "https://feeds.arstechnica.com/arstechnica/technology-lab",
    ),
    FeedSource(
        "MIT News AI",
        "https://news.mit.edu/rss/topic/artificial-intelligence2",
    ),
)


class _TextExtractor(HTMLParser):
    """Lightweight HTML-to-text parser using Python's standard library."""

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        return " ".join("".join(self._parts).split())


def clean_html_text(raw_text: str, max_chars: int = DEFAULT_SUMMARY_MAX_CHARS) -> str:
    """Strip HTML tags, decode entities, normalize whitespace, and truncate cleanly."""
    if not raw_text:
        return ""
    extractor = _TextExtractor()
    extractor.feed(unescape(raw_text))
    extractor.close()
    cleaned = extractor.get_text()
    if max_chars > 0 and len(cleaned) > max_chars:
        truncated = cleaned[: max_chars - 3].rsplit(" ", 1)[0].strip()
        return f"{truncated}..." if truncated else f"{cleaned[: max_chars - 3]}..."
    return cleaned


def normalize_url(raw_url: str) -> str | None:
    """Return a canonical http(s) URL without tracking params, or None if invalid."""
    if not raw_url or not isinstance(raw_url, str):
        return None
    parsed = urlparse(raw_url.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None

    filtered_query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=False)
        if not key.lower().startswith("utm_")
        and key.lower() not in TRACKING_QUERY_PARAMS
    ]
    normalized_path = parsed.path.rstrip("/") or "/"
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            normalized_path,
            "",
            urlencode(filtered_query),
            "",
        )
    )


def _extract_published_datetime(entry: object) -> datetime | None:
    """Extract a UTC-aware datetime from a feedparser entry."""
    for attr in ("published_parsed", "updated_parsed"):
        parsed_time = getattr(entry, attr, None)
        if parsed_time is None and isinstance(entry, dict):
            parsed_time = entry.get(attr)
        if parsed_time is not None:
            timestamp = calendar.timegm(parsed_time)
            return datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return None


def _extract_raw_summary(entry: object) -> str:
    """Pick the richest available summary/content field from a feed entry."""
    summary = getattr(entry, "summary", "") or (
        entry.get("summary", "") if isinstance(entry, dict) else ""
    )
    if summary:
        return str(summary)

    content = getattr(entry, "content", None) or (
        entry.get("content") if isinstance(entry, dict) else None
    )
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict):
            return str(first.get("value", ""))
        return str(getattr(first, "value", ""))
    return ""


def score_article_relevance(title: str, summary: str) -> tuple[int, tuple[str, ...]]:
    """Score AI/tech relevance using word boundaries; returns (0, ()) if excluded."""
    combined = f"{title} {summary}".strip()
    if any(pattern.search(combined) for pattern in _EXCLUDED_PATTERNS):
        return 0, ()

    score = 0
    matched: list[str] = []
    for term, weight, pattern in _KEYWORD_PATTERNS:
        in_title = bool(pattern.search(title))
        in_summary = bool(pattern.search(summary))
        if in_title or in_summary:
            matched.append(term)
            # Matches in the headline are a much stronger signal of the article's core topic.
            score += weight * 2 if in_title else weight

    return score, tuple(matched)


def _tokenize_title(title: str) -> set[str]:
    """Return normalized meaningful words from a headline for similarity checks."""
    tokens = re.findall(r"[a-z0-9]+", title.lower())
    return {token for token in tokens if len(token) > 2 and token not in STOPWORDS}


def are_titles_similar(title_a: str, title_b: str) -> bool:
    """Detect duplicate or cross-outlet coverage of the same story."""
    norm_a = " ".join(re.findall(r"[a-z0-9]+", title_a.lower()))
    norm_b = " ".join(re.findall(r"[a-z0-9]+", title_b.lower()))
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if SequenceMatcher(None, norm_a, norm_b).ratio() >= 0.78:
        return True

    tokens_a = _tokenize_title(title_a)
    tokens_b = _tokenize_title(title_b)
    if len(tokens_a) >= 4 and len(tokens_b) >= 4:
        overlap = len(tokens_a & tokens_b)
        min_len = min(len(tokens_a), len(tokens_b))
        if overlap / min_len >= 0.65:
            return True

    specific_overlap = (tokens_a & tokens_b) - GENERIC_TOPIC_TOKENS
    if len(specific_overlap) >= 3:
        return True
    return False


def fetch_feed_entries(
    feed: FeedSource,
    *,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> list[object]:
    """Fetch and parse raw entries from one RSS/Atom feed, returning [] on error."""
    http = session or requests
    headers = {"User-Agent": USER_AGENT}
    try:
        response = http.get(feed.url, headers=headers, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Failed to fetch feed '%s' (%s): %s", feed.name, feed.url, exc)
        return []

    parsed = feedparser.parse(response.content)
    if getattr(parsed, "bozo", False) and not getattr(parsed, "entries", None):
        logger.warning(
            "Malformed XML with no entries for '%s': %s",
            feed.name,
            getattr(parsed, "bozo_exception", "unknown parse error"),
        )
        return []

    return list(getattr(parsed, "entries", []))


def filter_and_deduplicate(
    raw_entries: Iterable[tuple[FeedSource, object]],
    *,
    now: datetime | None = None,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
    min_relevance_score: int = 2,
    seen_urls: Iterable[str] = (),
    seen_titles: Sequence[str] = (),
) -> list[NewsArticle]:
    """Normalize, validate, relevance-filter, and deduplicate raw feed entries."""
    current_time = now or datetime.now(timezone.utc)
    cutoff = current_time - timedelta(hours=max_age_hours)

    known_urls: set[str] = {
        norm for url in seen_urls if (norm := normalize_url(url)) is not None
    }
    known_titles: list[str] = [title for title in seen_titles if title.strip()]
    candidates: list[NewsArticle] = []

    for feed, entry in raw_entries:
        raw_title = getattr(entry, "title", "") or (
            entry.get("title", "") if isinstance(entry, dict) else ""
        )
        title = clean_html_text(str(raw_title), max_chars=240)
        raw_link = getattr(entry, "link", "") or (
            entry.get("link", "") if isinstance(entry, dict) else ""
        )
        url = normalize_url(str(raw_link))
        published_at = _extract_published_datetime(entry)

        if not title or url is None or published_at is None:
            continue
        if published_at < cutoff or published_at > current_time + timedelta(hours=1):
            continue
        if url in known_urls:
            continue

        summary = clean_html_text(_extract_raw_summary(entry))
        score, matched_keywords = score_article_relevance(title, summary)
        if score < min_relevance_score:
            continue

        candidates.append(
            NewsArticle(
                title=title,
                url=url,
                source=feed.name,
                published_at=published_at,
                summary=summary,
                matched_keywords=matched_keywords,
                relevance_score=score,
            )
        )

    # Sort best & newest first before cross-outlet title deduplication so we keep the strongest version.
    candidates.sort(key=lambda item: (item.relevance_score, item.published_at), reverse=True)

    unique_articles: list[NewsArticle] = []
    for article in candidates:
        if article.url in known_urls:
            continue
        if any(are_titles_similar(article.title, existing) for existing in known_titles):
            continue
        known_urls.add(article.url)
        known_titles.append(article.title)
        unique_articles.append(article)

    return unique_articles


def verify_article_url(
    url: str,
    *,
    session: requests.Session | None = None,
    timeout: int = 10,
) -> bool:
    """Verify that a candidate article URL is valid and responds with HTTP < 400."""
    if normalize_url(url) is None:
        return False

    http = session or requests
    headers = {"User-Agent": USER_AGENT}
    try:
        response = http.head(url, headers=headers, timeout=timeout, allow_redirects=True)
        if response.status_code in {403, 405}:
            response.close()
            response = http.get(
                url, headers=headers, timeout=timeout, allow_redirects=True, stream=True
            )
        status = response.status_code
        response.close()
        return status < 400
    except requests.RequestException as exc:
        logger.warning("URL verification failed for %s: %s", url, exc)
        return False


def collect_news(
    feeds: Sequence[FeedSource] = DEFAULT_FEEDS,
    *,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
    min_relevance_score: int = 2,
    seen_urls: Iterable[str] = (),
    seen_titles: Sequence[str] = (),
    limit: int = 15,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> list[NewsArticle]:
    """Collect, filter, and deduplicate recent AI & tech news across configured feeds."""
    raw_entries: list[tuple[FeedSource, object]] = []
    with requests.Session() as session:
        for feed in feeds:
            entries = fetch_feed_entries(feed, session=session, timeout=timeout)
            raw_entries.extend((feed, entry) for entry in entries)

    articles = filter_and_deduplicate(
        raw_entries,
        max_age_hours=max_age_hours,
        min_relevance_score=min_relevance_score,
        seen_urls=seen_urls,
        seen_titles=seen_titles,
    )
    return articles[:limit] if limit > 0 else articles


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    collected = collect_news(limit=10)
    print(f"Collected {len(collected)} unique AI/tech articles (last {DEFAULT_MAX_AGE_HOURS}h):\n")
    for idx, item in enumerate(collected, start=1):
        verified = verify_article_url(item.url)
        print(
            f"{idx}. [{item.source}] (score={item.relevance_score}, verified={verified}) "
            f"{item.title}\n"
            f"   Published: {item.published_at.isoformat()}\n"
            f"   Keywords : {', '.join(item.matched_keywords)}\n"
            f"   Link     : {item.url}\n"
        )
