"""Unit tests for linkedin_agent.rss_collector."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import time
import unittest
from unittest.mock import MagicMock, patch

import requests

from linkedin_agent.rss_collector import (
    FeedSource,
    are_titles_similar,
    clean_html_text,
    collect_news,
    fetch_feed_entries,
    filter_and_deduplicate,
    normalize_url,
    score_article_relevance,
    verify_article_url,
)


def _struct_time_from_dt(dt: datetime) -> time.struct_time:
    return dt.utctimetuple()


class RssCollectorTests(unittest.TestCase):
    def test_clean_html_text_strips_tags_and_collapses_whitespace(self) -> None:
        raw = '<img alt="x" src="a.png"><p>Agentic   AI &amp; RAG   pipelines</p>'
        self.assertEqual(clean_html_text(raw), "Agentic AI & RAG pipelines")

    def test_clean_html_text_truncates_on_word_boundary(self) -> None:
        text = "Agentic AI systems automate enterprise retrieval workflows reliably"
        truncated = clean_html_text(text, max_chars=30)
        self.assertTrue(truncated.endswith("..."))
        self.assertLessEqual(len(truncated), 30)

    def test_normalize_url_strips_tracking_and_rejects_invalid(self) -> None:
        cleaned = normalize_url(
            "HTTPS://Example.COM/news/ai-post/?utm_source=rss&id=42&fbclid=abc#top"
        )
        self.assertEqual(cleaned, "https://example.com/news/ai-post?id=42")
        self.assertIsNone(normalize_url("ftp://example.com/feed"))
        self.assertIsNone(normalize_url("not-a-url"))

    def test_score_article_relevance_uses_word_boundaries_and_exclusions(self) -> None:
        # "said" and "daily" contain "ai" as a substring, so word boundaries must reject them.
        score, matched = score_article_relevance("He said daily rain continues", "Weather report")
        self.assertEqual(score, 0)
        self.assertEqual(matched, ())

        ai_score, ai_matched = score_article_relevance(
            "Building Agentic AI with RAG", "Enterprise LLM automation overview"
        )
        self.assertGreaterEqual(ai_score, 10)
        self.assertIn("agentic ai", ai_matched)
        self.assertIn("rag", ai_matched)

        excluded_score, _ = score_article_relevance(
            "OpenAI venue hosts holiday party", "AI executives attend event"
        )
        self.assertEqual(excluded_score, 0)

    def test_are_titles_similar_catches_cross_outlet_duplicates(self) -> None:
        t1 = "Joint statement from OpenAI and Anthropic on recent advances in cryptography"
        t2 = "OpenAI and Anthropic say newfound cryptography vulnerabilities aren't an immediate threat"
        t3 = "NVIDIA NIM tuning doubles throughput for open weights inference"
        t4 = "OpenAI and Microsoft launch new enterprise AI tools"
        t5 = "OpenAI and Microsoft expand cloud data platform"
        self.assertTrue(are_titles_similar(t1, t2))
        self.assertFalse(are_titles_similar(t1, t3))
        self.assertFalse(are_titles_similar(t4, t5))

    def test_filter_and_deduplicate_applies_recency_seen_history_and_dedup(self) -> None:
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        fresh = _struct_time_from_dt(now - timedelta(hours=4))
        stale = _struct_time_from_dt(now - timedelta(hours=120))

        feed_a = FeedSource("OpenAI News", "https://openai.com/news/rss.xml")
        feed_b = FeedSource("TechCrunch AI", "https://techcrunch.com/ai/feed/")

        raw_entries = [
            (
                feed_a,
                {
                    "title": "New Agentic AI Reasoning Model Launch",
                    "link": "https://openai.com/index/agentic-model/?utm_source=rss",
                    "published_parsed": fresh,
                    "summary": "<p>Supports MCP and RAG workflows.</p>",
                },
            ),
            (
                feed_b,
                {
                    "title": "OpenAI launches new Agentic AI reasoning model",
                    "link": "https://techcrunch.com/2026/12/06/openai-agentic-model/",
                    "published_parsed": fresh,
                    "summary": "Coverage of the launch.",
                },
            ),
            (
                feed_b,
                {
                    "title": "Already Posted LLM Benchmark Update",
                    "link": "https://techcrunch.com/2026/12/06/already-posted/",
                    "published_parsed": fresh,
                    "summary": "LLM inference benchmark.",
                },
            ),
            (
                feed_a,
                {
                    "title": "Old AI Research Article",
                    "link": "https://openai.com/index/old-article/",
                    "published_parsed": stale,
                    "summary": "LLM research.",
                },
            ),
        ]

        results = filter_and_deduplicate(
            raw_entries,
            now=now,
            max_age_hours=72,
            seen_urls=["https://techcrunch.com/2026/12/06/already-posted?utm_medium=social"],
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, "OpenAI News")
        self.assertEqual(results[0].url, "https://openai.com/index/agentic-model")

    def test_fetch_feed_entries_returns_empty_list_on_network_error(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        mock_session.get.side_effect = requests.Timeout("timed out")
        feed = FeedSource("Broken Feed", "https://example.com/rss.xml")
        self.assertEqual(fetch_feed_entries(feed, session=mock_session), [])

    @patch("linkedin_agent.rss_collector.requests.Session")
    def test_collect_news_continues_when_one_feed_fails(self, mock_session_cls: MagicMock) -> None:
        now = datetime.now(timezone.utc)
        pub_str = now.strftime("%a, %d %b %Y %H:%M:%S GMT")
        rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel><title>AI Feed</title>
        <item>
          <title>Enterprise RAG and Agentic AI Automation Guide</title>
          <link>https://example.com/ai-guide</link>
          <pubDate>{pub_str}</pubDate>
          <description>How LLMs automate workflows.</description>
        </item>
        </channel></rss>""".encode("utf-8")

        ok_resp = MagicMock()
        ok_resp.content = rss_xml
        ok_resp.raise_for_status.return_value = None

        session = mock_session_cls.return_value.__enter__.return_value
        session.get.side_effect = [requests.ConnectionError("down"), ok_resp]

        feeds = (
            FeedSource("Down Feed", "https://down.example.com/rss"),
            FeedSource("Healthy Feed", "https://healthy.example.com/rss"),
        )
        articles = collect_news(feeds=feeds)
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].source, "Healthy Feed")
        self.assertEqual(articles[0].url, "https://example.com/ai-guide")

    def test_verify_article_url_handles_head_fallback_and_errors(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        head_405 = MagicMock(status_code=405)
        get_200 = MagicMock(status_code=200)
        mock_session.head.return_value = head_405
        mock_session.get.return_value = get_200

        self.assertTrue(
            verify_article_url("https://example.com/article", session=mock_session)
        )
        head_405.close.assert_called_once()
        get_200.close.assert_called_once()

        mock_session.head.return_value = MagicMock(status_code=404)
        self.assertFalse(
            verify_article_url("https://example.com/missing", session=mock_session)
        )
        self.assertFalse(verify_article_url("invalid-url", session=mock_session))


if __name__ == "__main__":
    unittest.main()
