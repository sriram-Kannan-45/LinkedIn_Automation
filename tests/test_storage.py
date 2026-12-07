"""Unit tests for linkedin_agent.storage."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from linkedin_agent.rss_collector import NewsArticle
from linkedin_agent.storage import POST_TIMEZONE, AgentStorage, DailyPostLimitError


def _make_article(
    url: str,
    title: str,
    *,
    score: int = 5,
    published_at: datetime | None = None,
) -> NewsArticle:
    return NewsArticle(
        title=title,
        url=url,
        source="Test Feed",
        published_at=published_at or datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc),
        summary="Summary about Agentic AI and RAG.",
        matched_keywords=("agentic ai", "rag"),
        relevance_score=score,
    )


class AgentStorageTests(unittest.TestCase):
    def test_save_articles_deduplicates_by_canonical_url(self) -> None:
        a1 = _make_article(
            "https://example.com/ai-news?utm_source=rss",
            "Agentic AI Launch",
            score=8,
        )
        a1_dup = _make_article(
            "https://example.com/ai-news",
            "Agentic AI Launch",
            score=8,
        )
        a2 = _make_article("https://example.com/llm-rag", "RAG Benchmark", score=6)

        with AgentStorage(":memory:") as db:
            inserted_first = db.save_articles([a1, a1_dup, a2])
            inserted_second = db.save_articles([a1, a2])
            self.assertEqual(inserted_first, 2)
            self.assertEqual(inserted_second, 0)
            self.assertEqual(db.get_stats()["total_articles"], 2)

    def test_daily_limit_enforces_one_published_post_per_day(self) -> None:
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        a1 = _make_article("https://example.com/post-1", "Post 1", score=10, published_at=now)
        a2 = _make_article("https://example.com/post-2", "Post 2", score=9, published_at=now)

        with AgentStorage(":memory:") as db:
            db.save_articles([a1, a2])
            id1 = db.get_article_id_by_url(a1.url)
            id2 = db.get_article_id_by_url(a2.url)
            assert id1 is not None and id2 is not None

            # A failed attempt on the same day must not block another attempt.
            failed_id = db.record_failed_attempt(id2, "Groq timeout", created_at=now)
            self.assertGreater(failed_id, 0)
            self.assertFalse(db.has_posted_today(now.date()))

            post_id = db.create_pending_post(
                id1,
                "Post text about Post 1",
                image_prompt="Clean tech visual",
                image_path="output/post1.png",
                created_at=now,
            )
            db.mark_post_published(post_id, "urn:li:share:12345", published_at=now)

            self.assertTrue(db.has_posted_today(now.date()))
            with self.assertRaises(DailyPostLimitError):
                db.create_pending_post(id2, "Second post today", created_at=now)

    def test_same_article_cannot_be_published_twice_even_on_next_day(self) -> None:
        day1 = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        day2 = day1 + timedelta(days=1)
        article = _make_article("https://example.com/only-once", "Only Once", published_at=day1)

        with AgentStorage(":memory:") as db:
            db.save_articles([article])
            article_id = db.get_article_id_by_url(article.url)
            assert article_id is not None

            p1 = db.create_pending_post(article_id, "Day 1 post", created_at=day1)
            db.mark_post_published(p1, "urn:li:share:111", published_at=day1)

            p2 = db.create_pending_post(article_id, "Day 2 duplicate", created_at=day2)
            with self.assertRaises(DailyPostLimitError):
                db.mark_post_published(p2, "urn:li:share:222", published_at=day2)

    def test_get_next_unpublished_article_skips_published_stale_and_repeated_failures(self) -> None:
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        stale = _make_article(
            "https://example.com/stale",
            "Stale News",
            score=20,
            published_at=now - timedelta(hours=100),
        )
        failed_twice = _make_article(
            "https://example.com/flaky",
            "Flaky News",
            score=15,
            published_at=now - timedelta(hours=2),
        )
        winner = _make_article(
            "https://example.com/winner",
            "Winner News",
            score=10,
            published_at=now - timedelta(hours=1),
        )

        with AgentStorage(":memory:") as db:
            db.save_articles([stale, failed_twice, winner])
            flaky_id = db.get_article_id_by_url(failed_twice.url)
            assert flaky_id is not None
            db.record_failed_attempt(flaky_id, "Err 1", created_at=now)
            db.record_failed_attempt(flaky_id, "Err 2", created_at=now)

            picked = db.get_next_unpublished_article(
                max_age_hours=72, max_failed_attempts=2, now=now
            )
            self.assertIsNotNone(picked)
            assert picked is not None
            self.assertEqual(picked.article.url, winner.url)

    def test_file_persistence_and_published_history(self) -> None:
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        article = _make_article("https://example.com/persisted", "Persisted AI Story", published_at=now)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "nested" / "agent.db"
            with AgentStorage(db_file) as db:
                db.save_articles([article])
                article_id = db.get_article_id_by_url(article.url)
                assert article_id is not None
                post_id = db.create_pending_post(article_id, "Insightful post", created_at=now)
                db.mark_post_published(post_id, "urn:li:share:999", published_at=now)

            with AgentStorage(db_file) as reopened:
                urls, titles = reopened.get_published_history()
                recent = reopened.get_recent_posts()
                stats = reopened.get_stats()

                self.assertEqual(urls, {"https://example.com/persisted"})
                self.assertEqual(titles, ["Persisted AI Story"])
                self.assertEqual(len(recent), 1)
                self.assertEqual(recent[0].linkedin_post_urn, "urn:li:share:999")
                self.assertEqual(stats["published_posts"], 1)

    def test_ist_3am_counts_as_new_day_even_after_previous_evening_post(self) -> None:
        # 2026-12-07 20:52 IST (15:22 UTC) and 2026-12-08 03:00 IST (2026-12-07 21:30 UTC)
        dec7_evening_utc = datetime(2026, 12, 7, 15, 22, tzinfo=timezone.utc)
        dec8_3am_ist_as_utc = datetime(2026, 12, 7, 21, 30, tzinfo=timezone.utc)

        a1 = _make_article("https://example.com/dec7", "Dec 7 Story", published_at=dec7_evening_utc)
        a2 = _make_article("https://example.com/dec8", "Dec 8 Story", published_at=dec8_3am_ist_as_utc)

        with AgentStorage(":memory:") as db:
            db.save_articles([a1, a2])
            id1 = db.get_article_id_by_url(a1.url)
            id2 = db.get_article_id_by_url(a2.url)
            assert id1 is not None and id2 is not None

            p1 = db.create_pending_post(id1, "Dec 7 evening", created_at=dec7_evening_utc)
            db.mark_post_published(p1, "urn:li:share:701", published_at=dec7_evening_utc)

            self.assertTrue(db.has_posted_today(dec7_evening_utc.astimezone(POST_TIMEZONE).date()))
            self.assertFalse(
                db.has_posted_today(dec8_3am_ist_as_utc.astimezone(POST_TIMEZONE).date())
            )
            p2 = db.create_pending_post(id2, "Dec 8 3AM IST", created_at=dec8_3am_ist_as_utc)
            db.mark_post_published(p2, "urn:li:share:702", published_at=dec8_3am_ist_as_utc)
            self.assertEqual(db.get_stats()["published_posts"], 2)


if __name__ == "__main__":
    unittest.main()
