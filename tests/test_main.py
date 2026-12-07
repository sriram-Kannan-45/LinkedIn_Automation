"""Unit tests for linkedin_agent.main daily orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from linkedin_agent.image_generator import GeneratedImage
from linkedin_agent.linkedin_publisher import LinkedInPublishError, PublishedPostResult
from linkedin_agent.main import PipelineExecutionError, run_daily_pipeline
from linkedin_agent.post_generator import GeneratedPost
from linkedin_agent.rss_collector import NewsArticle
from linkedin_agent.storage import AgentStorage


def _article(url: str = "https://example.com/ai-post", title: str = "Agentic AI Launch") -> NewsArticle:
    return NewsArticle(
        title=title,
        url=url,
        source="TechCrunch AI",
        published_at=datetime.now(timezone.utc),
        summary="Agentic AI workflow update.",
        matched_keywords=("agentic ai",),
        relevance_score=10,
    )


def _post(url: str = "https://example.com/ai-post") -> GeneratedPost:
    return GeneratedPost(
        post_text=(
            "Enterprise AI teams are adopting agentic pipelines for automation.\n\n"
            f"Source: {url}\n\n#AI #AgenticAI"
        ),
        image_prompt="Isometric dark-mode AI architecture illustration",
        model_used="openai/gpt-oss-120b",
        hashtags=("#AI", "#AgenticAI"),
    )


class DailyPipelineTests(unittest.TestCase):
    @patch("linkedin_agent.main.collect_news")
    def test_skips_when_already_posted_today(self, mock_collect: object) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "agent.db"
            with AgentStorage(db_path) as db:
                db.save_articles([_article()])
                art_id = db.get_article_id_by_url("https://example.com/ai-post")
                assert art_id is not None
                post_id = db.create_pending_post(art_id, "Posted earlier")
                db.mark_post_published(post_id, "urn:li:share:111")

            outcome = run_daily_pipeline(db_path=db_path, output_dir=tmpdir)
            self.assertEqual(outcome.status, "skipped_already_posted")
            mock_collect.assert_not_called()  # type: ignore[attr-defined]

    @patch("linkedin_agent.main.publish_image_post")
    @patch("linkedin_agent.main.verify_linkedin_credentials", return_value="sub123")
    @patch("linkedin_agent.main.generate_post_image")
    @patch("linkedin_agent.main.generate_linkedin_post")
    @patch("linkedin_agent.main.verify_article_url", return_value=True)
    @patch("linkedin_agent.main.collect_news")
    def test_dry_run_does_not_publish_or_mark_posted(
        self,
        mock_collect: object,
        _mock_url: object,
        mock_gen_post: object,
        mock_gen_img: object,
        _mock_li_check: object,
        mock_publish: object,
    ) -> None:
        mock_collect.return_value = [_article()]  # type: ignore[attr-defined]
        mock_gen_post.return_value = _post()  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmpdir:
            img_file = Path(tmpdir) / "poster.jpg"
            img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 2048)
            mock_gen_img.return_value = GeneratedImage(  # type: ignore[attr-defined]
                file_path=img_file,
                mime_type="image/jpeg",
                provider="cloudflare",
                model_used="@cf/black-forest-labs/flux-1-schnell",
                size_bytes=2052,
            )

            db_path = Path(tmpdir) / "agent.db"
            outcome = run_daily_pipeline(db_path=db_path, output_dir=tmpdir, dry_run=True)

            self.assertEqual(outcome.status, "dry_run")
            mock_publish.assert_not_called()  # type: ignore[attr-defined]
            with AgentStorage(db_path) as db:
                self.assertFalse(db.has_posted_today())
                self.assertEqual(db.get_stats()["published_posts"], 0)

    @patch("linkedin_agent.main.publish_image_post")
    @patch("linkedin_agent.main.verify_linkedin_credentials", return_value="sub123")
    @patch("linkedin_agent.main.generate_post_image")
    @patch("linkedin_agent.main.generate_linkedin_post")
    @patch("linkedin_agent.main.verify_article_url", return_value=True)
    @patch("linkedin_agent.main.collect_news")
    def test_live_run_publishes_and_persists_in_sqlite(
        self,
        mock_collect: object,
        _mock_url: object,
        mock_gen_post: object,
        mock_gen_img: object,
        _mock_li_check: object,
        mock_publish: object,
    ) -> None:
        mock_collect.return_value = [_article()]  # type: ignore[attr-defined]
        mock_gen_post.return_value = _post()  # type: ignore[attr-defined]
        mock_publish.return_value = PublishedPostResult(  # type: ignore[attr-defined]
            post_urn="urn:li:share:987654",
            image_urn="urn:li:image:abc",
            status_code=201,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            img_file = Path(tmpdir) / "poster.jpg"
            img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 2048)
            mock_gen_img.return_value = GeneratedImage(  # type: ignore[attr-defined]
                file_path=img_file,
                mime_type="image/jpeg",
                provider="cloudflare",
                model_used="@cf/black-forest-labs/flux-1-schnell",
                size_bytes=2052,
            )

            db_path = Path(tmpdir) / "agent.db"
            outcome = run_daily_pipeline(db_path=db_path, output_dir=tmpdir, dry_run=False)
            self.assertEqual(outcome.status, "published")
            assert outcome.published_result is not None
            self.assertEqual(outcome.published_result.post_urn, "urn:li:share:987654")

            with AgentStorage(db_path) as db:
                self.assertTrue(db.has_posted_today())
                self.assertEqual(db.get_stats()["published_posts"], 1)

    @patch("linkedin_agent.main.publish_image_post", side_effect=LinkedInPublishError("HTTP 500"))
    @patch("linkedin_agent.main.verify_linkedin_credentials", return_value="sub123")
    @patch("linkedin_agent.main.generate_post_image")
    @patch("linkedin_agent.main.generate_linkedin_post")
    @patch("linkedin_agent.main.verify_article_url", return_value=True)
    @patch("linkedin_agent.main.collect_news")
    def test_publish_failure_records_failed_attempt_and_does_not_mark_today_posted(
        self,
        mock_collect: object,
        _mock_url: object,
        mock_gen_post: object,
        mock_gen_img: object,
        _mock_li_check: object,
        _mock_publish: object,
    ) -> None:
        mock_collect.return_value = [_article()]  # type: ignore[attr-defined]
        mock_gen_post.return_value = _post()  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmpdir:
            img_file = Path(tmpdir) / "poster.jpg"
            img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 2048)
            mock_gen_img.return_value = GeneratedImage(  # type: ignore[attr-defined]
                file_path=img_file,
                mime_type="image/jpeg",
                provider="cloudflare",
                model_used="@cf/black-forest-labs/flux-1-schnell",
                size_bytes=2052,
            )

            db_path = Path(tmpdir) / "agent.db"
            with self.assertRaises(PipelineExecutionError):
                run_daily_pipeline(db_path=db_path, output_dir=tmpdir, dry_run=False)

            with AgentStorage(db_path) as db:
                self.assertFalse(db.has_posted_today())
                self.assertEqual(db.get_stats()["failed_attempts"], 1)
                recent = db.get_recent_posts(limit=1)
                self.assertEqual(recent[0].status, "failed")
                self.assertIn("HTTP 500", recent[0].error_message or "")

    @patch("linkedin_agent.main.publish_image_post")
    @patch("linkedin_agent.main.verify_linkedin_credentials", return_value="sub123")
    @patch("linkedin_agent.main.generate_post_image")
    @patch("linkedin_agent.main.generate_linkedin_post")
    @patch("linkedin_agent.main.verify_article_url", return_value=True)
    @patch("linkedin_agent.main.collect_news")
    def test_falls_back_to_7_day_window_when_72h_has_no_articles(
        self,
        mock_collect: object,
        _mock_url: object,
        mock_gen_post: object,
        mock_gen_img: object,
        _mock_li_check: object,
        mock_publish: object,
    ) -> None:
        mock_collect.side_effect = [[], [_article()]]  # type: ignore[attr-defined]
        mock_gen_post.return_value = _post()  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmpdir:
            img_file = Path(tmpdir) / "poster.jpg"
            img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 2048)
            mock_gen_img.return_value = GeneratedImage(  # type: ignore[attr-defined]
                file_path=img_file,
                mime_type="image/jpeg",
                provider="cloudflare",
                model_used="@cf/black-forest-labs/flux-1-schnell",
                size_bytes=2052,
            )

            db_path = Path(tmpdir) / "agent.db"
            outcome = run_daily_pipeline(db_path=db_path, output_dir=tmpdir, dry_run=True)

        self.assertEqual(outcome.status, "dry_run")
        self.assertEqual(mock_collect.call_count, 2)  # type: ignore[attr-defined]
        mock_publish.assert_not_called()  # type: ignore[attr-defined]

    @patch("linkedin_agent.main.publish_image_post")
    @patch("linkedin_agent.main.verify_linkedin_credentials", return_value="sub123")
    @patch("linkedin_agent.main.generate_post_image")
    @patch("linkedin_agent.main.generate_linkedin_post")
    @patch("linkedin_agent.main.verify_article_url", return_value=True)
    @patch("linkedin_agent.main.collect_news")
    def test_force_live_publishes_extra_test_post_without_blocking_daily_slot(
        self,
        mock_collect: object,
        _mock_url: object,
        mock_gen_post: object,
        mock_gen_img: object,
        _mock_li_check: object,
        mock_publish: object,
    ) -> None:
        first_art = _article("https://example.com/first", "First Today Story")
        second_art = _article("https://example.com/second", "Manual Test Story")
        mock_collect.return_value = [second_art]  # type: ignore[attr-defined]
        mock_gen_post.return_value = _post(second_art.url)  # type: ignore[attr-defined]
        mock_publish.return_value = PublishedPostResult(  # type: ignore[attr-defined]
            post_urn="urn:li:share:manual-test",
            image_urn="urn:li:image:manual-img",
            status_code=201,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            img_file = Path(tmpdir) / "poster.jpg"
            img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 2048)
            mock_gen_img.return_value = GeneratedImage(  # type: ignore[attr-defined]
                file_path=img_file,
                mime_type="image/jpeg",
                provider="cloudflare",
                model_used="@cf/black-forest-labs/flux-1-schnell",
                size_bytes=2052,
            )

            db_path = Path(tmpdir) / "agent.db"
            with AgentStorage(db_path) as db:
                db.save_articles([first_art])
                art1_id = db.get_article_id_by_url(first_art.url)
                assert art1_id is not None
                p1 = db.create_pending_post(art1_id, "Normal daily post")
                db.mark_post_published(p1, "urn:li:share:daily-1")

            outcome = run_daily_pipeline(
                db_path=db_path, output_dir=tmpdir, force_live=True
            )
            self.assertEqual(outcome.status, "published")
            with AgentStorage(db_path) as db:
                urls, _ = db.get_published_history()
                self.assertIn(second_art.url, urls)
                recent = db.get_recent_posts(limit=1)
                self.assertEqual(recent[0].status, "test_published")


if __name__ == "__main__":
    unittest.main()
