"""Daily end-to-end orchestrator for collecting AI news and publishing to LinkedIn."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import sys

from dotenv import load_dotenv

from linkedin_agent.image_generator import (
    DEFAULT_OUTPUT_DIR,
    GeneratedImage,
    ImageGenerationError,
    generate_post_image,
)
from linkedin_agent.linkedin_publisher import (
    LinkedInPublishError,
    PublishedPostResult,
    publish_image_post,
    verify_linkedin_credentials,
)
from linkedin_agent.post_generator import (
    GeneratedPost,
    PostGenerationError,
    PostValidationError,
    generate_linkedin_post,
)
from linkedin_agent.rss_collector import (
    are_titles_similar,
    collect_news,
    verify_article_url,
)
from linkedin_agent.storage import AgentStorage, DEFAULT_DB_PATH, StoredArticle

logger = logging.getLogger(__name__)

MAX_CANDIDATE_ATTEMPTS = 3


class PipelineExecutionError(RuntimeError):
    """Raised when the daily publishing pipeline cannot complete."""


@dataclass(frozen=True)
class PipelineOutcome:
    """Result summary returned by one pipeline execution."""

    status: str  # "skipped_already_posted" | "dry_run" | "published"
    article: StoredArticle | None = None
    generated_post: GeneratedPost | None = None
    generated_image: GeneratedImage | None = None
    published_result: PublishedPostResult | None = None


def _pick_verified_candidate(
    db: AgentStorage,
    *,
    seen_titles: list[str],
    max_age_hours: int,
    max_attempts: int = MAX_CANDIDATE_ATTEMPTS,
) -> StoredArticle | None:
    """Select the top unpublished article whose source URL passes live verification."""
    for _ in range(max_attempts):
        candidate = db.get_next_unpublished_article(max_age_hours=max_age_hours)
        if candidate is None:
            return None

        if any(are_titles_similar(candidate.article.title, old) for old in seen_titles):
            db.record_failed_attempt(
                candidate.id,
                "Skipped as near-duplicate of a previously published headline.",
            )
            continue

        if not verify_article_url(candidate.article.url):
            logger.warning("Source URL failed verification: %s", candidate.article.url)
            db.record_failed_attempt(
                candidate.id,
                "Source URL failed live HTTP verification.",
            )
            continue

        return candidate
    return None


def run_daily_pipeline(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    max_age_hours: int = 72,
    dry_run: bool = False,
    force_live: bool = False,
) -> PipelineOutcome:
    """Execute one daily news-to-LinkedIn run with validation, storage, and safety checks."""
    load_dotenv()

    with AgentStorage(db_path) as db:
        if db.has_posted_today() and not force_live and not dry_run:
            logger.info("A post has already been published today; skipping run.")
            return PipelineOutcome(status="skipped_already_posted")

        if not dry_run:
            # Fail fast before generating text/images if the LinkedIn token is missing or expired.
            verify_linkedin_credentials()

        seen_urls, seen_titles = db.get_published_history()
        fresh_articles = collect_news(
            max_age_hours=max_age_hours,
            seen_urls=seen_urls,
            seen_titles=seen_titles,
        )
        inserted = db.save_articles(fresh_articles)
        logger.info(
            "Collected %d filtered articles (%d new saved to SQLite).",
            len(fresh_articles),
            inserted,
        )

        chosen = _pick_verified_candidate(
            db, seen_titles=seen_titles, max_age_hours=max_age_hours
        )
        if chosen is None and max_age_hours < 168:
            logger.info(
                "No unpublished verified articles in last %dh; widening lookup to 168h (7 days).",
                max_age_hours,
            )
            older_articles = collect_news(
                max_age_hours=168,
                seen_urls=seen_urls,
                seen_titles=seen_titles,
            )
            db.save_articles(older_articles)
            chosen = _pick_verified_candidate(
                db, seen_titles=seen_titles, max_age_hours=168
            )

        if chosen is None:
            raise PipelineExecutionError(
                "No verified, unpublished AI news articles available for today."
            )

        try:
            generated_post = generate_linkedin_post(chosen.article)
        except (PostGenerationError, PostValidationError) as exc:
            db.record_failed_attempt(chosen.id, f"Post generation failed: {exc}")
            raise PipelineExecutionError(f"Post generation failed: {exc}") from exc

        try:
            generated_image = generate_post_image(
                generated_post.image_prompt,
                output_dir=output_dir,
                poster_headline=generated_post.poster_headline or chosen.article.title,
                poster_subtitle=generated_post.poster_subtitle,
                brand_name=generated_post.brand_name,
                source_name=chosen.article.source,
                article_url=chosen.article.url,
                published_at=chosen.article.published_at,
                topic_tags=generated_post.hashtags,
            )
        except ImageGenerationError as exc:
            db.record_failed_attempt(
                chosen.id,
                f"Image generation failed: {exc}",
                post_text=generated_post.post_text,
                image_prompt=generated_post.image_prompt,
            )
            raise PipelineExecutionError(f"Image generation failed: {exc}") from exc

        if dry_run:
            # Verify LinkedIn token read-only in dry-run too so token expiry surfaces early.
            verify_linkedin_credentials()
            return PipelineOutcome(
                status="dry_run",
                article=chosen,
                generated_post=generated_post,
                generated_image=generated_image,
            )

        post_id = db.create_pending_post(
            chosen.id,
            generated_post.post_text,
            image_prompt=generated_post.image_prompt,
            image_path=str(generated_image.file_path),
            ignore_daily_limit=force_live,
        )
        try:
            pub_result = publish_image_post(
                generated_post.post_text,
                generated_image.file_path,
                alt_text=chosen.article.title,
            )
        except (LinkedInPublishError, OSError, ValueError) as exc:
            db.mark_post_failed(post_id, str(exc))
            raise PipelineExecutionError(f"LinkedIn publishing failed: {exc}") from exc

        db.mark_post_published(post_id, pub_result.post_urn, is_manual_test=force_live)
        logger.info("Successfully published LinkedIn post: %s", pub_result.post_urn)
        return PipelineOutcome(
            status="published",
            article=chosen,
            generated_post=generated_post,
            generated_image=generated_image,
            published_result=pub_result,
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the daily LinkedIn AI auto-posting agent."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Collect news, generate post & image, and verify LinkedIn credentials without posting.",
    )
    parser.add_argument(
        "--force-live",
        action="store_true",
        help="Publish a manual test post live even if today's automated post already ran.",
    )
    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help=f"SQLite database path (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory for generated images (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--max-age-hours",
        type=int,
        default=72,
        help="Maximum article age in hours (default: 72).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = _parse_args(argv)
    try:
        outcome = run_daily_pipeline(
            db_path=args.db_path,
            output_dir=args.output_dir,
            max_age_hours=args.max_age_hours,
            dry_run=args.dry_run,
            force_live=args.force_live,
        )
    except Exception as exc:
        logger.error("Daily pipeline failed: %s", exc)
        return 1

    if outcome.status == "skipped_already_posted":
        print("Skipped: a post was already published today.")
        return 0

    assert outcome.article is not None
    assert outcome.generated_post is not None
    assert outcome.generated_image is not None

    print(f"Status       : {outcome.status}")
    print(f"Article      : [{outcome.article.article.source}] {outcome.article.article.title}")
    print(f"Source URL   : {outcome.article.article.url}")
    print(f"Post Model   : {outcome.generated_post.model_used}")
    print(
        f"Image        : {outcome.generated_image.file_path} "
        f"({outcome.generated_image.provider}/{outcome.generated_image.model_used}, "
        f"{outcome.generated_image.size_bytes} bytes)"
    )
    if outcome.published_result is not None:
        print(f"LinkedIn Post: {outcome.published_result.post_urn}")
        print(f"LinkedIn Img : {outcome.published_result.image_urn}")
    else:
        print("\n--- Dry-Run Post Preview ---\n")
        print(outcome.generated_post.post_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
