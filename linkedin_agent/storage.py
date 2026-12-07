"""SQLite persistence for collected AI news articles and LinkedIn posting history."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3

from linkedin_agent.rss_collector import NewsArticle, normalize_url

DEFAULT_DB_PATH = Path("data/agent.db")
DEFAULT_MAX_AGE_HOURS = 72
# India Standard Time (UTC+05:30) so 3:00 AM IST runs align with the Indian calendar day.
POST_TIMEZONE = timezone(timedelta(hours=5, minutes=30))


class DailyPostLimitError(RuntimeError):
    """Raised when attempting to publish more than one post on the same IST date."""


@dataclass(frozen=True)
class StoredArticle:
    """An article persisted in SQLite along with its database row ID."""

    id: int
    article: NewsArticle
    collected_at: datetime


@dataclass(frozen=True)
class PostRecord:
    """A publishing attempt or published post recorded in SQLite."""

    id: int
    article_id: int
    article_url: str
    post_text: str
    image_prompt: str | None
    image_path: str | None
    status: str
    linkedin_post_urn: str | None
    error_message: str | None
    created_at: datetime
    published_at: datetime | None
    published_date: str | None


def _to_utc_iso(dt: datetime) -> str:
    """Serialize a datetime to a canonical UTC ISO-8601 string."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _from_utc_iso(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class AgentStorage:
    """SQLite database wrapper for articles, deduplication history, and post logs."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        path_str = str(db_path)
        if path_str != ":memory:":
            path = Path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path_str = str(path)

        self.db_path = path_str
        self._conn = sqlite3.connect(path_str)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self.init_schema()

    def __enter__(self) -> AgentStorage:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def init_schema(self) -> None:
        """Create required tables and uniqueness constraints if they do not exist."""
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS articles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    matched_keywords TEXT NOT NULL,
                    relevance_score INTEGER NOT NULL,
                    collected_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    article_id INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
                    article_url TEXT NOT NULL,
                    post_text TEXT NOT NULL,
                    image_prompt TEXT,
                    image_path TEXT,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'published', 'test_published', 'failed')),
                    linkedin_post_urn TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    published_at TEXT,
                    published_date TEXT
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_posts_one_published_per_day
                ON posts(published_date)
                WHERE status = 'published';

                DROP INDEX IF EXISTS idx_posts_one_published_per_article;
                CREATE UNIQUE INDEX IF NOT EXISTS idx_posts_one_published_per_article
                ON posts(article_id)
                WHERE status IN ('published', 'test_published');
                """
            )
        self._migrate_posts_status_constraint_if_needed()

    def _migrate_posts_status_constraint_if_needed(self) -> None:
        """Upgrade legacy posts CHECK constraint to also allow 'test_published' rows."""
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'posts'"
        ).fetchone()
        if row is None or "test_published" in str(row["sql"]):
            return

        self._conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            with self._conn:
                self._conn.executescript(
                    """
                    CREATE TABLE posts_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        article_id INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
                        article_url TEXT NOT NULL,
                        post_text TEXT NOT NULL,
                        image_prompt TEXT,
                        image_path TEXT,
                        status TEXT NOT NULL CHECK (status IN ('pending', 'published', 'test_published', 'failed')),
                        linkedin_post_urn TEXT,
                        error_message TEXT,
                        created_at TEXT NOT NULL,
                        published_at TEXT,
                        published_date TEXT
                    );
                    INSERT INTO posts_new SELECT * FROM posts;
                    DROP TABLE posts;
                    ALTER TABLE posts_new RENAME TO posts;

                    CREATE UNIQUE INDEX IF NOT EXISTS idx_posts_one_published_per_day
                    ON posts(published_date)
                    WHERE status = 'published';

                    CREATE UNIQUE INDEX IF NOT EXISTS idx_posts_one_published_per_article
                    ON posts(article_id)
                    WHERE status IN ('published', 'test_published');
                    """
                )
        finally:
            self._conn.execute("PRAGMA foreign_keys = ON;")

    def save_articles(
        self,
        articles: Iterable[NewsArticle],
        *,
        collected_at: datetime | None = None,
    ) -> int:
        """Insert newly collected articles (ignoring duplicate URLs); return inserted count."""
        timestamp = _to_utc_iso(collected_at or datetime.now(timezone.utc))
        rows: list[tuple[object, ...]] = []
        for item in articles:
            canonical_url = normalize_url(item.url) or item.url.strip()
            rows.append(
                (
                    canonical_url,
                    item.title,
                    item.source,
                    _to_utc_iso(item.published_at),
                    item.summary,
                    json.dumps(list(item.matched_keywords)),
                    item.relevance_score,
                    timestamp,
                )
            )

        if not rows:
            return 0

        changes_before = self._conn.total_changes
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO articles (
                    url, title, source, published_at, summary,
                    matched_keywords, relevance_score, collected_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return self._conn.total_changes - changes_before

    def get_article_id_by_url(self, url: str) -> int | None:
        """Look up the database ID for an article by URL."""
        canonical_url = normalize_url(url) or url.strip()
        row = self._conn.execute(
            "SELECT id FROM articles WHERE url = ?",
            (canonical_url,),
        ).fetchone()
        return int(row["id"]) if row is not None else None

    def get_published_history(self, limit: int = 500) -> tuple[set[str], list[str]]:
        """Return (urls, titles) of previously published articles to avoid duplicates."""
        rows = self._conn.execute(
            """
            SELECT a.url, a.title
            FROM posts p
            JOIN articles a ON a.id = p.article_id
            WHERE p.status IN ('published', 'test_published')
            ORDER BY p.published_at DESC, p.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        urls = {str(row["url"]) for row in rows}
        titles = [str(row["title"]) for row in rows]
        return urls, titles

    def get_next_unpublished_article(
        self,
        *,
        max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
        max_failed_attempts: int = 2,
        now: datetime | None = None,
    ) -> StoredArticle | None:
        """Return the highest-scoring recent article not yet published or repeatedly failed."""
        current_time = now or datetime.now(timezone.utc)
        cutoff = current_time - timedelta(hours=max_age_hours)

        rows = self._conn.execute(
            """
            SELECT a.*
            FROM articles a
            WHERE NOT EXISTS (
                SELECT 1 FROM posts p
                WHERE p.article_id = a.id AND p.status IN ('published', 'test_published')
            )
            AND (
                SELECT COUNT(*) FROM posts p
                WHERE p.article_id = a.id AND p.status = 'failed'
            ) < ?
            ORDER BY a.relevance_score DESC, a.published_at DESC, a.id ASC
            """,
            (max_failed_attempts,),
        ).fetchall()

        for row in rows:
            published_dt = _from_utc_iso(str(row["published_at"]))
            if published_dt < cutoff:
                continue
            keywords = tuple(json.loads(str(row["matched_keywords"])))
            article = NewsArticle(
                title=str(row["title"]),
                url=str(row["url"]),
                source=str(row["source"]),
                published_at=published_dt,
                summary=str(row["summary"]),
                matched_keywords=keywords,
                relevance_score=int(row["relevance_score"]),
            )
            return StoredArticle(
                id=int(row["id"]),
                article=article,
                collected_at=_from_utc_iso(str(row["collected_at"])),
            )
        return None

    def has_posted_today(self, target_date: date | None = None) -> bool:
        """Return True if a post has already been published on target_date (default IST today)."""
        check_date = (target_date or datetime.now(POST_TIMEZONE).date()).isoformat()
        row = self._conn.execute(
            """
            SELECT 1 FROM posts
            WHERE status = 'published' AND published_date = ?
            LIMIT 1
            """,
            (check_date,),
        ).fetchone()
        return row is not None

    def _get_article_url_or_raise(self, article_id: int) -> str:
        row = self._conn.execute(
            "SELECT url FROM articles WHERE id = ?",
            (article_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Article id {article_id} does not exist.")
        return str(row["url"])

    def create_pending_post(
        self,
        article_id: int,
        post_text: str,
        *,
        image_prompt: str | None = None,
        image_path: str | None = None,
        created_at: datetime | None = None,
        ignore_daily_limit: bool = False,
    ) -> int:
        """Create a pending post record after verifying today's daily limit is unused."""
        now_dt = created_at or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        if not ignore_daily_limit and self.has_posted_today(now_dt.astimezone(POST_TIMEZONE).date()):
            raise DailyPostLimitError(
                "A post has already been published today; daily limit is 1 post per day."
            )

        article_url = self._get_article_url_or_raise(article_id)
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO posts (
                    article_id, article_url, post_text, image_prompt,
                    image_path, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    article_id,
                    article_url,
                    post_text,
                    image_prompt,
                    image_path,
                    _to_utc_iso(now_dt),
                ),
            )
        return int(cursor.lastrowid)

    def mark_post_published(
        self,
        post_id: int,
        linkedin_post_urn: str,
        *,
        published_at: datetime | None = None,
        is_manual_test: bool = False,
    ) -> None:
        """Mark a pending post as published, enforcing daily and per-article uniqueness."""
        urn = linkedin_post_urn.strip()
        if not urn:
            raise ValueError("linkedin_post_urn cannot be empty.")

        pub_dt = published_at or datetime.now(timezone.utc)
        if pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=timezone.utc)
        pub_dt_utc = pub_dt.astimezone(timezone.utc)
        pub_date = pub_dt.astimezone(POST_TIMEZONE).date().isoformat()
        target_status = "test_published" if is_manual_test else "published"
        try:
            with self._conn:
                cursor = self._conn.execute(
                    """
                    UPDATE posts
                    SET status = ?,
                        linkedin_post_urn = ?,
                        error_message = NULL,
                        published_at = ?,
                        published_date = ?
                    WHERE id = ?
                    """,
                    (target_status, urn, pub_dt_utc.isoformat(), pub_date, post_id),
                )
        except sqlite3.IntegrityError as exc:
            raise DailyPostLimitError(
                "Cannot publish: daily limit reached or article was already published."
            ) from exc

        if cursor.rowcount == 0:
            raise ValueError(f"Post id {post_id} does not exist.")

    def mark_post_failed(self, post_id: int, error_message: str) -> None:
        """Record a failure message on an existing post record."""
        clean_error = error_message.strip() or "Unknown publishing error"
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE posts
                SET status = 'failed',
                    error_message = ?
                WHERE id = ?
                """,
                (clean_error, post_id),
            )
        if cursor.rowcount == 0:
            raise ValueError(f"Post id {post_id} does not exist.")

    def record_failed_attempt(
        self,
        article_id: int,
        error_message: str,
        *,
        post_text: str = "",
        image_prompt: str | None = None,
        image_path: str | None = None,
        created_at: datetime | None = None,
    ) -> int:
        """Insert a failed attempt directly when validation or generation fails."""
        article_url = self._get_article_url_or_raise(article_id)
        now_dt = created_at or datetime.now(timezone.utc)
        clean_error = error_message.strip() or "Unknown error"
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO posts (
                    article_id, article_url, post_text, image_prompt,
                    image_path, status, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'failed', ?, ?)
                """,
                (
                    article_id,
                    article_url,
                    post_text,
                    image_prompt,
                    image_path,
                    clean_error,
                    _to_utc_iso(now_dt),
                ),
            )
        return int(cursor.lastrowid)

    def get_recent_posts(self, limit: int = 10) -> list[PostRecord]:
        """Fetch recent post records ordered from newest to oldest."""
        rows = self._conn.execute(
            "SELECT * FROM posts ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            PostRecord(
                id=int(row["id"]),
                article_id=int(row["article_id"]),
                article_url=str(row["article_url"]),
                post_text=str(row["post_text"]),
                image_prompt=row["image_prompt"],
                image_path=row["image_path"],
                status=str(row["status"]),
                linkedin_post_urn=row["linkedin_post_urn"],
                error_message=row["error_message"],
                created_at=_from_utc_iso(str(row["created_at"])),
                published_at=(
                    _from_utc_iso(str(row["published_at"]))
                    if row["published_at"] is not None
                    else None
                ),
                published_date=row["published_date"],
            )
            for row in rows
        ]

    def get_stats(self) -> dict[str, int | bool]:
        """Return summary counts for stored articles and posting attempts."""
        total_articles = int(
            self._conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        )
        published_posts = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM posts WHERE status = 'published'"
            ).fetchone()[0]
        )
        failed_attempts = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM posts WHERE status = 'failed'"
            ).fetchone()[0]
        )
        return {
            "total_articles": total_articles,
            "published_posts": published_posts,
            "failed_attempts": failed_attempts,
            "posted_today": self.has_posted_today(),
        }


if __name__ == "__main__":
    with AgentStorage() as db:
        stats = db.get_stats()
        print(f"Initialized SQLite database at {db.db_path}")
        print(f"Stats: {stats}")
