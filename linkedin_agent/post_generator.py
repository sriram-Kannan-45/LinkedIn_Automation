"""Generate and validate professional LinkedIn posts from verified AI news using Groq."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv
from groq import Groq, GroqError

from linkedin_agent.rss_collector import NewsArticle, normalize_url, verify_article_url

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
FALLBACK_GROQ_MODELS: tuple[str, ...] = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b")

MIN_POST_CHARS = 200
MAX_POST_CHARS = 2800
MIN_IMAGE_PROMPT_CHARS = 25
MAX_IMAGE_PROMPT_CHARS = 500
DEFAULT_TEMPERATURE = 0.4
DEFAULT_MAX_TOKENS = 2048

_URL_PATTERN = re.compile(r"https?://[^\s<>()\[\]\"']+", re.IGNORECASE)
_HASHTAG_PATTERN = re.compile(r"#[A-Za-z][A-Za-z0-9_]{1,40}")
_PLACEHOLDER_PATTERN = re.compile(
    r"\[(?:insert|your|todo|tbd|link|source)[^\]]*\]"
    r"|<\s*(?:url|link|source|insert)[^>]*>"
    r"|\b(?:TODO|TBD)\b",
    re.IGNORECASE,
)
_REFUSAL_PATTERN = re.compile(
    r"\b(?:as an ai|i cannot fulfill|i'm sorry, i cannot|cannot verify)\b",
    re.IGNORECASE,
)
_THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


class PostGenerationError(RuntimeError):
    """Raised when Groq fails to produce a usable response or API config is invalid."""


class PostValidationError(ValueError):
    """Raised when generated post text or image prompt fails safety/quality validation."""


@dataclass(frozen=True)
class GeneratedPost:
    """Validated LinkedIn post content and companion image generation prompt."""

    post_text: str
    image_prompt: str
    model_used: str
    hashtags: tuple[str, ...]


SYSTEM_PROMPT = """You are a senior AI technology editor writing for a global, US-focused LinkedIn audience of software engineers, AI builders, and technology leaders.

Return a single JSON object with exactly these keys:
- "post_text": string
- "image_prompt": string
- "hashtags": array of 3 to 5 hashtag strings (each starting with #)

Rules for "post_text":
1. Plain text ONLY. Do NOT use Markdown syntax (no **bold**, no ## headings, no backticks, no [label](url) links).
2. Write in clear, natural, authoritative American English — zero hype, zero clickbait, zero invented numbers or claims beyond the provided article facts.
3. Structure cleanly with short paragraphs or simple bullet points ("- "):
   - Opening hook (1-2 crisp sentences explaining why this matters now).
   - 2-3 concrete takeaways grounded strictly in the provided title and summary.
   - A thoughtful closing question to invite engineering/industry discussion.
   - Source line using the EXACT provided article URL: Source: <URL>
   - 3 to 5 relevant hashtags at the bottom (e.g., #AI #ArtificialIntelligence #AgenticAI #LLM).
4. Keep total length between 450 and 1,600 characters (strictly under 2,800 characters).

Rules for "image_prompt":
1. Describe a clean, modern, high-contrast editorial tech illustration or abstract 3D/isometric visual representing the article's core concept, suitable for a LinkedIn 16:9 or 1:1 graphic.
2. Specify composition, color palette, lighting, and visual metaphors.
3. Explicitly avoid readable text overlays, watermarks, screenshots, or real human faces.
4. Keep it concise (50 to 350 characters)."""


def _build_user_prompt(article: NewsArticle) -> str:
    summary = article.summary or "No summary provided; rely strictly on the headline and source."
    keywords = ", ".join(article.matched_keywords) if article.matched_keywords else "AI, Technology"
    return (
        f"Source: {article.source}\n"
        f"Published UTC: {article.published_at.isoformat()}\n"
        f"Title: {article.title}\n"
        f"Summary: {summary}\n"
        f"Matched Topics: {keywords}\n"
        f"Exact Source URL (must appear verbatim): {article.url}\n"
    )


def _strip_json_wrappers(raw_content: str) -> str:
    """Remove <think> blocks or markdown ```json fences if returned by a model."""
    cleaned = _THINK_BLOCK_PATTERN.sub("", raw_content).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _sanitize_plain_text(text: str) -> str:
    """Clean accidental markdown formatting so LinkedIn renders clean plain text."""
    # Convert [label](https://...) to "label (https://...)" or just URL if identical.
    def _replace_md_link(match: re.Match[str]) -> str:
        label, url = match.group(1).strip(), match.group(2).strip()
        return url if label == url else f"{label}: {url}"

    cleaned = _MARKDOWN_LINK_PATTERN.sub(_replace_md_link, text)
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("`", "")
    # Collapse 3+ consecutive newlines to 2 for neat LinkedIn spacing.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_generated_post(
    post_text: str,
    image_prompt: str,
    expected_url: str,
    *,
    model_used: str,
    raw_hashtags: Sequence[str] = (),
) -> GeneratedPost:
    """Validate generated post content, source URL integrity, and image prompt."""
    canonical_expected = normalize_url(expected_url)
    if canonical_expected is None:
        raise PostValidationError(f"Invalid article source URL: {expected_url!r}")

    clean_post = _sanitize_plain_text(post_text)
    if not clean_post:
        raise PostValidationError("Generated post_text is empty.")

    if _PLACEHOLDER_PATTERN.search(clean_post):
        raise PostValidationError("Generated post_text contains unfilled placeholder text.")

    if _REFUSAL_PATTERN.search(clean_post):
        raise PostValidationError("Generated post_text contains AI refusal phrasing.")

    found_urls = [url.rstrip(".,;:)") for url in _URL_PATTERN.findall(clean_post)]
    for found_url in found_urls:
        norm_found = normalize_url(found_url)
        if norm_found != canonical_expected:
            raise PostValidationError(
                f"Generated post_text contains unexpected URL: {found_url!r}"
            )

    if canonical_expected not in clean_post:
        # Handle the exact original URL if only trailing slash/utm normalization differed,
        # or append the verified canonical URL cleanly at the bottom.
        if expected_url in clean_post:
            clean_post = clean_post.replace(expected_url, canonical_expected)
        else:
            clean_post = f"{clean_post}\n\nSource: {canonical_expected}"

    extracted_tags = tuple(dict.fromkeys(_HASHTAG_PATTERN.findall(clean_post)))
    normalized_raw_tags = tuple(
        dict.fromkeys(
            tag if tag.startswith("#") else f"#{tag}"
            for raw in raw_hashtags
            if (tag := raw.strip().replace(" ", ""))
        )
    )
    if not extracted_tags and normalized_raw_tags:
        hashtag_line = " ".join(normalized_raw_tags[:5])
        if len(clean_post) + 2 + len(hashtag_line) <= MAX_POST_CHARS:
            clean_post = f"{clean_post}\n\n{hashtag_line}"
            extracted_tags = tuple(dict.fromkeys(_HASHTAG_PATTERN.findall(clean_post)))

    if len(clean_post) < MIN_POST_CHARS:
        raise PostValidationError(
            f"Generated post_text is too short ({len(clean_post)} < {MIN_POST_CHARS} chars)."
        )
    if len(clean_post) > MAX_POST_CHARS:
        raise PostValidationError(
            f"Generated post_text exceeds max length ({len(clean_post)} > {MAX_POST_CHARS} chars)."
        )

    clean_image_prompt = " ".join(image_prompt.split()).strip()
    if len(clean_image_prompt) < MIN_IMAGE_PROMPT_CHARS:
        raise PostValidationError(
            f"Generated image_prompt is too short ({len(clean_image_prompt)} chars)."
        )
    if len(clean_image_prompt) > MAX_IMAGE_PROMPT_CHARS:
        clean_image_prompt = clean_image_prompt[:MAX_IMAGE_PROMPT_CHARS].rsplit(" ", 1)[0].strip()

    if _PLACEHOLDER_PATTERN.search(clean_image_prompt):
        raise PostValidationError("Generated image_prompt contains placeholder text.")

    hashtags = extracted_tags or normalized_raw_tags

    return GeneratedPost(
        post_text=clean_post,
        image_prompt=clean_image_prompt,
        model_used=model_used,
        hashtags=hashtags,
    )


def _parse_groq_payload(raw_content: str) -> tuple[str, str, list[str]]:
    cleaned = _strip_json_wrappers(raw_content)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise PostGenerationError(f"Groq returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise PostGenerationError("Groq JSON payload must be an object.")

    post_text = payload.get("post_text")
    image_prompt = payload.get("image_prompt")
    hashtags = payload.get("hashtags", [])

    if not isinstance(post_text, str) or not isinstance(image_prompt, str):
        raise PostGenerationError(
            "Groq JSON must include string fields 'post_text' and 'image_prompt'."
        )
    if not isinstance(hashtags, list) or not all(isinstance(t, str) for t in hashtags):
        hashtags = []

    return post_text, image_prompt, hashtags


def _create_groq_client(api_key: str | None = None) -> Groq:
    load_dotenv()
    resolved_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
    if not resolved_key or resolved_key == "your_groq_api_key_here":
        raise PostGenerationError(
            "GROQ_API_KEY is missing or still set to placeholder in environment/.env."
        )
    return Groq(api_key=resolved_key)


def generate_linkedin_post(
    article: NewsArticle,
    *,
    client: Any | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_GROQ_MODEL,
    fallback_models: Sequence[str] = FALLBACK_GROQ_MODELS,
    verify_source_url: bool = False,
    temperature: float = DEFAULT_TEMPERATURE,
) -> GeneratedPost:
    """Generate and validate a LinkedIn post + image prompt for a verified article."""
    canonical_url = normalize_url(article.url)
    if not article.title.strip() or canonical_url is None:
        raise PostValidationError("Article must have a non-empty title and valid http(s) URL.")

    if verify_source_url and not verify_article_url(canonical_url):
        raise PostValidationError(f"Article URL failed live verification: {canonical_url}")

    groq_client = client or _create_groq_client(api_key)
    models_to_try = tuple(dict.fromkeys([model, *fallback_models]))
    user_prompt = _build_user_prompt(article)

    last_error: Exception | None = None
    for candidate_model in models_to_try:
        try:
            completion = groq_client.chat.completions.create(
                model=candidate_model,
                temperature=temperature,
                max_tokens=DEFAULT_MAX_TOKENS,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_content = completion.choices[0].message.content or ""
            post_text, image_prompt, hashtags = _parse_groq_payload(raw_content)
            return validate_generated_post(
                post_text,
                image_prompt,
                canonical_url,
                model_used=candidate_model,
                raw_hashtags=hashtags,
            )
        except (GroqError, PostGenerationError, PostValidationError, IndexError, AttributeError) as exc:
            logger.warning("Groq model '%s' failed: %s", candidate_model, exc)
            last_error = exc

    if isinstance(last_error, PostValidationError):
        raise last_error
    raise PostGenerationError(
        f"All Groq models failed ({', '.join(models_to_try)}): {last_error}"
    ) from last_error


if __name__ == "__main__":
    from linkedin_agent.rss_collector import collect_news

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    candidates = collect_news(limit=5)
    chosen = next((item for item in candidates if verify_article_url(item.url)), None)
    if chosen is None:
        raise SystemExit("No verified recent AI articles found to test Groq generation.")

    result = generate_linkedin_post(chosen)
    print(f"Source Article: [{chosen.source}] {chosen.title}")
    print(f"Model Used    : {result.model_used}")
    print(f"Hashtags      : {' '.join(result.hashtags)}")
    print(f"Post Length   : {len(result.post_text)} chars")
    print("\n--- Generated LinkedIn Post ---\n")
    print(result.post_text)
    print("\n--- Generated Gemini Image Prompt ---\n")
    print(result.image_prompt)
