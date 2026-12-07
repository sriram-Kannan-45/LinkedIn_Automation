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
DEFAULT_MAX_TOKENS = 3072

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
_NEGATIVE_DARK_CLAUSE_PATTERN = re.compile(
    r"(?:,|\b)(?:no|without|avoid(?:ing)?)\s+(?:dark|black|night|neon|shadow[sy]?|borders?|faces?|text)[^,.]*",
    re.IGNORECASE,
)
_DARK_WORD_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdark[\s-]?mode\b", re.IGNORECASE), "bright daylight"),
    (re.compile(r"\b(?:dark|midnight|obsidian|noir)\b", re.IGNORECASE), "bright light"),
    (re.compile(r"\b(?:black|charcoal)\b", re.IGNORECASE), "crisp slate"),
    (re.compile(r"\b(?:night|moody|shadowy)\b", re.IGNORECASE), "daylight"),
    (re.compile(r"\b(?:neon|cyberpunk)\b", re.IGNORECASE), "clean pastel"),
)
KNOWN_BRANDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("OpenAI", ("openai", "chatgpt", "gpt-")),
    ("Anthropic", ("anthropic", "claude")),
    ("NVIDIA", ("nvidia", "cuda", "nim")),
    ("Google DeepMind", ("deepmind",)),
    ("Google", ("google", "gemini")),
    ("Hugging Face", ("hugging face", "huggingface")),
    ("Microsoft", ("microsoft", "azure", "copilot")),
    ("Meta", ("meta", "llama")),
    ("Mistral", ("mistral",)),
    ("Perplexity", ("perplexity",)),
    ("LangChain", ("langchain",)),
    ("Apple", ("apple", "macos")),
)
GENERIC_FILLER_HASHTAGS = frozenset(
    {
        "#business",
        "#future",
        "#innovation",
        "#inspiration",
        "#motivation",
        "#productivity",
        "#success",
        "#tech",
        "#technology",
        "#techinnovation",
        "#technews",
    }
)
KEYWORD_TO_HASHTAG: dict[str, str] = {
    "agentic ai": "#AgenticAI",
    "ai agent": "#AIAgents",
    "ai agents": "#AIAgents",
    "ai automation": "#AIAutomation",
    "retrieval-augmented": "#RAG",
    "rag": "#RAG",
    "model context protocol": "#MCP",
    "mcp": "#MCP",
    "large language model": "#LLM",
    "large language models": "#LLM",
    "llm": "#LLM",
    "llms": "#LLM",
    "foundation model": "#FoundationModels",
    "reasoning model": "#ReasoningModels",
    "open weights": "#OpenWeights",
    "fine-tuning": "#FineTuning",
    "generative ai": "#GenerativeAI",
    "multimodal": "#MultimodalAI",
    "inference": "#AIInference",
    "openai": "#OpenAI",
    "anthropic": "#Anthropic",
    "claude": "#Claude",
    "gemini": "#Gemini",
    "deepmind": "#DeepMind",
    "hugging face": "#HuggingFace",
    "nvidia": "#NVIDIA",
    "gpt": "#GPT",
    "llama": "#Llama",
    "mistral": "#Mistral",
    "machine learning": "#MachineLearning",
    "deep learning": "#DeepLearning",
    "neural network": "#NeuralNetworks",
    "artificial intelligence": "#ArtificialIntelligence",
    "automation": "#Automation",
    "robotics": "#Robotics",
    "transformer": "#Transformers",
    "gpu": "#GPU",
    "ai": "#AI",
}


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
    poster_headline: str = ""
    poster_subtitle: str = ""
    brand_name: str = ""


SYSTEM_PROMPT = """You are a senior AI technology editor writing for a global, US-focused LinkedIn audience of software engineers, AI builders, and technology leaders.

Return a single JSON object with exactly these keys:
- "post_text": string
- "poster_headline": short 5 to 10 word headline summarizing the core news for a visual poster card (plain text, no quotes or emojis)
- "poster_subtitle": crisp 10 to 18 word summary explaining the practical engineering or business takeaway (plain text, no quotes)
- "brand_name": primary AI company or organization featured in the news (e.g., "OpenAI", "Anthropic", "NVIDIA", "Google", "DeepMind", "Hugging Face", "Microsoft", "Meta"), or "" if none
- "image_prompt": string
- "hashtags": array of 3 to 5 hashtag strings (each starting with #)

Rules for "post_text":
1. Plain text ONLY. Do NOT use Markdown syntax (no **bold**, no ## headings, no backticks, no [label](url) links).
2. Write in clear, natural, authoritative American English — zero hype, zero clickbait, zero invented numbers or claims beyond the provided article facts.
3. Structure cleanly with short paragraphs or simple bullet points ("- "):
   - Opening hook (1-2 crisp sentences explaining why this matters now).
   - 2-3 concrete takeaways grounded strictly in the provided title and summary.
   - A thoughtful closing question to invite engineering/industry discussion.
   - Blank line, then source line using the EXACT provided article URL: Source: <URL>
   - Blank line at the very bottom, then 4 to 5 strictly article-related hashtags (e.g., #AI #NVIDIA #GPU #LLM or #OpenAI #AgenticAI #RAG). Never use generic filler tags like #Productivity, #Innovation, #Motivation, or #TechNews.
4. Keep total length between 450 and 1,600 characters (strictly under 2,800 characters).

Rules for "image_prompt":
1. Describe a rich, high-detail, magazine-quality editorial tech photograph or photorealistic 3D architectural studio scene in bright natural daylight (Wired, Bloomberg Businessweek, or Apple design studio aesthetic).
2. Directly visualize the concrete technology or scene from the article with authentic physical detail (for example: precision silicon die & optical interconnects in a sunlit cleanroom, modern daylight engineering glass workspace with clean analytical charts on a sleek monitor, or sculpted crystal cryptographic prism & anodized aluminum vault hardware) — never toy blocks, flat clip-art, or empty minimalist shapes.
3. Specify bright natural lighting, crisp silver/white/sky-blue daylight tones, glass and brushed metal textures, and shallow depth of field.
4. Never use dark, black, night, neon, moody, border, text, letters, or logo keywords (logos and headline text are added separately by software).
5. Keep it detailed and concise (100 to 360 characters)."""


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


def _sanitize_bright_image_prompt(prompt: str) -> str:
    """Strip dark/simple style triggers and ensure rich bright editorial photography."""
    cleaned = _NEGATIVE_DARK_CLAUSE_PATTERN.sub("", prompt)
    for pattern, replacement in _DARK_WORD_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(
        r"\b(?:minimalist|simple|flat\s+vector|cartoon|clipart|pastel)\b",
        "refined editorial",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = " ".join(cleaned.replace(" ,", ",").split()).strip(" ,.")
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if not any(word in lowered for word in ("white", "bright", "daylight", "ivory", "sunlit")):
        cleaned = f"Sunlit bright white and cool silver editorial studio scene of {cleaned}"
    if not any(word in lowered for word in ("photograph", "photorealistic", "editorial", "depth of field", "studio")):
        cleaned = (
            f"{cleaned}, high-detail editorial tech photography, brushed aluminum and optical glass "
            "textures, crisp natural daylight, shallow depth of field"
        )
    return cleaned


def detect_brand_name(
    *,
    preferred_brand: str = "",
    title: str = "",
    source: str = "",
    url: str = "",
) -> str:
    """Resolve the primary brand/organization featured in an article."""
    cleaned_preferred = " ".join(preferred_brand.split()).strip()
    if cleaned_preferred:
        return cleaned_preferred[:40]

    haystacks = (title.lower(), source.lower(), url.lower())
    for haystack in haystacks:
        for brand, aliases in KNOWN_BRANDS:
            if any(re.search(rf"(?<!\w){re.escape(alias)}", haystack) for alias in aliases):
                return brand
    return ""


def _normalize_hashtag(raw_tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", raw_tag.strip().lstrip("#"))
    return f"#{cleaned}" if cleaned else ""


def _resolve_related_hashtags(
    inline_tags: Sequence[str],
    raw_tags: Sequence[str],
    *,
    brand_name: str,
    matched_keywords: Sequence[str],
) -> tuple[str, ...]:
    """Keep article-relevant hashtags, filter generic filler, and supplement from topics."""
    ordered: list[str] = []
    seen_lower: set[str] = set()

    def _add(tag: str) -> None:
        norm = _normalize_hashtag(tag)
        if not norm or len(norm) < 3:
            return
        low = norm.lower()
        if low in GENERIC_FILLER_HASHTAGS or low in seen_lower:
            return
        seen_lower.add(low)
        ordered.append(norm)

    if brand_name:
        _add(brand_name.replace(" ", ""))
    for kw in matched_keywords:
        mapped = KEYWORD_TO_HASHTAG.get(kw.lower())
        if mapped:
            _add(mapped)
    for tag in (*inline_tags, *raw_tags):
        _add(tag)
    if not any(t.lower() in {"#ai", "#artificialintelligence"} for t in ordered):
        _add("#AI")
    return tuple(ordered[:5])


def validate_generated_post(
    post_text: str,
    image_prompt: str,
    expected_url: str,
    *,
    model_used: str,
    raw_hashtags: Sequence[str] = (),
    poster_headline: str = "",
    poster_subtitle: str = "",
    brand_name: str = "",
    article_title: str = "",
    article_source: str = "",
    article_summary: str = "",
    matched_keywords: Sequence[str] = (),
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

    # Ensure "Source:" and any trailing hashtag block start cleanly on their own paragraph.
    clean_post = re.sub(r"[ \t]*\n?[ \t]*(Source:\s*https?://)", r"\n\n\1", clean_post)
    clean_post = re.sub(
        rf"({re.escape(canonical_expected)})[ \t]*\n?[ \t]*(#[A-Za-z])",
        r"\1\n\n\2",
        clean_post,
    )

    resolved_brand = detect_brand_name(
        preferred_brand=brand_name,
        title=article_title,
        source=article_source,
        url=canonical_expected,
    )

    extracted_tags = tuple(dict.fromkeys(_HASHTAG_PATTERN.findall(clean_post)))
    hashtags = _resolve_related_hashtags(
        extracted_tags,
        raw_hashtags,
        brand_name=resolved_brand,
        matched_keywords=matched_keywords,
    )

    # Replace any trailing hashtag-only footer line with the clean verified related tags.
    lines = clean_post.splitlines()
    while lines and (
        not lines[-1].strip()
        or all(_HASHTAG_PATTERN.fullmatch(tok) for tok in lines[-1].split())
    ):
        lines.pop()
    clean_post = "\n".join(lines).strip()
    if hashtags:
        hashtag_line = " ".join(hashtags)
        if len(clean_post) + 2 + len(hashtag_line) <= MAX_POST_CHARS:
            clean_post = f"{clean_post}\n\n{hashtag_line}"
    clean_post = re.sub(r"\n{3,}", "\n\n", clean_post).strip()

    if len(clean_post) < MIN_POST_CHARS:
        raise PostValidationError(
            f"Generated post_text is too short ({len(clean_post)} < {MIN_POST_CHARS} chars)."
        )
    if len(clean_post) > MAX_POST_CHARS:
        raise PostValidationError(
            f"Generated post_text exceeds max length ({len(clean_post)} > {MAX_POST_CHARS} chars)."
        )

    raw_clean_image_prompt = " ".join(image_prompt.split()).strip()
    if len(raw_clean_image_prompt) < MIN_IMAGE_PROMPT_CHARS:
        raise PostValidationError(
            f"Generated image_prompt is too short ({len(raw_clean_image_prompt)} chars)."
        )

    clean_image_prompt = _sanitize_bright_image_prompt(raw_clean_image_prompt)
    if len(clean_image_prompt) < MIN_IMAGE_PROMPT_CHARS:
        raise PostValidationError(
            f"Generated image_prompt is too short ({len(clean_image_prompt)} chars)."
        )
    if len(clean_image_prompt) > MAX_IMAGE_PROMPT_CHARS:
        clean_image_prompt = clean_image_prompt[:MAX_IMAGE_PROMPT_CHARS].rsplit(" ", 1)[0].strip()

    if _PLACEHOLDER_PATTERN.search(clean_image_prompt):
        raise PostValidationError("Generated image_prompt contains placeholder text.")

    clean_headline = _sanitize_plain_text(poster_headline or article_title)
    clean_headline = " ".join(clean_headline.split()).strip(" \"'")
    if len(clean_headline) > 95:
        clean_headline = clean_headline[:92].rsplit(" ", 1)[0].strip() + "..."

    clean_subtitle = _sanitize_plain_text(poster_subtitle or article_summary)
    clean_subtitle = " ".join(clean_subtitle.split()).strip(" \"'")
    if len(clean_subtitle) > 135:
        clean_subtitle = clean_subtitle[:132].rsplit(" ", 1)[0].strip() + "..."

    return GeneratedPost(
        post_text=clean_post,
        image_prompt=clean_image_prompt,
        model_used=model_used,
        hashtags=hashtags,
        poster_headline=clean_headline,
        poster_subtitle=clean_subtitle,
        brand_name=resolved_brand,
    )


def _parse_groq_payload(raw_content: str) -> tuple[str, str, list[str], str, str, str]:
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
    poster_headline = payload.get("poster_headline", "")
    poster_subtitle = payload.get("poster_subtitle", "")
    brand_name = payload.get("brand_name", "")

    if not isinstance(post_text, str) or not isinstance(image_prompt, str):
        raise PostGenerationError(
            "Groq JSON must include string fields 'post_text' and 'image_prompt'."
        )
    if not isinstance(hashtags, list) or not all(isinstance(t, str) for t in hashtags):
        hashtags = []
    if not isinstance(poster_headline, str):
        poster_headline = ""
    if not isinstance(poster_subtitle, str):
        poster_subtitle = ""
    if not isinstance(brand_name, str):
        brand_name = ""

    return (
        post_text,
        image_prompt,
        hashtags,
        poster_headline,
        poster_subtitle,
        brand_name,
    )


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
            (
                post_text,
                image_prompt,
                hashtags,
                poster_headline,
                poster_subtitle,
                brand_name,
            ) = _parse_groq_payload(raw_content)
            return validate_generated_post(
                post_text,
                image_prompt,
                canonical_url,
                model_used=candidate_model,
                raw_hashtags=hashtags,
                poster_headline=poster_headline,
                poster_subtitle=poster_subtitle,
                brand_name=brand_name,
                article_title=article.title,
                article_source=article.source,
                article_summary=article.summary,
                matched_keywords=article.matched_keywords,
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
