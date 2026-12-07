"""Generate and compose bright, content-matched LinkedIn editorial poster images."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps, ImageStat, UnidentifiedImageError
import requests

logger = logging.getLogger(__name__)

DEFAULT_CLOUDFLARE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
DEFAULT_GEMINI_IMAGE_MODEL = "gemini-2.5-flash-image"
DEFAULT_OUTPUT_DIR = Path("output")
DEFAULT_TIMEOUT_SECONDS = 60
MIN_IMAGE_BYTES = 1024

POSTER_WIDTH = 1200
POSTER_HEIGHT = 675
DEFAULT_AUTHOR_CTA = "Follow Sriram K for more AI news"

BRAND_LOGO_SOURCES: dict[str, tuple[str, ...]] = {
    "openai": (
        "https://www.google.com/s2/favicons?domain=openai.com&sz=256",
        "https://github.com/openai.png?size=200",
    ),
    "anthropic": (
        "https://www.google.com/s2/favicons?domain=anthropic.com&sz=256",
        "https://github.com/anthropics.png?size=200",
    ),
    "nvidia": (
        "https://github.com/nvidia.png?size=200",
        "https://www.google.com/s2/favicons?domain=nvidia.com&sz=256",
    ),
    "google deepmind": (
        "https://www.google.com/s2/favicons?domain=deepmind.google&sz=256",
        "https://github.com/google-deepmind.png?size=200",
    ),
    "deepmind": (
        "https://www.google.com/s2/favicons?domain=deepmind.google&sz=256",
        "https://github.com/google-deepmind.png?size=200",
    ),
    "google": (
        "https://www.google.com/s2/favicons?domain=gemini.google.com&sz=256",
        "https://www.google.com/s2/favicons?domain=blog.google&sz=256",
    ),
    "gemini": (
        "https://www.google.com/s2/favicons?domain=gemini.google.com&sz=256",
    ),
    "hugging face": (
        "https://github.com/huggingface.png?size=200",
        "https://www.google.com/s2/favicons?domain=huggingface.co&sz=256",
    ),
    "huggingface": (
        "https://github.com/huggingface.png?size=200",
    ),
    "microsoft": (
        "https://github.com/microsoft.png?size=200",
        "https://www.google.com/s2/favicons?domain=microsoft.com&sz=256",
    ),
    "meta": (
        "https://github.com/meta-llama.png?size=200",
        "https://www.google.com/s2/favicons?domain=ai.meta.com&sz=256",
    ),
    "mistral": (
        "https://github.com/mistralai.png?size=200",
        "https://www.google.com/s2/favicons?domain=mistral.ai&sz=256",
    ),
    "perplexity": (
        "https://www.google.com/s2/favicons?domain=perplexity.ai&sz=256",
    ),
    "langchain": (
        "https://github.com/langchain-ai.png?size=200",
    ),
    "apple": (
        "https://www.google.com/s2/favicons?domain=apple.com&sz=256",
    ),
    "xai": (
        "https://www.google.com/s2/favicons?domain=x.ai&sz=256",
    ),
    "mit": (
        "https://www.google.com/s2/favicons?domain=mit.edu&sz=256",
    ),
}

BRAND_ACCENT_COLORS: dict[str, tuple[int, int, int]] = {
    "openai": (16, 163, 127),
    "anthropic": (217, 119, 87),
    "nvidia": (118, 185, 0),
    "google deepmind": (37, 99, 235),
    "deepmind": (37, 99, 235),
    "google": (37, 99, 235),
    "gemini": (37, 99, 235),
    "hugging face": (217, 119, 6),
    "huggingface": (217, 119, 6),
    "microsoft": (0, 120, 212),
    "meta": (24, 119, 242),
    "mistral": (234, 88, 12),
}
DEFAULT_ACCENT_COLOR = (37, 99, 235)


class ImageGenerationError(RuntimeError):
    """Raised when image generation fails or returns invalid image bytes."""


@dataclass(frozen=True)
class GeneratedImage:
    """Validated generated image saved on disk and ready for LinkedIn upload."""

    file_path: Path
    mime_type: str
    provider: str
    model_used: str
    size_bytes: int


def detect_image_format(data: bytes) -> tuple[str, str]:
    """Inspect magic bytes and return (extension, mime_type), or raise ImageGenerationError."""
    if len(data) < MIN_IMAGE_BYTES:
        raise ImageGenerationError(
            f"Generated image payload is too small ({len(data)} bytes)."
        )
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    raise ImageGenerationError("Unsupported or corrupted image format in API response.")


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean sans-serif TrueType font across Windows and Linux, with Pillow fallback."""
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _strip_dark_letterbox_bars(img: Image.Image) -> Image.Image:
    """Trim accidental black top/bottom bars if Flux added letterboxing."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if h < 120:
        return rgb

    top = 0
    bottom = h
    strip_step = 8
    while top + strip_step < h // 4:
        row_mean = ImageStat.Stat(rgb.crop((0, top, w, top + strip_step)).convert("L")).mean[0]
        if row_mean < 30:
            top += strip_step
        else:
            break

    while bottom - strip_step > (h * 3) // 4:
        row_mean = ImageStat.Stat(rgb.crop((0, bottom - strip_step, w, bottom)).convert("L")).mean[0]
        if row_mean < 30:
            bottom -= strip_step
        else:
            break

    if top > 0 or bottom < h:
        return rgb.crop((0, top, w, bottom))
    return rgb


def _ensure_bright_illustration(raw_bytes: bytes) -> Image.Image:
    """Decode illustration bytes, trim dark bars, and lift dark palettes into bright tones."""
    try:
        opened = Image.open(BytesIO(raw_bytes))
        img = _strip_dark_letterbox_bars(opened)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageGenerationError(f"Cannot decode generated image: {exc}") from exc

    luminance = ImageStat.Stat(img.convert("L")).mean[0]
    if luminance < 140:
        brightened = ImageEnhance.Brightness(img).enhance(1.45)
        light_canvas = Image.new("RGB", brightened.size, (248, 250, 252))
        img = Image.blend(brightened, light_canvas, alpha=0.42)
    return img


def fetch_brand_logo(
    brand_name: str,
    *,
    article_url: str = "",
    session: requests.Session | None = None,
    timeout: int = 10,
) -> Image.Image | None:
    """Fetch a crisp PNG logo for the featured brand or article domain."""
    urls_to_try: list[str] = []
    brand_key = brand_name.strip().lower()
    if brand_key in BRAND_LOGO_SOURCES:
        urls_to_try.extend(BRAND_LOGO_SOURCES[brand_key])

    if article_url:
        host = urlparse(article_url).netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        if host:
            urls_to_try.append(f"https://www.google.com/s2/favicons?domain={host}&sz=256")

    if not urls_to_try:
        return None

    http = session or requests
    for logo_url in dict.fromkeys(urls_to_try):
        try:
            resp = http.get(logo_url, timeout=timeout)
            if resp.status_code != 200 or len(resp.content) < 200:
                continue
            logo = Image.open(BytesIO(resp.content)).convert("RGBA")
            if logo.width < 32 or logo.height < 32:
                continue
            return logo
        except (requests.RequestException, UnidentifiedImageError, OSError):
            continue
    return None


def _draw_rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([(0, 0), (size[0] - 1, size[1] - 1)], radius=radius, fill=255)
    return mask


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 4,
) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join([*current, word])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
            if len(lines) == max_lines:
                break
    if current and len(lines) < max_lines:
        lines.append(" ".join(current))

    if len(lines) == max_lines and len(" ".join(lines).split()) < len(words):
        last = lines[-1].rstrip(".,;:")
        while len(last) > 8:
            bbox = draw.textbbox((0, 0), last + "...", font=font)
            if bbox[2] - bbox[0] <= max_width:
                break
            last = last.rsplit(" ", 1)[0]
        lines[-1] = last + "..."
    return lines


def compose_linkedin_poster(
    illustration_bytes: bytes,
    *,
    headline: str,
    subtitle: str = "",
    brand_name: str = "",
    source_name: str = "",
    article_url: str = "",
    published_at: datetime | None = None,
    topic_tags: tuple[str, ...] | list[str] = (),
    author_cta: str = DEFAULT_AUTHOR_CTA,
    session: requests.Session | None = None,
) -> bytes:
    """Compose a bright, executive 1200x675 LinkedIn editorial poster."""
    illustration = _ensure_bright_illustration(illustration_bytes)
    accent = BRAND_ACCENT_COLORS.get(brand_name.strip().lower(), DEFAULT_ACCENT_COLOR)
    soft_accent_bg = (
        min(255, int(accent[0] * 0.10 + 255 * 0.90)),
        min(255, int(accent[1] * 0.10 + 255 * 0.90)),
        min(255, int(accent[2] * 0.10 + 255 * 0.90)),
    )

    canvas = Image.new("RGB", (POSTER_WIDTH, POSTER_HEIGHT), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)

    card_box = (24, 24, POSTER_WIDTH - 24, POSTER_HEIGHT - 24)
    draw.rounded_rectangle(
        card_box,
        radius=24,
        fill=(255, 255, 255),
        outline=(203, 213, 225),
        width=2,
    )

    # Subtle architectural dot matrix on left editorial area for visual depth
    for gx in range(52, 660, 28):
        for gy in range(58, POSTER_HEIGHT - 44, 28):
            draw.ellipse((gx, gy, gx + 2, gy + 2), fill=(232, 238, 246))

    accent_bar_width = POSTER_WIDTH - 96
    draw.rounded_rectangle(
        (48, 24, 48 + accent_bar_width, 32),
        radius=4,
        fill=accent,
    )

    # Soft shadow + larger showcase visual panel on the right
    panel_x, panel_y, panel_w, panel_h = 682, 52, 468, 571
    draw.rounded_rectangle(
        (panel_x + 4, panel_y + 6, panel_x + panel_w + 4, panel_y + panel_h + 6),
        radius=22,
        fill=(226, 232, 240),
    )
    fitted = ImageOps.fit(illustration, (panel_w, panel_h), centering=(0.5, 0.5))
    mask = _draw_rounded_mask((panel_w, panel_h), radius=20)
    canvas.paste(fitted, (panel_x, panel_y), mask)
    draw.rounded_rectangle(
        (panel_x, panel_y, panel_x + panel_w, panel_y + panel_h),
        radius=20,
        outline=(203, 213, 225),
        width=2,
    )

    left_x = 64
    header_y = 58
    logo_box_size = 70
    draw.rounded_rectangle(
        (left_x, header_y, left_x + logo_box_size, header_y + logo_box_size),
        radius=16,
        fill=(255, 255, 255),
        outline=(226, 232, 240),
        width=2,
    )

    logo_img = fetch_brand_logo(brand_name, article_url=article_url, session=session)
    if logo_img is not None:
        inner_size = 50
        resized_logo = ImageOps.contain(logo_img, (inner_size, inner_size))
        logo_bg = Image.new("RGBA", resized_logo.size, (255, 255, 255, 255))
        logo_bg.alpha_composite(resized_logo)
        lx = left_x + (logo_box_size - resized_logo.width) // 2
        ly = header_y + (logo_box_size - resized_logo.height) // 2
        canvas.paste(logo_bg.convert("RGB"), (lx, ly))
    else:
        monogram = (brand_name[:2] if brand_name else "AI").upper()
        mono_font = _load_font(26, bold=True)
        bbox = draw.textbbox((0, 0), monogram, font=mono_font)
        mx = left_x + (logo_box_size - (bbox[2] - bbox[0])) // 2
        my = header_y + (logo_box_size - (bbox[3] - bbox[1])) // 2 - 4
        draw.text((mx, my), monogram, font=mono_font, fill=accent)

    pill_text = f"{brand_name.upper()}  •  AI BRIEFING" if brand_name else "AI & TECH BRIEFING"
    pill_font = _load_font(16, bold=True)
    pill_bbox = draw.textbbox((0, 0), pill_text, font=pill_font)
    pill_x = left_x + logo_box_size + 16
    pill_w = (pill_bbox[2] - pill_bbox[0]) + 28
    pill_h = 36
    pill_y = header_y + (logo_box_size - pill_h) // 2
    draw.rounded_rectangle(
        (pill_x, pill_y, pill_x + pill_w, pill_y + pill_h),
        radius=18,
        fill=soft_accent_bg,
        outline=accent,
        width=1,
    )
    draw.text(
        (pill_x + 14, pill_y + 8),
        pill_text,
        font=pill_font,
        fill=accent,
    )

    clean_headline = " ".join(headline.split()).strip() or "Daily AI & Emerging Tech Briefing"
    text_max_w = 580
    headline_font = _load_font(38, bold=True)
    lines = _wrap_text(draw, clean_headline, headline_font, text_max_w, max_lines=3)
    if len(lines) >= 3 and len(clean_headline) > 58:
        headline_font = _load_font(33, bold=True)
        lines = _wrap_text(draw, clean_headline, headline_font, text_max_w, max_lines=4)

    headline_start_y = 156
    line_y = headline_start_y
    line_gap = 10
    for line in lines:
        draw.text((left_x + 14, line_y), line, font=headline_font, fill=(15, 23, 42))
        bbox = draw.textbbox((0, 0), line, font=headline_font)
        line_y += (bbox[3] - bbox[1]) + line_gap

    # Crisp accent bar alongside the headline
    draw.rounded_rectangle(
        (left_x, headline_start_y + 4, left_x + 5, max(headline_start_y + 36, line_y - 4)),
        radius=3,
        fill=accent,
    )

    clean_sub = " ".join(subtitle.split()).strip()
    if clean_sub:
        sub_font = _load_font(19, bold=False)
        sub_lines = _wrap_text(draw, clean_sub, sub_font, text_max_w, max_lines=3)
        sub_y = line_y + 10
        for s_line in sub_lines:
            if sub_y > 410:
                break
            draw.text((left_x, sub_y), s_line, font=sub_font, fill=(71, 85, 105))
            s_bbox = draw.textbbox((0, 0), s_line, font=sub_font)
            sub_y += (s_bbox[3] - s_bbox[1]) + 7
        line_y = sub_y

    # Clean light #hashtag topic chips below headline/subtitle
    clean_tags = [
        tag if tag.startswith("#") else f"#{tag}"
        for raw in topic_tags
        if (tag := raw.strip())
    ][:3]
    if clean_tags:
        tag_font = _load_font(15, bold=True)
        tag_x = left_x
        tag_y = min(max(line_y + 14, 340), 438)
        for tag_label in clean_tags:
            t_bbox = draw.textbbox((0, 0), tag_label, font=tag_font)
            t_w = (t_bbox[2] - t_bbox[0]) + 22
            if tag_x + t_w > 646:
                break
            draw.rounded_rectangle(
                (tag_x, tag_y, tag_x + t_w, tag_y + 32),
                radius=16,
                fill=(248, 250, 252),
                outline=(203, 213, 225),
                width=1,
            )
            draw.text((tag_x + 11, tag_y + 6), tag_label, font=tag_font, fill=(51, 65, 85))
            tag_x += t_w + 10

    draw.line([(left_x, 496), (646, 496)], fill=(226, 232, 240), width=2)
    date_dt = published_at or datetime.now(timezone.utc)
    date_label = date_dt.strftime("%b %d, %Y")
    footer_parts = [p for p in (source_name.strip(), date_label) if p]
    footer_text = "  •  ".join(footer_parts)
    footer_font = _load_font(18, bold=False)
    draw.text((left_x, 514), footer_text, font=footer_font, fill=(100, 116, 139))

    clean_cta = " ".join(author_cta.split()).strip()
    if clean_cta:
        cta_font = _load_font(18, bold=True)
        cta_bbox = draw.textbbox((0, 0), clean_cta, font=cta_font)
        cta_y = 558
        cta_h = 48
        cta_w = min(582, (cta_bbox[2] - cta_bbox[0]) + 56)
        draw.rounded_rectangle(
            (left_x, cta_y, left_x + cta_w, cta_y + cta_h),
            radius=14,
            fill=soft_accent_bg,
            outline=accent,
            width=1,
        )
        dot_r = 5
        dot_cx = left_x + 20
        dot_cy = cta_y + cta_h // 2
        draw.ellipse(
            (dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r),
            fill=accent,
        )
        draw.text((left_x + 34, cta_y + 13), clean_cta, font=cta_font, fill=(15, 23, 42))

    out = BytesIO()
    canvas.save(out, format="JPEG", quality=95)
    return out.getvalue()


def _save_validated_image(
    raw_bytes: bytes,
    *,
    prompt: str,
    output_dir: Path,
    provider: str,
    model_used: str,
) -> GeneratedImage:
    ext, mime_type = detect_image_format(raw_bytes)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
    target_path = output_dir / f"post_{stamp}_{digest}.{ext}"
    target_path.write_bytes(raw_bytes)

    return GeneratedImage(
        file_path=target_path,
        mime_type=mime_type,
        provider=provider,
        model_used=model_used,
        size_bytes=len(raw_bytes),
    )


def generate_with_cloudflare(
    prompt: str,
    *,
    account_id: str,
    api_token: str,
    model: str = DEFAULT_CLOUDFLARE_MODEL,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> bytes:
    """Call Cloudflare Workers AI text-to-image REST API and return raw image bytes."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    http = session or requests
    try:
        resp = http.post(
            url,
            headers={"Authorization": f"Bearer {api_token}"},
            json={"prompt": prompt},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise ImageGenerationError(f"Cloudflare image request failed: {exc}") from exc

    if resp.status_code != 200:
        raise ImageGenerationError(
            f"Cloudflare Workers AI HTTP {resp.status_code}: {resp.text[:300]}"
        )

    content_type = (resp.headers.get("Content-Type") or "").lower()
    if "application/json" in content_type:
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ImageGenerationError(f"Invalid JSON from Cloudflare: {exc}") from exc
        if not payload.get("success", False):
            raise ImageGenerationError(
                f"Cloudflare reported failure: {payload.get('errors') or payload}"
            )
        b64_image = (payload.get("result") or {}).get("image")
        if not isinstance(b64_image, str) or not b64_image:
            raise ImageGenerationError("Cloudflare response missing result.image base64 data.")
        try:
            return base64.b64decode(b64_image, validate=True)
        except ValueError as exc:
            raise ImageGenerationError(f"Invalid base64 image from Cloudflare: {exc}") from exc

    return bytes(resp.content)


def generate_with_gemini(
    prompt: str,
    *,
    api_key: str,
    model: str = DEFAULT_GEMINI_IMAGE_MODEL,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> bytes:
    """Call Gemini generateContent image API and return raw image bytes."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    http = session or requests
    try:
        resp = http.post(
            url,
            headers={"x-goog-api-key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": ["IMAGE"]},
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise ImageGenerationError(f"Gemini image request failed: {exc}") from exc

    if resp.status_code != 200:
        raise ImageGenerationError(
            f"Gemini API HTTP {resp.status_code}: {resp.text[:300]}"
        )

    try:
        data = resp.json()
    except ValueError as exc:
        raise ImageGenerationError(f"Invalid JSON from Gemini: {exc}") from exc

    candidates = data.get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
    for part in parts:
        inline = part.get("inlineData") or {}
        b64_data = inline.get("data")
        if isinstance(b64_data, str) and b64_data:
            try:
                return base64.b64decode(b64_data, validate=True)
            except ValueError as exc:
                raise ImageGenerationError(f"Invalid base64 image from Gemini: {exc}") from exc

    raise ImageGenerationError("Gemini response contained no inline image data.")


def _is_configured(value: str | None, placeholder: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned or cleaned == placeholder:
        return ""
    return cleaned


def generate_post_image(
    prompt: str,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    poster_headline: str = "",
    poster_subtitle: str = "",
    brand_name: str = "",
    source_name: str = "",
    article_url: str = "",
    published_at: datetime | None = None,
    topic_tags: tuple[str, ...] | list[str] = (),
    author_cta: str = DEFAULT_AUTHOR_CTA,
    compose_poster: bool = True,
    cloudflare_account_id: str | None = None,
    cloudflare_api_token: str | None = None,
    gemini_api_key: str | None = None,
    cloudflare_model: str = DEFAULT_CLOUDFLARE_MODEL,
    gemini_model: str = DEFAULT_GEMINI_IMAGE_MODEL,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> GeneratedImage:
    """Generate a bright editorial LinkedIn poster with brand logo and content illustration."""
    clean_prompt = " ".join(prompt.split()).strip()
    if len(clean_prompt) < 15:
        raise ImageGenerationError("Image prompt is too short to generate a valid poster.")

    load_dotenv()
    cf_account = _is_configured(
        cloudflare_account_id
        if cloudflare_account_id is not None
        else os.getenv("CLOUDFLARE_ACCOUNT_ID"),
        "your_cloudflare_account_id_here",
    )
    cf_token = _is_configured(
        cloudflare_api_token
        if cloudflare_api_token is not None
        else os.getenv("CLOUDFLARE_API_TOKEN"),
        "your_cloudflare_api_token_here",
    )
    gem_key = _is_configured(
        gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY"),
        "your_gemini_api_key_here",
    )

    errors: list[str] = []
    dest_dir = Path(output_dir)
    raw_bytes: bytes | None = None
    provider = ""
    model_used = ""

    if cf_account and cf_token:
        try:
            raw_bytes = generate_with_cloudflare(
                clean_prompt,
                account_id=cf_account,
                api_token=cf_token,
                model=cloudflare_model,
                session=session,
                timeout=timeout,
            )
            detect_image_format(raw_bytes)
            provider = "cloudflare"
            model_used = cloudflare_model
        except ImageGenerationError as exc:
            logger.warning("Cloudflare image generation failed: %s", exc)
            errors.append(str(exc))
            raw_bytes = None

    if raw_bytes is None and gem_key:
        try:
            raw_bytes = generate_with_gemini(
                clean_prompt,
                api_key=gem_key,
                model=gemini_model,
                session=session,
                timeout=timeout,
            )
            detect_image_format(raw_bytes)
            provider = "gemini"
            model_used = gemini_model
        except ImageGenerationError as exc:
            logger.warning("Gemini image generation failed: %s", exc)
            errors.append(str(exc))
            raw_bytes = None

    if raw_bytes is None:
        if not errors:
            raise ImageGenerationError(
                "No image provider configured. Set CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN "
                "or a billing-enabled GEMINI_API_KEY in .env."
            )
        raise ImageGenerationError("All configured image providers failed: " + " | ".join(errors))

    final_bytes = (
        compose_linkedin_poster(
            raw_bytes,
            headline=poster_headline,
            subtitle=poster_subtitle,
            brand_name=brand_name,
            source_name=source_name,
            article_url=article_url,
            published_at=published_at,
            topic_tags=topic_tags,
            author_cta=author_cta,
            session=session,
        )
        if compose_poster
        else raw_bytes
    )

    return _save_validated_image(
        final_bytes,
        prompt=clean_prompt,
        output_dir=dest_dir,
        provider=provider,
        model_used=model_used,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sample_prompt = (
        "High-detail editorial tech photography inside a bright sunlit Silicon Valley engineering lab, "
        "sleek clear optical crystal security prism resting on brushed anodized aluminum vault hardware, "
        "soft natural daylight, crisp silver and white tones, shallow depth of field"
    )
    generated = generate_post_image(
        sample_prompt,
        poster_headline="OpenAI & Anthropic Address Cryptography Research",
        poster_subtitle="Joint security guidance addresses emerging vulnerabilities and urges faster migration to modern standards.",
        brand_name="OpenAI",
        source_name="OpenAI News",
        article_url="https://openai.com/index/joint-statement-recent-advances-cryptography",
        topic_tags=("#OpenAI", "#Cybersecurity", "#AI"),
    )
    print(
        f"Generated image: path={generated.file_path}, provider={generated.provider}, "
        f"model={generated.model_used}, mime={generated.mime_type}, bytes={generated.size_bytes}"
    )
