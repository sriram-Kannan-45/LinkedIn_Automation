"""Generate and validate LinkedIn poster images via Cloudflare Workers AI (primary) or Gemini."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
import requests

logger = logging.getLogger(__name__)

DEFAULT_CLOUDFLARE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
DEFAULT_GEMINI_IMAGE_MODEL = "gemini-2.5-flash-image"
DEFAULT_OUTPUT_DIR = Path("output")
DEFAULT_TIMEOUT_SECONDS = 60
MIN_IMAGE_BYTES = 1024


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
    cloudflare_account_id: str | None = None,
    cloudflare_api_token: str | None = None,
    gemini_api_key: str | None = None,
    cloudflare_model: str = DEFAULT_CLOUDFLARE_MODEL,
    gemini_model: str = DEFAULT_GEMINI_IMAGE_MODEL,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> GeneratedImage:
    """Generate and validate a post image using configured free/paid providers."""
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
            return _save_validated_image(
                raw_bytes,
                prompt=clean_prompt,
                output_dir=dest_dir,
                provider="cloudflare",
                model_used=cloudflare_model,
            )
        except ImageGenerationError as exc:
            logger.warning("Cloudflare image generation failed: %s", exc)
            errors.append(str(exc))

    if gem_key:
        try:
            raw_bytes = generate_with_gemini(
                clean_prompt,
                api_key=gem_key,
                model=gemini_model,
                session=session,
                timeout=timeout,
            )
            return _save_validated_image(
                raw_bytes,
                prompt=clean_prompt,
                output_dir=dest_dir,
                provider="gemini",
                model_used=gemini_model,
            )
        except ImageGenerationError as exc:
            logger.warning("Gemini image generation failed: %s", exc)
            errors.append(str(exc))

    if not errors:
        raise ImageGenerationError(
            "No image provider configured. Set CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN "
            "or a billing-enabled GEMINI_API_KEY in .env."
        )

    raise ImageGenerationError("All configured image providers failed: " + " | ".join(errors))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sample_prompt = (
        "Minimalist dark mode isometric tech illustration of glowing AI neural pathways "
        "connecting modular software blocks, deep navy and cyan palette, no text or faces"
    )
    generated = generate_post_image(sample_prompt)
    print(
        f"Generated image: path={generated.file_path}, provider={generated.provider}, "
        f"model={generated.model_used}, mime={generated.mime_type}, bytes={generated.size_bytes}"
    )
