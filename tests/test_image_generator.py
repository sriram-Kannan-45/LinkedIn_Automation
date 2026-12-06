"""Unit tests for linkedin_agent.image_generator."""

from __future__ import annotations

import base64
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image, ImageStat
import requests

from linkedin_agent.image_generator import (
    POSTER_HEIGHT,
    POSTER_WIDTH,
    ImageGenerationError,
    compose_linkedin_poster,
    detect_image_format,
    generate_post_image,
)


def _make_image_bytes(fmt: str = "JPEG", color: tuple[int, int, int] = (230, 240, 250)) -> bytes:
    buf = BytesIO()
    img = Image.new("RGB", (512, 512), color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_logo_png_bytes() -> bytes:
    buf = BytesIO()
    img = Image.new("RGBA", (128, 128), color=(16, 163, 127, 255))
    img.save(buf, format="PNG")
    return buf.getvalue()


REAL_JPEG = _make_image_bytes("JPEG")
REAL_PNG = _make_image_bytes("PNG")


class ImageGeneratorTests(unittest.TestCase):
    def test_detect_image_format_recognizes_jpeg_and_png_and_rejects_bad_data(self) -> None:
        self.assertEqual(detect_image_format(REAL_JPEG), ("jpg", "image/jpeg"))
        self.assertEqual(detect_image_format(REAL_PNG), ("png", "image/png"))

        with self.assertRaises(ImageGenerationError):
            detect_image_format(b"tiny")
        with self.assertRaises(ImageGenerationError):
            detect_image_format(b"NOT_AN_IMAGE" * 200)

    def test_compose_linkedin_poster_stays_bright_and_embeds_brand_logo(self) -> None:
        dark_input = _make_image_bytes("JPEG", color=(15, 20, 28))
        mock_session = MagicMock(spec=requests.Session)
        logo_resp = MagicMock(status_code=200, content=_make_logo_png_bytes())
        mock_session.get.return_value = logo_resp

        poster_bytes = compose_linkedin_poster(
            dark_input,
            headline="OpenAI Releases Post-Quantum Cryptography Guidance",
            brand_name="OpenAI",
            source_name="OpenAI News",
            article_url="https://openai.com/index/joint-statement-recent-advances-cryptography",
            session=mock_session,
        )
        with Image.open(BytesIO(poster_bytes)) as poster:
            self.assertEqual(poster.size, (POSTER_WIDTH, POSTER_HEIGHT))
            # Poster overall background and card must remain bright/light, never dark-mode.
            mean_luminance = ImageStat.Stat(poster.convert("L")).mean[0]
            self.assertGreater(mean_luminance, 195)
        mock_session.get.assert_called()

    def test_generate_post_image_uses_cloudflare_json_base64_response(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        mock_resp = MagicMock(status_code=200)
        mock_resp.headers = {"Content-Type": "application/json"}
        mock_resp.json.return_value = {
            "success": True,
            "result": {"image": base64.b64encode(REAL_JPEG).decode("ascii")},
        }
        mock_session.post.return_value = mock_resp
        mock_session.get.return_value = MagicMock(status_code=200, content=_make_logo_png_bytes())

        with tempfile.TemporaryDirectory() as tmpdir:
            result = generate_post_image(
                "Clean bright white tech illustration of connected agentic AI systems",
                output_dir=tmpdir,
                poster_headline="Enterprise Agentic AI Update",
                brand_name="OpenAI",
                source_name="OpenAI News",
                cloudflare_account_id="acct123",
                cloudflare_api_token="tok456",
                gemini_api_key="",
                session=mock_session,
            )
            self.assertEqual(result.provider, "cloudflare")
            self.assertEqual(result.mime_type, "image/jpeg")
            self.assertTrue(result.file_path.exists())
            self.assertTrue(result.file_path.name.endswith(".jpg"))
            with Image.open(result.file_path) as img:
                self.assertEqual(img.size, (POSTER_WIDTH, POSTER_HEIGHT))

    def test_generate_post_image_falls_back_to_gemini_when_cloudflare_fails(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        cf_fail = MagicMock(status_code=429, text="Daily limit exceeded")
        gem_ok = MagicMock(status_code=200)
        gem_ok.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": base64.b64encode(REAL_PNG).decode("ascii"),
                                }
                            }
                        ]
                    }
                }
            ]
        }
        mock_session.post.side_effect = [cf_fail, gem_ok]

        with tempfile.TemporaryDirectory() as tmpdir:
            result = generate_post_image(
                "Clean bright isometric vector architecture diagram of cloud AI nodes",
                output_dir=tmpdir,
                compose_poster=False,
                cloudflare_account_id="acct123",
                cloudflare_api_token="tok456",
                gemini_api_key="gem789",
                session=mock_session,
            )
            self.assertEqual(result.provider, "gemini")
            self.assertEqual(result.mime_type, "image/png")
            self.assertTrue(result.file_path.name.endswith(".png"))

    @patch("linkedin_agent.image_generator.load_dotenv")
    def test_missing_provider_keys_raises_clear_error(self, _mock_dotenv: MagicMock) -> None:
        with patch.dict(
            os.environ,
            {
                "CLOUDFLARE_ACCOUNT_ID": "",
                "CLOUDFLARE_API_TOKEN": "",
                "GEMINI_API_KEY": "",
            },
            clear=False,
        ):
            with self.assertRaises(ImageGenerationError):
                generate_post_image("Bright editorial AI technology graphic with sky blue accents")


if __name__ == "__main__":
    unittest.main()
