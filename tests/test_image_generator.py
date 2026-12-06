"""Unit tests for linkedin_agent.image_generator."""

from __future__ import annotations

import base64
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests

from linkedin_agent.image_generator import (
    ImageGenerationError,
    detect_image_format,
    generate_post_image,
)

FAKE_JPEG = b"\xff\xd8\xff\xe0" + (b"\x11" * 2048)
FAKE_PNG = b"\x89PNG\r\n\x1a\n" + (b"\x22" * 2048)


class ImageGeneratorTests(unittest.TestCase):
    def test_detect_image_format_recognizes_jpeg_and_png_and_rejects_bad_data(self) -> None:
        self.assertEqual(detect_image_format(FAKE_JPEG), ("jpg", "image/jpeg"))
        self.assertEqual(detect_image_format(FAKE_PNG), ("png", "image/png"))

        with self.assertRaises(ImageGenerationError):
            detect_image_format(b"tiny")
        with self.assertRaises(ImageGenerationError):
            detect_image_format(b"NOT_AN_IMAGE" * 200)

    def test_generate_post_image_uses_cloudflare_json_base64_response(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        mock_resp = MagicMock(status_code=200)
        mock_resp.headers = {"Content-Type": "application/json"}
        mock_resp.json.return_value = {
            "success": True,
            "result": {"image": base64.b64encode(FAKE_JPEG).decode("ascii")},
        }
        mock_session.post.return_value = mock_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            result = generate_post_image(
                "Sleek dark-mode tech illustration of connected agentic AI systems",
                output_dir=tmpdir,
                cloudflare_account_id="acct123",
                cloudflare_api_token="tok456",
                gemini_api_key="",
                session=mock_session,
            )
            self.assertEqual(result.provider, "cloudflare")
            self.assertEqual(result.mime_type, "image/jpeg")
            self.assertEqual(result.size_bytes, len(FAKE_JPEG))
            self.assertTrue(result.file_path.exists())
            self.assertTrue(result.file_path.name.endswith(".jpg"))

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
                                    "data": base64.b64encode(FAKE_PNG).decode("ascii"),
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
                "Clean isometric vector architecture diagram of cloud AI nodes",
                output_dir=tmpdir,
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
                generate_post_image("Modern editorial AI technology graphic with neon blue accents")


if __name__ == "__main__":
    unittest.main()
