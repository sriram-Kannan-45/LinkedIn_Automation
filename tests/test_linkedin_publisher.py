"""Unit tests for linkedin_agent.linkedin_publisher."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests

from linkedin_agent.linkedin_publisher import (
    LINKEDIN_VERSION,
    LinkedInAuthError,
    LinkedInCredentials,
    LinkedInPublishError,
    load_linkedin_credentials,
    publish_image_post,
    verify_linkedin_credentials,
)

FAKE_JPEG = b"\xff\xd8\xff\xe0" + (b"\x11" * 2048)


class LinkedInPublisherTests(unittest.TestCase):
    def test_publish_image_post_executes_three_step_upload_and_post(self) -> None:
        creds = LinkedInCredentials(access_token="tok-123", member_id="sub-abc")
        mock_session = MagicMock(spec=requests.Session)

        init_resp = MagicMock(status_code=200)
        init_resp.json.return_value = {
            "value": {
                "uploadUrl": "https://www.linkedin.com/dms-uploads/C4E10AQ-test",
                "image": "urn:li:image:C4E10AQ123",
            }
        }
        put_resp = MagicMock(status_code=201)
        post_resp = MagicMock(status_code=201)
        post_resp.headers = {"x-restli-id": "urn:li:share:999888777"}

        mock_session.post.side_effect = [init_resp, post_resp]
        mock_session.put.return_value = put_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "poster.jpg"
            img_path.write_bytes(FAKE_JPEG)

            result = publish_image_post(
                "AI agents are transforming engineering workflows.\n\nSource: https://example.com/news",
                img_path,
                alt_text="AI workflow illustration",
                credentials=creds,
                session=mock_session,
            )

        self.assertEqual(result.post_urn, "urn:li:share:999888777")
        self.assertEqual(result.image_urn, "urn:li:image:C4E10AQ123")
        self.assertEqual(result.status_code, 201)

        # Verify step 1 headers and owner URN
        first_call = mock_session.post.call_args_list[0]
        self.assertIn("initializeUpload", first_call.args[0])
        self.assertEqual(first_call.kwargs["headers"]["LinkedIn-Version"], LINKEDIN_VERSION)
        self.assertEqual(
            first_call.kwargs["json"]["initializeUploadRequest"]["owner"],
            "urn:li:person:sub-abc",
        )

        # Verify step 2 PUT uploaded exact JPEG bytes with image/jpeg Content-Type
        put_call = mock_session.put.call_args
        self.assertEqual(put_call.kwargs["headers"]["Content-Type"], "image/jpeg")
        self.assertIn("Authorization", put_call.kwargs["headers"])
        self.assertEqual(put_call.kwargs["data"], FAKE_JPEG)

        # Verify step 3 post payload
        third_call = mock_session.post.call_args_list[1]
        self.assertTrue(third_call.args[0].endswith("/rest/posts"))
        post_body = third_call.kwargs["json"]
        self.assertEqual(post_body["author"], "urn:li:person:sub-abc")
        self.assertEqual(post_body["content"]["media"]["id"], "urn:li:image:C4E10AQ123")

    def test_upload_to_external_presigned_url_omits_linkedin_auth_header(self) -> None:
        creds = LinkedInCredentials(access_token="tok-123", member_id="sub-abc")
        mock_session = MagicMock(spec=requests.Session)

        init_resp = MagicMock(status_code=200)
        init_resp.json.return_value = {
            "value": {
                "uploadUrl": "https://dms-storage.s3.amazonaws.com/presigned?sig=abc",
                "image": "urn:li:image:C4E10AQ456",
            }
        }
        put_resp = MagicMock(status_code=200)
        post_resp = MagicMock(status_code=201, headers={"X-RestLi-Id": "urn:li:share:555"})

        mock_session.post.side_effect = [init_resp, post_resp]
        mock_session.put.return_value = put_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "poster.jpg"
            img_path.write_bytes(FAKE_JPEG)
            publish_image_post(
                "Valid commentary",
                img_path,
                credentials=creds,
                session=mock_session,
            )

        put_headers = mock_session.put.call_args.kwargs["headers"]
        self.assertNotIn("Authorization", put_headers)
        self.assertEqual(put_headers["Content-Type"], "image/jpeg")

    def test_expired_token_401_raises_linkedin_auth_error(self) -> None:
        creds = LinkedInCredentials(access_token="expired", member_id="sub-abc")
        mock_session = MagicMock(spec=requests.Session)
        mock_session.get.return_value = MagicMock(status_code=401, text="Expired token")

        with self.assertRaises(LinkedInAuthError):
            verify_linkedin_credentials(creds, session=mock_session)

    def test_verify_credentials_rejects_mismatched_member_id(self) -> None:
        creds = LinkedInCredentials(access_token="ok", member_id="expected-sub")
        mock_session = MagicMock(spec=requests.Session)
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"sub": "different-sub"}
        mock_session.get.return_value = resp

        with self.assertRaises(LinkedInAuthError):
            verify_linkedin_credentials(creds, session=mock_session)

    def test_publish_rejects_missing_file_and_api_errors(self) -> None:
        creds = LinkedInCredentials(access_token="ok", member_id="sub-abc")
        with self.assertRaises(FileNotFoundError):
            publish_image_post("Hello", "nonexistent_file.jpg", credentials=creds)

        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.return_value = MagicMock(status_code=422, text="Invalid payload")
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "poster.jpg"
            img_path.write_bytes(FAKE_JPEG)
            with self.assertRaises(LinkedInPublishError):
                publish_image_post(
                    "Hello",
                    img_path,
                    credentials=creds,
                    session=mock_session,
                )

    @patch("linkedin_agent.linkedin_publisher.load_dotenv")
    def test_missing_credentials_raise_auth_error(self, _mock_dotenv: MagicMock) -> None:
        with patch.dict(
            os.environ,
            {"LINKEDIN_ACCESS_TOKEN": "", "LINKEDIN_MEMBER_ID": ""},
            clear=False,
        ):
            with self.assertRaises(LinkedInAuthError):
                load_linkedin_credentials()


if __name__ == "__main__":
    unittest.main()
