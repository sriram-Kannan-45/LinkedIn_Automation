"""Upload images and publish posts to a personal LinkedIn profile via official REST APIs."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
import requests

from linkedin_agent.image_generator import detect_image_format

logger = logging.getLogger(__name__)

LINKEDIN_API_BASE = "https://api.linkedin.com"
LINKEDIN_VERSION = "202610"
RESTLI_PROTOCOL_VERSION = "2.0.0"
DEFAULT_TIMEOUT_SECONDS = 30
MAX_COMMENTARY_CHARS = 3000
MAX_ALT_TEXT_CHARS = 300


class LinkedInPublishError(RuntimeError):
    """Raised when LinkedIn image upload or post publishing fails."""


class LinkedInAuthError(LinkedInPublishError):
    """Raised when the LinkedIn OAuth access token is missing, invalid, or expired."""


@dataclass(frozen=True)
class LinkedInCredentials:
    """Validated LinkedIn OAuth credentials."""

    access_token: str
    member_id: str

    @property
    def author_urn(self) -> str:
        return f"urn:li:person:{self.member_id}"


@dataclass(frozen=True)
class PublishedPostResult:
    """Metadata returned after successfully creating a LinkedIn image post."""

    post_urn: str
    image_urn: str
    status_code: int


def load_linkedin_credentials(
    *,
    access_token: str | None = None,
    member_id: str | None = None,
) -> LinkedInCredentials:
    """Load and validate LinkedIn OAuth token and member ID from args or .env/env."""
    load_dotenv()
    token = (
        access_token if access_token is not None else os.getenv("LINKEDIN_ACCESS_TOKEN") or ""
    ).strip()
    sub = (
        member_id if member_id is not None else os.getenv("LINKEDIN_MEMBER_ID") or ""
    ).strip()

    if not token or token == "your_linkedin_access_token_here":
        raise LinkedInAuthError(
            "LINKEDIN_ACCESS_TOKEN is missing or still set to placeholder."
        )
    if not sub or sub == "your_linkedin_member_sub_id_here":
        raise LinkedInAuthError(
            "LINKEDIN_MEMBER_ID is missing or still set to placeholder."
        )
    return LinkedInCredentials(access_token=token, member_id=sub)


def _rest_headers(access_token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {access_token}",
        "LinkedIn-Version": LINKEDIN_VERSION,
        "X-Restli-Protocol-Version": RESTLI_PROTOCOL_VERSION,
        "Content-Type": "application/json",
    }


def _raise_for_linkedin_error(resp: requests.Response, stage: str) -> None:
    if resp.status_code == 401:
        raise LinkedInAuthError(
            f"LinkedIn {stage} returned HTTP 401 Unauthorized. "
            "Your LINKEDIN_ACCESS_TOKEN may have expired (standard tokens expire after 60 days); "
            "reauthorize and update .env / GitHub Secrets."
        )
    if resp.status_code == 403:
        raise LinkedInAuthError(
            f"LinkedIn {stage} returned HTTP 403 Forbidden: {resp.text[:300]}"
        )
    raise LinkedInPublishError(
        f"LinkedIn {stage} failed with HTTP {resp.status_code}: {resp.text[:300]}"
    )


def verify_linkedin_credentials(
    credentials: LinkedInCredentials | None = None,
    *,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Read-only check against /v2/userinfo confirming token validity and member ID match."""
    creds = credentials or load_linkedin_credentials()
    http = session or requests
    try:
        resp = http.get(
            f"{LINKEDIN_API_BASE}/v2/userinfo",
            headers={"Authorization": f"Bearer {creds.access_token}"},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise LinkedInPublishError(f"LinkedIn userinfo request failed: {exc}") from exc

    if resp.status_code != 200:
        _raise_for_linkedin_error(resp, "userinfo check")

    try:
        sub = str(resp.json().get("sub", "")).strip()
    except ValueError as exc:
        raise LinkedInPublishError(f"Invalid JSON from LinkedIn userinfo: {exc}") from exc

    if not sub:
        raise LinkedInPublishError("LinkedIn userinfo response did not include 'sub'.")
    if sub != creds.member_id:
        raise LinkedInAuthError(
            "Authenticated LinkedIn 'sub' does not match configured LINKEDIN_MEMBER_ID."
        )
    return sub


def initialize_image_upload(
    credentials: LinkedInCredentials,
    *,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[str, str]:
    """Register an image upload and return (upload_url, image_urn)."""
    http = session or requests
    try:
        resp = http.post(
            f"{LINKEDIN_API_BASE}/rest/images?action=initializeUpload",
            headers=_rest_headers(credentials.access_token),
            json={"initializeUploadRequest": {"owner": credentials.author_urn}},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise LinkedInPublishError(f"LinkedIn initializeUpload failed: {exc}") from exc

    if resp.status_code != 200:
        _raise_for_linkedin_error(resp, "initializeUpload")

    try:
        value = resp.json().get("value") or {}
    except ValueError as exc:
        raise LinkedInPublishError(f"Invalid JSON from initializeUpload: {exc}") from exc

    upload_url = str(value.get("uploadUrl") or "").strip()
    image_urn = str(value.get("image") or "").strip()
    if not upload_url or not image_urn:
        raise LinkedInPublishError(
            "LinkedIn initializeUpload response missing 'uploadUrl' or 'image' URN."
        )
    return upload_url, image_urn


def upload_image_bytes(
    upload_url: str,
    image_bytes: bytes,
    mime_type: str,
    *,
    access_token: str,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> None:
    """Upload raw image bytes via PUT to LinkedIn's returned uploadUrl."""
    http = session or requests
    host = urlparse(upload_url).netloc.lower()
    headers = {"Content-Type": mime_type}
    if host.endswith("linkedin.com"):
        headers["Authorization"] = f"Bearer {access_token}"

    try:
        resp = http.put(
            upload_url,
            headers=headers,
            data=image_bytes,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise LinkedInPublishError(f"LinkedIn image binary upload failed: {exc}") from exc

    if resp.status_code not in {200, 201}:
        _raise_for_linkedin_error(resp, "image PUT upload")


def create_image_post(
    credentials: LinkedInCredentials,
    *,
    commentary: str,
    image_urn: str,
    alt_text: str = "AI and technology news visual summary",
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[str, int]:
    """Create a public LinkedIn post referencing an uploaded image URN."""
    clean_commentary = commentary.strip()
    if not clean_commentary:
        raise ValueError("LinkedIn post commentary cannot be empty.")
    if len(clean_commentary) > MAX_COMMENTARY_CHARS:
        raise ValueError(
            f"LinkedIn commentary exceeds {MAX_COMMENTARY_CHARS} characters "
            f"({len(clean_commentary)})."
        )

    clean_alt = " ".join(alt_text.split()).strip()[:MAX_ALT_TEXT_CHARS]
    payload = {
        "author": credentials.author_urn,
        "commentary": clean_commentary,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "content": {
            "media": {
                "id": image_urn,
                "altText": clean_alt or "AI news illustration",
            }
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }

    http = session or requests
    try:
        resp = http.post(
            f"{LINKEDIN_API_BASE}/rest/posts",
            headers=_rest_headers(credentials.access_token),
            json=payload,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise LinkedInPublishError(f"LinkedIn post creation request failed: {exc}") from exc

    if resp.status_code != 201:
        _raise_for_linkedin_error(resp, "create post")

    # Headers in requests are case-insensitive, while simple dicts in tests may vary.
    post_urn = ""
    for key, val in resp.headers.items():
        if key.lower() == "x-restli-id":
            post_urn = str(val).strip()
            break
    if not post_urn:
        post_urn = f"published-status-{resp.status_code}"
    return post_urn, resp.status_code


def publish_image_post(
    commentary: str,
    image_path: str | Path,
    *,
    alt_text: str = "AI and technology news visual summary",
    credentials: LinkedInCredentials | None = None,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> PublishedPostResult:
    """Validate image file, upload to LinkedIn, and publish a personal profile post."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    image_bytes = path.read_bytes()
    _, mime_type = detect_image_format(image_bytes)
    creds = credentials or load_linkedin_credentials()

    own_session = session is None
    http = session or requests.Session()
    try:
        upload_url, image_urn = initialize_image_upload(
            creds, session=http, timeout=timeout
        )
        upload_image_bytes(
            upload_url,
            image_bytes,
            mime_type,
            access_token=creds.access_token,
            session=http,
            timeout=timeout,
        )
        post_urn, status_code = create_image_post(
            creds,
            commentary=commentary,
            image_urn=image_urn,
            alt_text=alt_text,
            session=http,
            timeout=timeout,
        )
        return PublishedPostResult(
            post_urn=post_urn,
            image_urn=image_urn,
            status_code=status_code,
        )
    finally:
        if own_session:
            http.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sub_id = verify_linkedin_credentials()
    print(f"LinkedIn credentials verified (read-only /v2/userinfo OK, sub len={len(sub_id)}).")
