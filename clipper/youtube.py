"""Upload clips to the owner's own YouTube channel via the Data API.

Two methods are used and no others:

* ``videos.insert``  - upload a finished clip
* ``videos.list``    - confirm its processing and privacy status

Until the API project passes YouTube's compliance audit, every upload from it
is forced to private by YouTube regardless of what we request. ``default_privacy``
therefore starts at "private": asking for public would not make it public, it
would only make the manifest lie about what happened.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Config, write_private

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

# YouTube rejects titles over 100 characters and descriptions over 5000.
MAX_TITLE = 100
MAX_DESCRIPTION = 5000
MAX_TAGS_CHARS = 450  # the API caps the tag list, not each tag

_RETRIABLE_STATUS = (500, 502, 503, 504)


class YouTubeError(RuntimeError):
    pass


@dataclass
class UploadResult:
    video_id: str
    url: str
    privacy_status: str
    upload_status: str


def _client_secret_path(cfg: Config) -> Path:
    path = cfg.secrets_dir / "client_secret.json"
    if not path.exists():
        raise YouTubeError(
            f"Missing {path}.\n"
            "Download the OAuth client (Desktop app) from Google Cloud Console "
            "and save it there."
        )
    return path


def _token_path(cfg: Config) -> Path:
    return cfg.secrets_dir / "youtube_token.json"


def authorize(cfg: Config, force: bool = False) -> "Credentials":  # noqa: F821
    """Return usable credentials, running the consent flow when needed."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    token_file = _token_path(cfg)
    creds = None

    if token_file.exists() and not force:
        creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token and not force:
        try:
            creds.refresh(Request())
            write_private(token_file, creds.to_json())
            return creds
        except Exception as exc:  # noqa: BLE001 - fall through to a fresh consent
            print(f"  ! token refresh failed ({type(exc).__name__}: {exc}); "
                  f"re-running consent")

    flow = InstalledAppFlow.from_client_secrets_file(
        str(_client_secret_path(cfg)), SCOPES
    )
    # A local loopback server is the flow Google expects from a Desktop client.
    creds = flow.run_local_server(
        port=0,
        prompt="consent",
        authorization_prompt_message=(
            "\nOpening your browser for Google sign-in.\n"
            "If it does not open, copy this URL into it:\n\n  {url}\n"
        ),
        success_message=(
            "Authorisation complete. You can close this tab and return to the terminal."
        ),
    )

    write_private(token_file, creds.to_json())
    print(f"  token saved to {token_file}")
    return creds


def build_service(cfg: Config, creds=None):
    from googleapiclient.discovery import build

    creds = creds or authorize(cfg)
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def _trim_tags(tags: list[str]) -> list[str]:
    out: list[str] = []
    total = 0
    for tag in tags:
        tag = tag.strip()
        if not tag:
            continue
        if total + len(tag) + 1 > MAX_TAGS_CHARS:
            break
        out.append(tag)
        total += len(tag) + 1
    return out


def upload(video_path: Path, title: str, description: str, tags: list[str],
           cfg: Config, service=None, privacy: str | None = None) -> UploadResult:
    """Upload one clip with a resumable request and exponential backoff."""
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    if not video_path.exists():
        raise YouTubeError(f"No such file: {video_path}")

    service = service or build_service(cfg)
    privacy = privacy or cfg.youtube_privacy_status

    body = {
        "snippet": {
            "title": (title or video_path.stem)[:MAX_TITLE],
            "description": (description or "")[:MAX_DESCRIPTION],
            "tags": _trim_tags(tags),
            "categoryId": str(cfg.youtube_category_id),
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), chunksize=4 * 1024 * 1024, resumable=True)
    request = service.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    attempt = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                print(f"      upload {int(status.progress() * 100):3d}%")
        except HttpError as exc:
            if exc.resp.status in _RETRIABLE_STATUS and attempt < 5:
                attempt += 1
                delay = min(2 ** attempt + random.random(), 60)
                print(f"      ! HTTP {exc.resp.status}; retry {attempt}/5 in {delay:.1f}s")
                time.sleep(delay)
                continue
            raise YouTubeError(f"upload failed: {exc}") from exc
        except OSError as exc:
            if attempt < 5:
                attempt += 1
                delay = min(2 ** attempt + random.random(), 60)
                print(f"      ! network error ({exc}); retry {attempt}/5 in {delay:.1f}s")
                time.sleep(delay)
                continue
            raise YouTubeError(f"upload failed: {exc}") from exc

    video_id = response["id"]
    return UploadResult(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        privacy_status=response.get("status", {}).get("privacyStatus", privacy),
        upload_status=response.get("status", {}).get("uploadStatus", "unknown"),
    )


def status(video_id: str, cfg: Config, service=None) -> dict:
    """Read back processing and privacy status for an uploaded video."""
    service = service or build_service(cfg)
    resp = service.videos().list(part="status,processingDetails,snippet",
                                 id=video_id).execute()
    items = resp.get("items", [])
    if not items:
        raise YouTubeError(f"No video found with id '{video_id}' on this account")
    item = items[0]
    return {
        "id": video_id,
        "title": item.get("snippet", {}).get("title", ""),
        "privacy_status": item.get("status", {}).get("privacyStatus", ""),
        "upload_status": item.get("status", {}).get("uploadStatus", ""),
        "processing_status": item.get("processingDetails", {}).get("processingStatus", ""),
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }


def revoke(cfg: Config) -> bool:
    """Delete the stored token. Access is revoked at myaccount.google.com."""
    token_file = _token_path(cfg)
    if token_file.exists():
        token_file.unlink()
        return True
    return False


def token_info(cfg: Config) -> dict | None:
    """Describe the stored token without printing any secret material."""
    token_file = _token_path(cfg)
    if not token_file.exists():
        return None
    data = json.loads(token_file.read_text(encoding="utf-8"))
    return {
        "path": str(token_file),
        "scopes": data.get("scopes", []),
        "has_refresh_token": bool(data.get("refresh_token")),
        "expiry": data.get("expiry", ""),
    }
