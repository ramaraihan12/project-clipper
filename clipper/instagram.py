"""Publish a finished clip as a Reel on the owner's own Instagram account.

Instagram's content publishing API is nominally URL-based: you hand it a
``video_url`` on a public server and it fetches the file. We have no public
server and are not going to rent one, so this module uses the documented
resumable upload path instead, which accepts a local file:

    create   POST /{ig-id}/media?media_type=REELS&upload_type=resumable
                 -> {"id": container_id, "uri": rupload endpoint}
    upload   POST {uri}                        -> raw bytes
    wait     GET  /{container_id}?fields=status_code   -> until FINISHED
    publish  POST /{ig-id}/media_publish?creation_id=...

The wait is not optional and not instant. Instagram transcodes before it will
accept a publish call, and publishing a container that is still IN_PROGRESS
fails. A container that is never published expires after 24 hours.

Rate limit: the account-level cap is reported by the API itself
(``content_publishing_limit``), so ``limits()`` asks rather than assumes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from . import meta
from .config import Config
from .meta import MetaError

MAX_CAPTION = 2200

# Terminal container states, per the documented status_code values.
_READY = "FINISHED"
_FAILED = ("ERROR", "EXPIRED")


@dataclass
class PublishResult:
    media_id: str
    url: str
    container_id: str
    ig_user_id: str
    username: str


def _create_container(ig_id: str, token: str, caption: str, cfg: Config) -> tuple[str, str]:
    data = {
        "media_type": "REELS",
        "upload_type": "resumable",
        "access_token": token,
        "share_to_feed": "true" if cfg.instagram_share_to_feed else "false",
    }
    if caption:
        data["caption"] = caption[:MAX_CAPTION]

    payload = meta.graph_post(f"{ig_id}/media", cfg, data, label="create IG container")

    container_id = str(payload.get("id", ""))
    if not container_id:
        raise MetaError(f"container creation returned no id: {payload}")

    uri = str(payload.get("uri", "")) or (
        f"{meta.RUPLOAD_HOST}/ig-api-upload/{cfg.meta_api_version}/{container_id}"
    )
    return container_id, uri


def container_status(container_id: str, token: str, cfg: Config) -> dict:
    payload = meta.graph_get(container_id, cfg, {
        "access_token": token,
        "fields": "status_code,status",
    }, label="container status")
    return {
        "status_code": str(payload.get("status_code", "")),
        "status": str(payload.get("status", "")),
    }


def wait_until_ready(container_id: str, token: str, cfg: Config,
                     quiet: bool = False) -> str:
    """Poll until the container is publishable, or give up with a reason."""
    deadline = time.monotonic() + cfg.instagram_processing_timeout
    interval = cfg.instagram_poll_seconds
    last = ""

    while time.monotonic() < deadline:
        info = container_status(container_id, token, cfg)
        code = info["status_code"]

        if code != last and not quiet:
            print(f"      container {code or 'UNKNOWN'}")
            last = code

        if code == _READY:
            return code
        if code in _FAILED:
            raise MetaError(
                f"Instagram rejected the container ({code}): "
                f"{info['status'] or 'no detail given'}"
            )
        time.sleep(interval)

    raise MetaError(
        f"Container {container_id} was still not ready after "
        f"{cfg.instagram_processing_timeout}s. It stays valid for 24 hours - "
        f"finish it with: python publish.py ig-resume {container_id}"
    )


def _publish_container(ig_id: str, container_id: str, token: str,
                       cfg: Config) -> str:
    payload = meta.graph_post(f"{ig_id}/media_publish", cfg, {
        "creation_id": container_id,
        "access_token": token,
    }, label="publish IG media")

    media_id = str(payload.get("id", ""))
    if not media_id:
        raise MetaError(f"publish returned no media id: {payload}")
    return media_id


def permalink(media_id: str, token: str, cfg: Config) -> str:
    try:
        payload = meta.graph_get(media_id, cfg, {
            "access_token": token,
            "fields": "permalink",
        }, label="media permalink")
        return str(payload.get("permalink", ""))
    except MetaError:
        # The post exists either way; a missing permalink is cosmetic.
        return ""


def limits(cfg: Config, page_id: str | None = None) -> dict:
    """Ask Instagram how much of the 24-hour publishing budget is spent."""
    ig_id, token = meta.instagram_account(cfg, page_id)
    payload = meta.graph_get(f"{ig_id}/content_publishing_limit", cfg, {
        "access_token": token,
        "fields": "config,quota_usage",
    }, label="publishing limit")

    data = (payload.get("data") or [{}])[0]
    config = data.get("config") or {}
    return {
        "used": int(data.get("quota_usage", 0) or 0),
        "total": int(config.get("quota_total", 0) or 0),
        "window_hours": int(config.get("quota_duration", 0) or 0) // 3600,
    }


def publish(video_path: Path, caption: str, cfg: Config,
            page_id: str | None = None) -> PublishResult:
    """Upload, wait for transcoding, then publish one clip as a Reel."""
    if not video_path.exists():
        raise MetaError(f"No such file: {video_path}")

    ig_id, token = meta.instagram_account(cfg, page_id)
    entry = meta.page(cfg, page_id)

    container_id, uri = _create_container(ig_id, token, caption, cfg)
    print(f"      container {container_id}")

    meta.upload_file(uri, token, video_path, cfg, node_id=container_id)
    wait_until_ready(container_id, token, cfg)

    media_id = _publish_container(ig_id, container_id, token, cfg)
    url = permalink(media_id, token, cfg) or f"https://www.instagram.com/reel/{media_id}/"

    return PublishResult(
        media_id=media_id,
        url=url,
        container_id=container_id,
        ig_user_id=ig_id,
        username=entry.get("instagram_username", ""),
    )


def resume(container_id: str, cfg: Config,
           page_id: str | None = None) -> PublishResult:
    """Finish a container whose upload succeeded but whose publish did not."""
    ig_id, token = meta.instagram_account(cfg, page_id)
    entry = meta.page(cfg, page_id)

    wait_until_ready(container_id, token, cfg)
    media_id = _publish_container(ig_id, container_id, token, cfg)
    url = permalink(media_id, token, cfg) or f"https://www.instagram.com/reel/{media_id}/"

    return PublishResult(
        media_id=media_id,
        url=url,
        container_id=container_id,
        ig_user_id=ig_id,
        username=entry.get("instagram_username", ""),
    )
