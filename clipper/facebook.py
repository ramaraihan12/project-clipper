"""Publish a finished clip as a Reel on the owner's own Facebook Page.

Three documented phases, in order:

    start   POST /{page-id}/video_reels?upload_phase=start   -> video_id, upload_url
    upload  POST {upload_url}                                -> raw bytes
    finish  POST /{page-id}/video_reels?upload_phase=finish  -> publishes it

No App Review is needed for this: a Development Mode app has full access to
Pages its own admin controls. That is why Facebook is the first Meta surface
wired up - it is the one with nothing standing between the code and a live post.

The one hard limit worth checking before we spend an upload on it: Facebook
Reels must be 3-90 seconds. A 4-minute clip fails only after the whole file has
gone over the wire, so the duration is checked locally first.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import meta
from .config import Config
from .meta import MetaError

# Documented Reels specs. Duration is the one we can cheaply enforce locally.
MIN_DURATION = 3.0
MAX_DURATION = 90.0
MAX_DESCRIPTION = 2200


@dataclass
class PublishResult:
    video_id: str
    url: str
    state: str
    page_id: str
    page_name: str


def probe_duration(video_path: Path) -> float | None:
    """Clip length in seconds, or None if ffprobe cannot say."""
    import subprocess

    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return float(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def check_clip(video_path: Path) -> None:
    """Fail before uploading on anything Facebook would reject afterwards."""
    if not video_path.exists():
        raise MetaError(f"No such file: {video_path}")

    duration = probe_duration(video_path)
    if duration is None:
        return  # ffprobe unavailable; let Facebook be the judge
    if duration < MIN_DURATION:
        raise MetaError(
            f"{video_path.name} is {duration:.1f}s; Facebook Reels must be at "
            f"least {MIN_DURATION:.0f}s"
        )
    if duration > MAX_DURATION:
        raise MetaError(
            f"{video_path.name} is {duration:.1f}s; Facebook Reels must be at "
            f"most {MAX_DURATION:.0f}s. Lower max_clip_seconds in config.toml "
            "or drop facebook from this job's platforms."
        )


def _start(page_id: str, token: str, cfg: Config) -> tuple[str, str]:
    payload = meta.graph_post(f"{page_id}/video_reels", cfg, {
        "upload_phase": "start",
        "access_token": token,
    }, label="reel upload start")

    video_id = str(payload.get("video_id", ""))
    upload_url = str(payload.get("upload_url", ""))
    if not video_id:
        raise MetaError(f"start phase returned no video_id: {payload}")
    if not upload_url:
        # Documented to come back from the start phase, but the endpoint is
        # deterministic, so reconstruct rather than fail.
        upload_url = f"{meta.RUPLOAD_HOST}/video-upload/{cfg.meta_api_version}/{video_id}"
    return video_id, upload_url


def _finish(page_id: str, video_id: str, token: str, description: str,
            cfg: Config, video_state: str | None = None) -> str:
    state = (video_state or cfg.facebook_video_state).upper()
    data = {
        "upload_phase": "finish",
        "video_id": video_id,
        "video_state": state,
        "access_token": token,
    }
    if description:
        data["description"] = description[:MAX_DESCRIPTION]

    meta.graph_post(f"{page_id}/video_reels", cfg, data, label="reel publish")
    return state


def status(video_id: str, cfg: Config, page_id: str | None = None) -> dict:
    """Read the upload/processing/publishing phases back from Facebook."""
    entry = meta.page(cfg, page_id)
    payload = meta.graph_get(video_id, cfg, {
        "access_token": entry["access_token"],
        "fields": "status,permalink_url,description",
    }, label="reel status")

    st = payload.get("status") or {}
    publishing = st.get("publishing_phase") or {}
    return {
        "id": video_id,
        "uploading": (st.get("uploading_phase") or {}).get("status", ""),
        "processing": (st.get("processing_phase") or {}).get("status", ""),
        "publishing": publishing.get("status", ""),
        "publish_status": publishing.get("publish_status", ""),
        "error": (st.get("processing_phase") or {}).get("error", "")
                 or publishing.get("error", ""),
        "url": _permalink(payload, video_id),
        "description": payload.get("description", ""),
    }


def _permalink(payload: dict, video_id: str) -> str:
    url = str(payload.get("permalink_url", ""))
    if url.startswith("/"):
        return f"https://www.facebook.com{url}"
    return url or f"https://www.facebook.com/reel/{video_id}"


def publish(video_path: Path, description: str, cfg: Config,
            page_id: str | None = None,
            video_state: str | None = None) -> PublishResult:
    """Upload and publish one clip as a Page Reel."""
    check_clip(video_path)
    entry = meta.page(cfg, page_id)
    token = entry["access_token"]

    video_id, upload_url = _start(entry["id"], token, cfg)
    print(f"      video_id {video_id}")

    meta.upload_file(upload_url, token, video_path, cfg, node_id=video_id)

    state = _finish(entry["id"], video_id, token, description, cfg, video_state)

    return PublishResult(
        video_id=video_id,
        url=f"https://www.facebook.com/reel/{video_id}",
        state=state,
        page_id=entry["id"],
        page_name=entry["name"],
    )
