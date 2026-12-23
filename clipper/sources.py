"""Decide whether a source is one the campaign brief actually allows.

Some briefs name the only sources they accept, as a list of links. This module
turns that list into a comparison the run can make before the GPU is touched,
instead of a violation somebody finds by reading the transcript afterwards.

Matching is deliberately loose about the parts of a URL that carry no meaning
and strict about the part that does:

* YouTube links compare by video id, so the brief's ``?pp=...`` tracking blobs,
  ``&t=103s`` timestamps, ``youtu.be`` short forms and ``/shorts/`` variants all
  resolve to the same entry.
* Everything else compares by host plus path, lowercased, with the query string
  and any trailing slash dropped - a Vimeo unlisted hash lives in the path, so
  the path cannot be discarded too.

A source that cannot be identified at all (a local file) does not quietly pass.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlparse

_YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com",
    "music.youtube.com", "youtu.be", "www.youtu.be",
}


def youtube_id(url: str) -> str | None:
    """Return the video id of a YouTube URL, or None if it is not one."""
    try:
        parts = urlparse(url.strip())
    except ValueError:
        return None
    host = (parts.netloc or "").lower()
    if host not in _YOUTUBE_HOSTS:
        return None

    if host.endswith("youtu.be"):
        vid = parts.path.lstrip("/").split("/")[0]
        return vid or None

    if parts.path == "/watch":
        vid = parse_qs(parts.query).get("v", [None])[0]
        return vid or None

    # /shorts/<id>, /embed/<id>, /live/<id>, /v/<id>
    segments = [s for s in parts.path.split("/") if s]
    if len(segments) >= 2 and segments[0] in ("shorts", "embed", "live", "v"):
        return segments[1] or None
    return None


def canonical(url: str) -> str | None:
    """A comparable key for a source URL, or None when it is not a URL.

    Not a canonical URL in the SEO sense - just a string that is equal for two
    references to the same video and different otherwise.
    """
    text = (url or "").strip()
    if not text.lower().startswith(("http://", "https://")):
        return None

    vid = youtube_id(text)
    if vid:
        return f"youtube:{vid}"

    parts = urlparse(text)
    host = (parts.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = (parts.path or "").rstrip("/")
    return f"{host}{path}".lower()


def load_allowlist(entries: list[str] | None, file_path: Path | str | None,
                   root: Path) -> list[str]:
    """Merge an inline list and a file of URLs into one list of raw entries.

    ``file_path`` is resolved against ``root`` when relative, so the setting in
    config.toml stays readable regardless of where the run is launched from.
    """
    out: list[str] = [str(e).strip() for e in (entries or []) if str(e).strip()]

    if file_path:
        path = Path(file_path)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            raise FileNotFoundError(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            # Strip trailing comments; a URL never contains an unescaped '#'
            # once the fragment is gone, and we do not compare fragments.
            line = line.split("#", 1)[0].strip()
            if line:
                out.append(line)
    return out


def matches(source: str, allowlist: list[str]) -> bool:
    """True when ``source`` refers to one of the allowed entries."""
    key = canonical(source)
    if key is None:
        return False
    return key in {k for k in (canonical(e) for e in allowlist) if k}
