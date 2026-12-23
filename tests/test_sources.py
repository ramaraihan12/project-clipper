"""Tests for the campaign source allowlist."""

from __future__ import annotations

from pathlib import Path

import pytest

from clipper import sources
from clipper.config import Config

FILE = """\
# sources the brief accepts
https://www.youtube.com/watch?v=aaaaaaaaaaa
https://www.youtube.com/watch?v=-bbbbbbbbbb&t=103s   # leading dash

https://vimeo.com/123456789/abcdef0123?share=copy
https://drive.google.com/file/d/example-file-id/view
"""


@pytest.fixture()
def allowlist(tmp_path: Path) -> Path:
    path = tmp_path / "sources.txt"
    path.write_text(FILE, encoding="utf-8")
    return path


@pytest.fixture()
def entries(allowlist: Path) -> list[str]:
    return sources.load_allowlist(None, allowlist, allowlist.parent)


# --- youtube_id ------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=aaaaaaaaaaa",
    "https://www.youtube.com/watch?v=aaaaaaaaaaa&t=103s&pp=tracking",
    "https://youtu.be/aaaaaaaaaaa?si=abc",
    "https://www.youtube.com/shorts/aaaaaaaaaaa",
    "https://www.youtube.com/embed/aaaaaaaaaaa",
])
def test_every_url_shape_gives_the_same_id(url):
    assert sources.youtube_id(url) == "aaaaaaaaaaa"


def test_youtube_id_rejects_other_hosts():
    assert sources.youtube_id("https://vimeo.com/123456789") is None
    assert sources.youtube_id("not a url at all") is None


def test_youtube_id_leading_dash_survives():
    # An id that looks like a CLI flag has broken naive parsers before.
    assert sources.youtube_id("https://www.youtube.com/watch?v=-bbbbbbbbbb") == "-bbbbbbbbbb"


# --- canonical -------------------------------------------------------------

def test_canonical_local_path_is_none():
    assert sources.canonical(r"D:\videos\podcast.mp4") is None
    assert sources.canonical("") is None


def test_canonical_drops_query_but_keeps_path():
    # A Vimeo unlisted hash lives in the path, so the path must survive.
    a = sources.canonical("https://vimeo.com/123456789/abcdef0123?share=copy&fl=sv")
    b = sources.canonical("https://vimeo.com/123456789/abcdef0123")
    assert a == b == "vimeo.com/123456789/abcdef0123"


def test_canonical_different_vimeo_videos_differ():
    assert (sources.canonical("https://vimeo.com/123456789/abcdef0123")
            != sources.canonical("https://vimeo.com/9999999/deadbeef"))


def test_canonical_normalises_www_and_trailing_slash():
    a = sources.canonical("https://www.example.com/on-demand/session-1/")
    b = sources.canonical("https://example.com/on-demand/session-1")
    assert a == b


# --- matching against an allowlist file -------------------------------------

def test_comments_and_blank_lines_are_stripped(entries):
    assert len(entries) == 4
    assert all(e.startswith("http") and "#" not in e for e in entries)


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=aaaaaaaaaaa",
    "https://www.youtube.com/watch?v=aaaaaaaaaaa&pp=tracking",
    "https://youtu.be/-bbbbbbbbbb",
    "https://vimeo.com/123456789/abcdef0123",
    "https://drive.google.com/file/d/example-file-id/view?usp=sharing",
])
def test_listed_source_matches(url, entries):
    assert sources.matches(url, entries)


@pytest.mark.parametrize("source", [
    "https://www.youtube.com/watch?v=ccccccccccc",
    r"D:\videos\source.mp4",
])
def test_unlisted_source_is_rejected(source, entries):
    assert not sources.matches(source, entries)


# --- load_allowlist --------------------------------------------------------

def test_load_allowlist_merges_inline_and_file(allowlist):
    merged = sources.load_allowlist(["https://example.com/x"], allowlist, allowlist.parent)
    assert len(merged) == 5
    assert "https://example.com/x" in merged


def test_load_allowlist_empty_when_nothing_configured(tmp_path):
    assert sources.load_allowlist(None, None, tmp_path) == []


def test_missing_file_raises_rather_than_silently_allowing_everything(tmp_path):
    # A typo in the path must not turn the guard off.
    with pytest.raises(FileNotFoundError):
        sources.load_allowlist(None, "does-not-exist.txt", tmp_path)


# --- config wiring ---------------------------------------------------------

def test_config_reads_the_file_and_the_inline_list(allowlist):
    cfg = Config(campaign={"allowed_sources": ["https://example.com/x"],
                           "allowed_sources_file": str(allowlist)})
    assert len(cfg.campaign_allowed_sources) == 5


def test_no_campaign_means_no_restriction():
    assert Config().campaign_allowed_sources == []
