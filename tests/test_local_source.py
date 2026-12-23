"""The source is a file on this machine. Links are refused, never fetched."""

from __future__ import annotations

import subprocess

import pytest

from clipper import ingest, pipeline
from clipper.config import Config
from clipper.errors import BriefViolation

LISTED = "https://example.com/episode-12"


@pytest.fixture()
def cfg(tmp_path):
    return Config(work_dir=tmp_path / "work", output_dir=tmp_path / "output",
                  campaign={"allowed_sources": [LISTED]})


@pytest.mark.parametrize("source", [
    "https://www.youtube.com/watch?v=aaaaaaaaaaa",
    "http://example.com/video.mp4",
    "no-such-file.mp4",
])
def test_links_and_missing_files_stop_before_any_command_runs(source, cfg, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(f"started a process: {args}")

    monkeypatch.setattr(subprocess, "run", forbidden)

    with pytest.raises(ingest.IngestError, match="Only local files"):
        pipeline.run(source, cfg, "job", source_url=LISTED)
    assert not (cfg.output_dir / "job").exists()


def test_a_folder_is_not_a_video(tmp_path):
    with pytest.raises(ingest.IngestError):
        ingest.local_video(str(tmp_path))


def test_an_existing_file_is_used_where_it_is(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"x")
    assert ingest.local_video(str(video)) == video


@pytest.mark.parametrize("declared", [None, "https://example.com/another"])
def test_allowlist_refuses_an_undeclared_or_unlisted_file(declared, cfg):
    with pytest.raises(BriefViolation, match="--source-url"):
        pipeline._check_source_allowed("video.mp4", declared, cfg)


def test_allowlist_accepts_a_declared_file(cfg):
    pipeline._check_source_allowed("video.mp4", LISTED + "?share=copy", cfg)
