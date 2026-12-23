"""rerender.py works from the manifest and the file the job was made from."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

import rerender
from clipper import edit, ingest
from clipper.transcribe import Segment, Transcript, Word


@pytest.fixture()
def job(tmp_path, monkeypatch):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"x")
    work, out = tmp_path / "work", tmp_path / "output"
    folder = out / "job"
    work.mkdir()
    folder.mkdir(parents=True)

    words = [Word(start=1.0, end=1.5, text="Hello"), Word(start=1.5, end=2.0, text="there.")]
    segment = Segment(start=1.0, end=2.0, text="Hello there.", words=words)
    Transcript(language="en", duration=3.0, segments=[segment]).to_json(work / "transcript.json")
    clip = folder / "01-hello.mp4"
    clip.write_bytes(b"old")
    (folder / "manifest.json").write_text(json.dumps({
        "job": "job", "source": str(video),
        "clips": [{"index": 1, "path": str(clip), "start": 1.0, "end": 2.0,
                   "word_count": 2, "framing": "center", "hook": "HELLO"}],
    }), encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text(f"work_dir = '{work.as_posix()}'\noutput_dir = '{out.as_posix()}'\n",
                      encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["rerender.py", str(folder), "--config", str(config)])
    monkeypatch.setattr(ingest, "probe_dimensions", lambda path: (1280, 720))
    return SimpleNamespace(folder=folder, clip=clip, video=video)


def test_renders_again_from_the_original_file(job, monkeypatch):
    used = []

    def fake_render(video, w, h, transcript, start, end, out_path, cfg, **kwargs):
        used.append((video, kwargs["hook"]))
        out_path.write_bytes(b"new")
        return SimpleNamespace(label="face", shots=[]), edit.Cut(body=[edit.Piece(start, end)])

    monkeypatch.setattr(rerender, "render_clip", fake_render)

    assert rerender.main() == 0
    assert used == [(job.video, "HELLO")]
    assert job.clip.read_bytes() == b"new"
    assert (job.folder / "_prev" / job.clip.name).read_bytes() == b"old"
    manifest = json.loads((job.folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["clips"][0]["framing"] == "face"


def test_a_missing_source_stops_before_anything_is_moved(job):
    job.video.unlink()
    with pytest.raises(ingest.IngestError):
        rerender.main()
    assert job.clip.read_bytes() == b"old"
