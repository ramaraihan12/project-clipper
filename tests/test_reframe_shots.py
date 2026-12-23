"""Per-shot framing.

A clip once opened on five seconds of empty shelf: one crop position was
computed for the whole clip, the source cut to the host's wide shot, and the
crop stayed parked on the middle of the set.
These tests pin the replacement. The filtergraph test renders for real with
ffmpeg, because a graph that looks right in Python can still be rejected.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from clipper.config import Config
from clipper.reframe import ReframePlan, Shot, _merge_short, crop_graph

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                  reason="ffmpeg not installed")


def test_short_inner_shot_is_folded_into_its_neighbour() -> None:
    assert _merge_short([0.0, 4.0, 4.2, 10.0], 0.6) == [0.0, 4.0, 10.0]


def test_short_last_shot_joins_the_one_before() -> None:
    assert _merge_short([0.0, 5.0, 9.8, 10.0], 0.6) == [0.0, 5.0, 10.0]


def test_clip_without_cuts_is_one_shot() -> None:
    assert _merge_short([0.0, 10.0], 0.6) == [0.0, 10.0]


def test_label_counts_fit_shots() -> None:
    plan = ReframePlan("shots", [0.5], [Shot(0, 5, None), Shot(5, 10, 0.4)])
    assert plan.label == "shots:2/fit1"


@needs_ffmpeg
def test_shots_graph_renders_full_length_at_output_size(tmp_path: Path) -> None:
    cfg = Config(work_dir=tmp_path / "w", output_dir=tmp_path / "o",
                 state_dir=tmp_path / "s", secrets_dir=tmp_path / "x")
    plan = ReframePlan("shots", [0.3], [
        Shot(0.0, 1.5, None),   # the empty-shelf case: fit over blur
        Shot(1.5, 3.0, 0.3),    # a face: crop around it
    ])
    out = tmp_path / "out.mp4"
    graph = crop_graph(1280, 720, plan, cfg, "0:v", "vid")
    proc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=3",
         "-filter_complex", graph, "-map", "[vid]",
         "-c:v", "libx264", "-preset", "ultrafast", str(out)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration",
         "-of", "json", str(out)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    stream = info["streams"][0]
    assert (stream["width"], stream["height"]) == (cfg.width, cfg.height)
    assert abs(float(info["format"]["duration"]) - 3.0) < 0.1
