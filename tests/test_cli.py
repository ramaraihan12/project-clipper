"""Every command must start on a machine with no keys and no config.toml."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("script", [
    "run.py", "rerender.py", "schedule.py", "publish.py", "frame_check.py"])
def test_help(script):
    proc = _run(script, "--help")
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout


@pytest.mark.parametrize("job", ["../elsewhere", "a/b", ".."])
def test_job_name_cannot_leave_the_output_folder(job):
    proc = _run("run.py", "video.mp4", "--job", job)
    assert proc.returncode == 2
    assert "folder name" in proc.stderr
