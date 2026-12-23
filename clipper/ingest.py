"""Check the source video, probe it and extract its audio."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .config import Config


class IngestError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def probe_duration(path: Path) -> float:
    """Return media duration in seconds."""
    proc = _run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1",
        str(path),
    ])
    if proc.returncode != 0 or not proc.stdout.strip():
        raise IngestError(f"ffprobe failed for {path}: {proc.stderr.strip()[:300]}")
    return float(proc.stdout.strip())


def probe_dimensions(path: Path) -> tuple[int, int]:
    proc = _run([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        str(path),
    ])
    if proc.returncode != 0:
        raise IngestError(f"ffprobe failed for {path}: {proc.stderr.strip()[:300]}")
    stream = json.loads(proc.stdout)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def local_video(source: str) -> Path:
    """Return ``source`` as a path. Only files on this machine are accepted."""
    path = Path(source)
    if not path.is_file():
        raise IngestError(f"No such video file: {source}. Only local files are "
                          f"accepted, not links.")
    return path


def extract_audio(video: Path, cfg: Config) -> Path:
    """Extract 16 kHz mono WAV, the format Whisper wants."""
    out = cfg.work_dir / "audio.wav"
    proc = _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video),
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out),
    ])
    if proc.returncode != 0:
        raise IngestError(f"audio extraction failed: {proc.stderr.strip()[:300]}")
    return out
