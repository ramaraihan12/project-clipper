"""Speech-to-text with word-level timestamps via faster-whisper."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from . import cuda
from .config import Config


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word]


@dataclass
class Transcript:
    language: str
    duration: float
    segments: list[Segment]

    @property
    def words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]

    def words_between(self, start: float, end: float) -> list[Word]:
        return [w for w in self.words if w.start >= start and w.end <= end]

    def text_between(self, start: float, end: float) -> str:
        return " ".join(w.text.strip() for w in self.words_between(start, end)).strip()

    def to_json(self, path: Path) -> None:
        payload = {
            "language": self.language,
            "duration": self.duration,
            "segments": [asdict(s) for s in self.segments],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "Transcript":
        data = json.loads(path.read_text(encoding="utf-8"))
        segments = [
            Segment(
                start=s["start"],
                end=s["end"],
                text=s["text"],
                words=[Word(**w) for w in s["words"]],
            )
            for s in data["segments"]
        ]
        return cls(language=data["language"], duration=data["duration"], segments=segments)


def _load_model(cfg: Config):
    cuda.register()
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(
            cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
        )
    except Exception as exc:  # noqa: BLE001 - surface the GPU reason, then fall back
        if cfg.whisper_device != "cuda":
            raise
        print(f"  ! GPU unavailable ({exc}); falling back to CPU int8 (much slower)")
        return WhisperModel(cfg.whisper_model, device="cpu", compute_type="int8")


def _probe_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def _slice(audio: Path, start: float, length: float, out: Path) -> Path:
    """Cut one window out of the WAV without re-encoding."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
         "-i", str(audio), "-c", "copy", str(out)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"could not slice audio at {start:.0f}s: "
                           f"{proc.stderr.strip()[:200]}")
    return out


def _decode(model, audio: Path, cfg: Config, language: str | None,
            offset: float = 0.0) -> tuple[list[Segment], str, float]:
    """Transcribe one file, shifting every timestamp by ``offset``."""
    raw_segments, info = model.transcribe(
        str(audio),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        # Every slice starts from a blank context, so each one gets the prompt.
        initial_prompt=cfg.whisper_initial_prompt or None,
    )

    segments: list[Segment] = []
    for seg in raw_segments:
        words = [
            Word(start=w.start + offset, end=w.end + offset, text=w.word)
            for w in (seg.words or [])
            if w.start is not None and w.end is not None
        ]
        if not words:
            continue
        segments.append(Segment(
            start=seg.start + offset,
            end=seg.end + offset,
            text=seg.text.strip(),
            words=words,
        ))

    return segments, info.language, info.duration


def run(audio: Path, cfg: Config) -> Transcript:
    model = _load_model(cfg)
    total = _probe_duration(audio)

    chunk = float(max(60, cfg.transcribe_chunk_seconds))
    if total <= chunk:
        segments, language, duration = _decode(model, audio, cfg, cfg.language)
        return Transcript(language=language, duration=duration, segments=segments)

    # Long source: slice it. See the note on transcribe_chunk_seconds in
    # config.py for why the whole file cannot go in at once.
    overlap = max(0.0, float(cfg.transcribe_overlap_seconds))
    step = chunk - overlap
    count = math.ceil((total - overlap) / step)
    print(f"      {total / 60:.0f} min audio -> {count} slices of "
          f"{chunk / 60:.0f} min (overlap {overlap:.0f}s)")

    work = audio.parent / "_chunks"
    work.mkdir(parents=True, exist_ok=True)

    segments: list[Segment] = []
    language = cfg.language
    detected = language or ""

    try:
        for i in range(count):
            start = i * step
            length = min(chunk, total - start)
            if length <= 0.5:
                break

            piece = _slice(audio, start, length, work / f"chunk{i:03d}.wav")
            part, lang, _ = _decode(model, piece, cfg, language, offset=start)
            piece.unlink(missing_ok=True)

            # Lock the language in after the first slice: re-detecting per
            # slice is slower and can disagree with itself mid-podcast.
            if not language:
                language = lang
                detected = lang
            elif not detected:
                detected = lang

            # The overlap deliberately re-transcribes a few seconds, so drop
            # whatever the previous slice already covered. Trim at word level,
            # not segment level: a sentence that straddles the seam is partly
            # new, and discarding the whole segment would lose that part.
            boundary = segments[-1].end if segments else 0.0
            for seg in part:
                if seg.start >= boundary - 0.01:
                    segments.append(seg)
                    continue
                kept = [w for w in seg.words if w.start >= boundary - 0.01]
                if not kept:
                    continue
                segments.append(Segment(
                    start=kept[0].start,
                    end=seg.end,
                    text=" ".join(w.text.strip() for w in kept),
                    words=kept,
                ))

            done = min(start + length, total)
            print(f"      slice {i + 1}/{count} ({done / 60:5.1f}/{total / 60:.1f} min) "
                  f"- {len(segments)} segments so far")
    finally:
        for leftover in work.glob("chunk*.wav"):
            leftover.unlink(missing_ok=True)
        try:
            work.rmdir()
        except OSError:
            pass

    return Transcript(
        language=detected or "unknown",
        duration=total,
        segments=segments,
    )
