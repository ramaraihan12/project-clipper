"""Turn one selected span into the cut that is actually shown.

Two edits:

* **cold open** - the clip's sharpest line plays first, under the hook text,
  then a white flash and the clip from its beginning. The teaser is cut from
  the clip itself, never from other footage, which keeps the hook honest by
  construction: it is something the clip goes on to say.
* **jump cuts** - pauses are removed. Found in the *audio*, not in Whisper's
  word gaps: in one job Whisper left a 5.3 s hole where the audio was never
  silent (untranscribed speech), and stretched other words over real pauses.
  Cutting on word gaps would have cut someone mid-sentence.

The source is never edited in place. The kept pieces are cut into one
intermediate file and everything downstream - reframe, subtitles, render - runs
on that file as if it were a short source, so none of it needed to learn about
edit lists.
"""

from __future__ import annotations

import difflib
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .transcribe import Word

# Each side of a removed pause keeps this much of it, so the cut lands in
# silence instead of on a consonant.
_PAD = 0.12
# Removing less than this is a stutter in the picture for no gain in pace.
_MIN_REMOVED = 0.15
# A piece shorter than this between two cuts is one syllable ("ya") flashing
# past; it is merged back into the piece before it.
_MIN_PIECE = 0.35

# Cold open length. Under 2 s the hook text on top of it cannot be read; over
# 6 s it stops being a teaser and becomes a second clip.
COLD_OPEN_MIN = 2.0
COLD_OPEN_MAX = 6.0
# A cold open taken from the clip's own first seconds plays the same line twice
# in a row. 3 s was not enough: a pick sitting at 6.2 s would be heard again
# right after the flash.
_COLD_OPEN_NOT_BEFORE = 8.0

# Short fades at every audio join so a cut never clicks.
_AUDIO_FADE = 0.008


@dataclass
class Piece:
    """A span of the source, in source seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Cut:
    """The pieces shown, in order: the cold open (if any), then the body."""

    teaser: list[Piece] = field(default_factory=list)
    body: list[Piece] = field(default_factory=list)

    @property
    def pieces(self) -> list[Piece]:
        return self.teaser + self.body

    @property
    def duration(self) -> float:
        return sum(p.duration for p in self.pieces)

    @property
    def flash_at(self) -> float | None:
        """Output second where the teaser ends and the clip starts."""
        if not self.teaser:
            return None
        return sum(p.duration for p in self.teaser)

    @property
    def is_plain(self) -> bool:
        """One untouched span: render straight from the source as before."""
        return not self.teaser and len(self.body) <= 1


# --------------------------------------------------------------------------
# jump cuts
# --------------------------------------------------------------------------

_SIL_START = re.compile(r"silence_start: (-?[\d.]+)")
_SIL_END = re.compile(r"silence_end: (-?[\d.]+)")


def parse_silences(stderr: str, offset: float, length: float) -> list[tuple[float, float]]:
    """Read ffmpeg silencedetect output into absolute (start, end) pairs."""
    starts = [float(x) for x in _SIL_START.findall(stderr)]
    ends = [float(x) for x in _SIL_END.findall(stderr)]
    # A silence still running when the input ends has no silence_end line.
    ends += [length] * (len(starts) - len(ends))
    return [(offset + max(0.0, a), offset + min(length, b))
            for a, b in zip(starts, ends) if b > a]


def detect_silences(video: Path, start: float, end: float,
                    cfg: Config) -> list[tuple[float, float]]:
    """Silences inside [start, end] of the source, as absolute seconds."""
    length = end - start
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats",
         "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(video),
         "-vn", "-af",
         f"silencedetect=noise={cfg.jump_cut_noise_db:g}dB:d={cfg.jump_cut_seconds:g}",
         "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"silencedetect failed: {proc.stderr.strip()[:300]}")
    return parse_silences(proc.stderr, start, length)


def tighten(span: Piece, silences: list[tuple[float, float]]) -> list[Piece]:
    """Split ``span`` around the silences that are worth removing."""
    pieces: list[Piece] = []
    cur = span.start
    for a, b in sorted(silences):
        # No speech before the span's start or after its end, so a silence
        # touching either edge is trimmed whole instead of padded.
        cut_a = span.start if a <= span.start else a + _PAD
        cut_b = span.end if b >= span.end else b - _PAD
        if cut_b - cut_a < _MIN_REMOVED or cut_b <= cur:
            continue
        if cut_a <= cur:
            # Silence at the very start of the span: just start later.
            cur = cut_b
            continue
        pieces.append(Piece(cur, cut_a))
        cur = cut_b
    if span.end > cur:
        pieces.append(Piece(cur, span.end))

    merged: list[Piece] = []
    for p in pieces:
        if merged and p.duration < _MIN_PIECE:
            # Put the pause back rather than flash a syllable on screen.
            merged[-1] = Piece(merged[-1].start, p.end)
        else:
            merged.append(p)
    if len(merged) > 1 and merged[0].duration < _MIN_PIECE:
        merged[1] = Piece(merged[0].start, merged[1].end)
        merged.pop(0)
    return merged


# --------------------------------------------------------------------------
# cold open
# --------------------------------------------------------------------------

def _norm(token: str) -> str:
    return re.sub(r"[^\w]", "", token.lower())


def find_quote(words: list[Word], quote: str) -> tuple[int, int] | None:
    """Indices (first, last) of ``quote`` inside ``words``.

    The model is asked to copy the line word for word, but a copied line still
    comes back with different punctuation, casing, or a word it "fixed". Exact
    match first, then the longest run of matching words if it covers most of
    the quote.
    """
    q = [t for t in (_norm(x) for x in quote.split()) if t]
    w = [_norm(x.text) for x in words]
    if not q or not w:
        return None

    n = len(q)
    for i in range(len(w) - n + 1):
        if w[i:i + n] == q:
            return i, i + n - 1

    match = difflib.SequenceMatcher(None, w, q, autojunk=False).find_longest_match(
        0, len(w), 0, n)
    if match.size < 3 or match.size < 0.7 * n:
        return None
    # The unmatched ends of the quote are usually a reworded word or two
    # ("nggak" for "gak"); stretch the span over them one for one, or the
    # teaser starts mid-sentence.
    first = max(0, match.a - match.b)
    last = min(len(w) - 1, match.a + match.size - 1 + (n - match.b - match.size))
    return first, last


def cold_open_piece(words: list[Word], quote: str, clip_start: float) -> Piece | None:
    """The source span of ``quote`` inside the clip, or None if unusable."""
    found = find_quote(words, quote)
    if found is None:
        return None
    i, j = found
    # Whisper's word starts are reliable; its ends often run into the pause
    # after them. Lead in a little, never into the previous word.
    lead = words[i].start - 0.06
    if i > 0:
        lead = max(lead, words[i - 1].end)
    tail = words[j].end + 0.10
    if j + 1 < len(words):
        tail = min(tail, words[j + 1].start)
    piece = Piece(max(0.0, lead), tail)

    if piece.start < clip_start + _COLD_OPEN_NOT_BEFORE:
        return None
    if not COLD_OPEN_MIN <= piece.duration <= COLD_OPEN_MAX:
        return None
    return piece


# --------------------------------------------------------------------------
# timeline
# --------------------------------------------------------------------------

def _overlap(w: Word, p: Piece) -> float:
    return min(w.end, p.end) - max(w.start, p.start)


def remap(words: list[Word], cut: Cut) -> list[Word]:
    """Words on the output timeline, for subtitles.

    Teaser words appear twice - once in the teaser, once where the clip says
    them - which is exactly what the viewer hears. A word spanning a removed
    pause belongs to the piece holding most of it and is clamped to that piece.
    """
    out: list[Word] = []
    offset = 0.0
    offsets = []
    for p in cut.pieces:
        offsets.append(offset)
        offset += p.duration

    n_teaser = len(cut.teaser)
    for k, p in enumerate(cut.teaser):
        for w in words:
            mid = (w.start + w.end) / 2
            if p.start <= mid < p.end:
                out.append(_place(w, p, offsets[k]))

    for w in words:
        best, best_k = 0.0, -1
        for k, p in enumerate(cut.body, start=n_teaser):
            ov = _overlap(w, p)
            if ov > best:
                best, best_k = ov, k
        if best_k >= 0:
            out.append(_place(w, cut.pieces[best_k], offsets[best_k]))
    return out


def _place(w: Word, p: Piece, offset: float) -> Word:
    start = offset + max(0.0, w.start - p.start)
    end = offset + min(p.duration, w.end - p.start)
    return Word(start=start, end=max(end, start + 0.01), text=w.text)


# --------------------------------------------------------------------------
# cutting
# --------------------------------------------------------------------------

def probe_fps(video: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    num, _, den = proc.stdout.strip().partition("/")
    fps = float(num) / float(den or 1)
    if fps <= 0:
        raise RuntimeError(f"could not read the frame rate of {video.name}")
    return fps


def snap(cut: Cut, fps: float) -> Cut:
    """Move every boundary onto the source's frame grid.

    The cut is made in whole frames, so the subtitle timeline and the flash
    have to be computed from the same whole frames or they drift apart.
    """
    def on_grid(pieces: list[Piece]) -> list[Piece]:
        out = [Piece(round(p.start * fps) / fps, round(p.end * fps) / fps) for p in pieces]
        return [p for p in out if p.duration > 0]

    return Cut(teaser=on_grid(cut.teaser), body=on_grid(cut.body))


def _frames(p: Piece, fps: float) -> int:
    return max(1, round(p.duration * fps))


def cut_inputs(video: Path, cut: Cut, fps: float) -> list[str]:
    """One seeked input per piece.

    Not one input split N ways: concat drains its inputs in order, so every
    frame between the clip start and a teaser taken from 40 s in would sit in
    the split's queue until the teaser finished - gigabytes at 1080p60.
    """
    args: list[str] = []
    for p in cut.pieces:
        args += ["-accurate_seek", "-ss", f"{p.start:.6f}",
                 "-t", f"{_frames(p, fps) / fps + 0.5:.6f}", "-i", str(video)]
    return args


def cut_graph(cut: Cut, fps: float) -> str:
    """Filtergraph that trims input i to piece i and joins them in order.

    Each piece is counted in whole frames and its audio is trimmed to exactly
    the same span. Trimming both by timestamp instead leaves a piece's video up
    to a frame longer than its audio, and across a dozen cuts that adds up to
    visible lip-sync drift.
    """
    parts = []
    joined = []
    for i, p in enumerate(cut.pieces):
        n = _frames(p, fps)
        dur = n / fps
        fade = min(_AUDIO_FADE, dur / 4)
        parts.append(f"[{i}:v]trim=end_frame={n},setpts=PTS-STARTPTS[v{i}]")
        parts.append(
            f"[{i}:a]atrim=end={dur:.6f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={fade:.4f},"
            f"afade=t=out:st={dur - fade:.6f}:d={fade:.4f}[a{i}]"
        )
        joined.append(f"[v{i}][a{i}]")
    parts.append("".join(joined) + f"concat=n={len(cut.pieces)}:v=1:a=1[cv][ca]")
    return ";".join(parts)


def _video_args(codec: str, cfg: Config) -> list[str]:
    # Near-lossless: this file is an intermediate, and the final render
    # re-encodes it. Anything visible here would be visible twice.
    if codec.endswith("_nvenc"):
        return ["-c:v", codec, "-preset", cfg.nvenc_preset, "-cq", "16"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14"]


def cut_to_file(video: Path, cut: Cut, out_path: Path, cfg: Config,
                fps: float | None = None) -> Path:
    """Write the pieces of ``cut`` into one intermediate file at source size."""
    fps = fps or probe_fps(video)
    base = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        *cut_inputs(video, cut, fps),
        "-filter_complex", cut_graph(cut, fps),
        "-map", "[cv]", "-map", "[ca]",
    ]
    # PCM audio: the final render encodes AAC once, not twice.
    tail = ["-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(out_path)]

    proc = subprocess.run(base + _video_args(cfg.video_codec, cfg) + tail,
                          capture_output=True, text=True)
    if proc.returncode != 0 and cfg.video_codec.endswith("_nvenc"):
        retry = subprocess.run(base + _video_args("libx264", cfg) + tail,
                               capture_output=True, text=True)
        if retry.returncode == 0:
            print("    ! NVENC failed on the cut, used libx264 instead")
            return out_path
        proc = retry
    if proc.returncode != 0:
        raise RuntimeError(f"cut failed for {out_path.name}:\n{proc.stderr.strip()[:800]}")
    return out_path
