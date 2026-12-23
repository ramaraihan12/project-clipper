"""Cold open + jump cuts (clipper/edit.py).

The pure parts are tested on numbers; the cutting is rendered for real with
ffmpeg, because the failure that matters - audio drifting away from the picture
across a dozen cuts - only exists in a real file.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from clipper import edit, hooks
from clipper.config import Config
from clipper.edit import Cut, Piece
from clipper.render import flash_graph
from clipper.subtitles import build
from clipper.transcribe import Segment, Transcript, Word

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                  reason="ffmpeg not installed")


def _cfg(tmp_path: Path, **kw) -> Config:
    return Config(work_dir=tmp_path / "w", output_dir=tmp_path / "o",
                  state_dir=tmp_path / "s", secrets_dir=tmp_path / "x", **kw)


# --- silences -------------------------------------------------------------

def test_silences_are_read_as_absolute_seconds():
    stderr = ("[silencedetect @ 0] silence_start: 1.5\n"
              "[silencedetect @ 0] silence_end: 2.25 | silence_duration: 0.75\n"
              "[silencedetect @ 0] silence_start: 9.8\n")
    # The last silence runs off the end of the input and never gets an end line.
    assert edit.parse_silences(stderr, 100.0, 10.0) == [(101.5, 102.25), (109.8, 110.0)]


def test_pause_is_removed_but_its_edges_are_kept():
    pieces = edit.tighten(Piece(0.0, 10.0), [(4.0, 5.0)])
    assert [(p.start, p.end) for p in pieces] == [(0.0, pytest.approx(4.12)),
                                                  (pytest.approx(4.88), 10.0)]


def test_short_pause_is_left_alone():
    # 0.35 s minus two 0.12 s pads leaves 0.11 s: not worth a visible jump.
    assert len(edit.tighten(Piece(0.0, 10.0), [(4.0, 4.35)])) == 1


def test_a_syllable_between_two_pauses_is_not_flashed_on_screen():
    # Leaves 0.34 s of speech between the two cuts.
    pieces = edit.tighten(Piece(0.0, 10.0), [(3.0, 4.0), (4.1, 5.1)])
    assert len(pieces) == 2
    assert all(p.duration >= 0.35 for p in pieces)
    assert pieces[0].start == 0.0 and pieces[-1].end == 10.0


def test_leading_silence_just_starts_later():
    pieces = edit.tighten(Piece(0.0, 10.0), [(0.0, 1.0)])
    assert [(p.start, p.end) for p in pieces] == [(pytest.approx(0.88), 10.0)]


# --- cold open ------------------------------------------------------------

def _words(texts: list[str], start: float = 0.0, step: float = 0.4) -> list[Word]:
    return [Word(start=start + i * step, end=start + i * step + 0.3, text=f" {t}")
            for i, t in enumerate(texts)]


_LINE = ("well these days I bake bread . if you never rest the dough "
         "it comes out flat almost every time . that's it").split()


def test_quote_is_found_despite_punctuation_and_case():
    words = _words(_LINE)
    i, j = edit.find_quote(words, "If you never rest the dough, it comes out flat!")
    assert (words[i].text.strip(), words[j].text.strip()) == ("if", "flat")


def test_quote_the_model_reworded_slightly_still_matches():
    words = _words(_LINE)
    found = edit.find_quote(words, "if you don't rest the dough it comes out flat")
    assert found is not None
    # The reworded word is inside the span, so the teaser still opens on "if".
    assert (words[found[0]].text.strip(), words[found[1]].text.strip()) == ("if", "flat")


def test_quote_that_is_not_in_the_clip_is_rejected():
    assert edit.find_quote(_words(_LINE), "everyone should open a bakery this year") is None


def test_cold_open_is_the_quoted_span_with_a_little_lead_in():
    words = _words(_LINE, start=6.0)
    piece = edit.cold_open_piece(words, "if you never rest the dough it comes out flat", 0.0)
    assert piece is not None
    first = next(w for w in words if w.text.strip() == "if")
    last = next(w for w in words if w.text.strip() == "flat")
    prev = words[words.index(first) - 1]
    assert prev.end <= piece.start < first.start
    assert last.end < piece.end <= words[words.index(last) + 1].start


def test_cold_open_from_the_first_seconds_is_refused():
    # It would play the same line twice in a row.
    words = _words(_LINE)
    assert edit.cold_open_piece(words, "well these days I bake bread", 0.0) is None
    # A pick 6.2 s in would be heard again right after the flash.
    late = _words(_LINE, start=3.4)  # "if" lands at 6.2 s
    assert edit.cold_open_piece(late, "if you never rest the dough it comes out flat", 0.0) is None


def test_cold_open_too_short_to_read_is_refused():
    assert edit.cold_open_piece(_words(_LINE), "that's it", 0.0) is None


def test_cold_open_longer_than_a_teaser_is_refused():
    words = _words(_LINE, step=1.0)
    assert edit.cold_open_piece(
        words, "if you never rest the dough it comes out flat", 0.0) is None


# --- timeline -------------------------------------------------------------

def test_teaser_words_play_first_then_again_in_place():
    words = [Word(1.0, 1.3, " one"), Word(5.0, 5.3, " two"), Word(5.4, 5.7, " three")]
    cut = Cut(teaser=[Piece(4.9, 5.8)], body=[Piece(0.0, 6.0)])
    out = edit.remap(words, cut)
    assert [w.text.strip() for w in out] == ["two", "three", "one", "two", "three"]
    assert out[0].start == pytest.approx(0.1)
    # Body starts after the 0.9 s teaser.
    assert out[2].start == pytest.approx(0.9 + 1.0)


def test_words_after_a_cut_move_back_by_the_removed_pause():
    words = [Word(1.0, 1.3, " a"), Word(6.0, 6.3, " b")]
    cut = Cut(body=[Piece(0.0, 3.0), Piece(5.0, 8.0)])
    out = edit.remap(words, cut)
    assert out[1].start == pytest.approx(3.0 + 1.0)


def test_boundaries_snap_to_the_frame_grid():
    cut = edit.snap(Cut(body=[Piece(0.01, 1.02), Piece(2.49, 3.0)]), 30.0)
    for p in cut.pieces:
        for t in (p.start, p.end):
            assert abs(t * 30 - round(t * 30)) < 1e-9


# --- subtitles ------------------------------------------------------------

def test_hook_stays_up_until_the_flash(tmp_path):
    cfg = _cfg(tmp_path, hook_overlay_seconds=3.0)
    ass = build(_words(["a", "b"]), 0.0, 20.0, cfg, tmp_path / "c.ass",
                hook="NO YEAST?", hook_seconds=4.6).read_text(encoding="utf-8")
    assert ",0:00:00.00,0:00:04.60,Hook," in ass


def test_caption_line_never_crosses_the_flash(tmp_path):
    # The teaser's last word and the clip's first word once shared a line.
    cfg = _cfg(tmp_path, hook_overlay_seconds=3.0)
    words = [Word(2.5, 2.9, " flat."), Word(3.1, 3.3, " You"), Word(3.3, 3.6, " might")]
    ass = build(words, 0.0, 10.0, cfg, tmp_path / "c.ass", hook="H",
                hook_seconds=3.0).read_text(encoding="utf-8")
    main = [l for l in ass.splitlines() if ",Main," in l]
    assert not any("flat." in l and "You" in l for l in main)


def test_marked_hook_words_are_drawn_red_and_the_markers_vanish(tmp_path):
    cfg = _cfg(tmp_path, hook_overlay_seconds=3.0)
    ass = build(_words(["a"]), 0.0, 5.0, cfg, tmp_path / "c.ass",
                hook="NO TIME TO COOK? WATCH *THIS FIRST!!*").read_text(encoding="utf-8")
    line = next(l for l in ass.splitlines() if ",Hook," in l and l.startswith("Dialogue"))
    assert "{\\c&H000000FF&}THIS FIRST!!{\\r}" in line
    assert "*" not in line


def test_unpaired_marker_is_dropped(tmp_path):
    cfg = _cfg(tmp_path, hook_overlay_seconds=3.0)
    ass = build(_words(["a"]), 0.0, 5.0, cfg, tmp_path / "c.ass",
                hook="bread *without yeast").read_text(encoding="utf-8")
    line = next(l for l in ass.splitlines() if ",Hook," in l and l.startswith("Dialogue"))
    assert "*" not in line and "without" in line


# --- hooks pass -----------------------------------------------------------

def test_hook_pass_reads_hook_and_cold_open(monkeypatch, tmp_path):
    from clipper import gemini as gemini_api

    seen = {}
    reply = [{"index": 3, "hook": "NO *YEAST*?", "cold_open": "if you never rest the dough"}]

    def fake(prompt, *a, **k):
        seen["prompt"] = prompt
        return json.dumps(reply)

    monkeypatch.setattr(gemini_api, "generate_json", fake)
    cfg = _cfg(tmp_path, campaign={"focus": "bread", "hook_examples": ["YOUR BREAD IS LYING TO YOU"]})
    picks = hooks.write([(3, "clip text")], cfg)
    assert picks[3].hook == "NO *YEAST*?"
    assert picks[3].cold_open == "if you never rest the dough"
    assert "YOUR BREAD IS LYING TO YOU" in seen["prompt"]
    assert "NOT be the clip's first sentence" in seen["prompt"]


def test_failed_hook_pass_keeps_the_clips(monkeypatch, tmp_path):
    from clipper import gemini as gemini_api

    def boom(*a, **k):
        raise RuntimeError("503")

    monkeypatch.setattr(gemini_api, "generate_json", boom)
    cfg = _cfg(tmp_path)
    monkeypatch.setenv(cfg.gemini_api_key_env, "test")
    assert hooks.rewrite([(1, "x")], cfg) == {}


# --- real ffmpeg ------------------------------------------------------------

def _probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,duration,width,height:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """14 s of 30 fps picture and a tone that goes quiet from 3.0 to 4.2 s."""
    out = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=14",
         "-f", "lavfi", "-i",
         "sine=frequency=440:duration=14,volume=enable='between(t,3,4.2)':volume=0",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(out)],
        check=True, capture_output=True)
    return out


@needs_ffmpeg
def test_silence_is_found_in_the_audio(source, tmp_path):
    cfg = _cfg(tmp_path, jump_cut_seconds=0.4)
    found = edit.detect_silences(source, 1.0, 7.0, cfg)
    assert len(found) == 1
    a, b = found[0]
    assert a == pytest.approx(3.0, abs=0.05) and b == pytest.approx(4.2, abs=0.05)


@needs_ffmpeg
def test_cut_file_keeps_audio_and_picture_the_same_length(source, tmp_path):
    cfg = _cfg(tmp_path)
    cut = edit.snap(Cut(teaser=[Piece(5.0, 7.0)],
                        body=[Piece(0.0, 1.03), Piece(1.51, 2.77), Piece(3.2, 8.0)]), 30.0)
    out = edit.cut_to_file(source, cut, tmp_path / "cut.mkv", cfg)
    info = _probe(out)
    total = float(info["format"]["duration"])
    assert total == pytest.approx(cut.duration, abs=0.05)
    # Per-piece rounding must not add up: each piece is trimmed to the same
    # whole frames on both streams.
    frames = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True).stdout.strip()
    assert int(frames) == round(cut.duration * 30)


@needs_ffmpeg
def test_flash_graph_is_accepted_by_ffmpeg(tmp_path):
    out = tmp_path / "flash.mp4"
    proc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:size=320x240:rate=30:duration=2",
         "-filter_complex", flash_graph(1.0, "0:v", "out"), "-map", "[out]",
         "-c:v", "libx264", "-preset", "ultrafast", str(out)],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    # The frame on the flash is white; one well before it is still black.
    def mean_at(t: float) -> float:
        raw = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", str(out), "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        return sum(raw) / len(raw)
    assert mean_at(1.0) > 200
    assert mean_at(0.5) < 30


@needs_ffmpeg
def test_subtitles_render_from_a_folder_with_an_apostrophe(source, tmp_path):
    from clipper.reframe import ReframePlan
    from clipper.render import render

    folder = tmp_path / "Baker's dir"
    folder.mkdir()
    cfg = _cfg(tmp_path, audio_loudnorm=False)
    ass = build(_words(["a", "b"]), 0.0, 1.0, cfg, folder / "c.ass")
    render(source, 0.0, 1.0, tmp_path / "out.mp4", 640, 360,
           ReframePlan("center", [0.5]), cfg, ass)


@needs_ffmpeg
def test_render_clip_end_to_end(source, tmp_path):
    from clipper.pipeline import describe_cut, render_clip

    cfg = _cfg(tmp_path, reframe_mode="center", cold_open=True, jump_cut_seconds=0.4,
               hook_overlay_seconds=3.0, audio_loudnorm=False)
    texts = [f"word{i}" for i in range(34)]
    words = [Word(0.2 + i * 0.35, 0.45 + i * 0.35, f" {t}") for i, t in enumerate(texts[:8])]
    words += [Word(4.4 + i * 0.35, 4.65 + i * 0.35, f" {t}") for i, t in enumerate(texts[8:])]
    transcript = Transcript(language="en", duration=14.0,
                            segments=[Segment(0.0, 14.0, "", words)])
    quote = " ".join(texts[22:28])  # ~9.3-11.3 s in the source

    framing, cut = render_clip(source, 640, 360, transcript, 0.0, 14.0,
                               tmp_path / "clip.mp4", cfg,
                               hook="NO *YEAST*?", cold_open=quote)

    assert cut.teaser, "the quote should have become a cold open"
    assert len(cut.body) == 2, "the 3.0-4.2 s pause should have been cut"
    info = _probe(tmp_path / "clip.mp4")
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (cfg.width, cfg.height)
    assert float(info["format"]["duration"]) == pytest.approx(cut.duration, abs=0.1)
    fields = describe_cut(cut)
    assert fields["cold_open_span"] is not None and len(fields["pieces"]) == 3
    assert not list(cfg.work_dir.glob("*.cut.mkv")), "intermediate must be cleaned up"
