"""Split-off word pieces must burn in as one word.

Whisper returns "250,000" as " 250" + ",000". Joining each token with a space
would burn "250 ,000" into the clip.
"""

from clipper.config import Config
from clipper.subtitles import _glue_fragments, build
from clipper.transcribe import Word


def _w(start, text):
    return Word(start=start, end=start + 0.3, text=text)


def test_fragments_rejoin_the_previous_word():
    words = [_w(0.0, " Bake"), _w(0.3, " 250"), _w(0.6, ",000"), _w(0.9, " loaves"),
             _w(1.2, " 99"), _w(1.5, "%"), _w(1.8, " re"), _w(2.1, "-heat")]
    glued = _glue_fragments(words)
    assert [w.text.strip() for w in glued] == ["Bake", "250,000", "loaves", "99%", "re-heat"]


def test_glued_word_spans_both_timestamps():
    glued = _glue_fragments([_w(1.0, " 250"), _w(1.3, ",000")])
    assert (glued[0].start, glued[0].end) == (1.0, 1.6)


def test_a_leading_fragment_is_kept_not_dropped():
    # A clip can open on a fragment when its start lands mid-word; there is
    # nothing to glue it to, so it must still be shown.
    glued = _glue_fragments([_w(0.0, ",000"), _w(0.3, " loaves")])
    assert [w.text for w in glued] == [",000", " loaves"]


def test_burned_subtitles_never_show_the_gap(tmp_path):
    words = [_w(0.0, " 250"), _w(0.3, ",000"), _w(0.6, " loaves"), _w(0.9, " each"),
             _w(1.2, " year.")]
    ass = build(words, 0.0, 2.0, Config(), tmp_path / "c.ass").read_text(encoding="utf-8")
    assert "250 ,000" not in ass
    assert "250,000" in ass
