"""An unpunctuated transcript must stop the run before selection.

Whisper once returned 20 sentence ends for 66 minutes of speech. Selection snaps
picks to sentence edges, so every pick collapsed - but only after 17 Gemini
calls. Two fixes are pinned here: the initial prompt that brings punctuation
back, and the guard that stops before any quota is spent.
"""

import pytest

from clipper import pipeline, select, transcribe
from clipper.config import Config
from clipper.transcribe import Segment, Transcript, Word


def _transcript(texts: list[str], seconds_per_word: float = 0.4) -> Transcript:
    """One segment per text, words laid end to end."""
    segments, t = [], 0.0
    for text in texts:
        words = []
        for token in text.split():
            words.append(Word(start=t, end=t + seconds_per_word, text=" " + token))
            t += seconds_per_word
        segments.append(Segment(start=words[0].start, end=words[-1].end,
                                text=text, words=words))
    return Transcript(language="en", duration=t, segments=segments)


PUNCTUATED = ["We build software. Anyone can use it. Isn't that the point?"] * 20
RUN_ON = ["we build software anyone can use it isnt that the point and so on"] * 20


def test_punctuated_speech_clears_the_threshold():
    rate = select.sentences_per_minute(_transcript(PUNCTUATED))
    assert rate >= select.MIN_SENTENCES_PER_MINUTE


def test_run_on_speech_falls_below_it():
    rate = select.sentences_per_minute(_transcript(RUN_ON))
    assert rate < select.MIN_SENTENCES_PER_MINUTE


def test_guard_stops_an_unpunctuated_transcript():
    with pytest.raises(RuntimeError, match="whisper_initial_prompt"):
        pipeline._check_punctuation(_transcript(RUN_ON), Config())


def test_guard_passes_a_punctuated_transcript():
    pipeline._check_punctuation(_transcript(PUNCTUATED), Config())


class _FakeModel:
    def __init__(self):
        self.kwargs = None

    def transcribe(self, path, **kwargs):
        self.kwargs = kwargs

        class _Info:
            language, duration = "en", 0.0

        return iter(()), _Info()


@pytest.mark.parametrize("prompt, expected", [
    ("Hello. Welcome to the show.", "Hello. Welcome to the show."),
    ("", None),  # empty means no prompt, not an empty-string prompt
])
def test_initial_prompt_reaches_whisper(tmp_path, prompt, expected):
    model = _FakeModel()
    cfg = Config(whisper_initial_prompt=prompt)
    transcribe._decode(model, tmp_path / "a.wav", cfg, "en")
    assert model.kwargs["initial_prompt"] == expected
