"""The retry budget must depend on whether a fallback exists.

A run once died after ~16s of retries having already spent two minutes on
ingest and transcription, because a binding brief forbids the heuristic and the
run had nothing to fail into. These tests pin the budget so that regression
cannot come back silently.
"""

import sys
import types

import pytest

from clipper import gemini
from clipper.config import Config


class _Unavailable(Exception):
    """Shaped like a google-genai 503, which is what capacity spikes raise."""

    def __init__(self) -> None:
        super().__init__("503 UNAVAILABLE. Model is overloaded.")
        self.code = 503


class _Permanent(Exception):
    """A 404 - retired model. Retrying only delays a message worth reading."""

    def __init__(self) -> None:
        super().__init__("404 NOT_FOUND. Model does not exist.")
        self.code = 404


def _install_fake_genai(monkeypatch, exc_factory, calls: list) -> None:
    """Replace google.genai so no request leaves the machine."""

    class _Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs.get("model"))
            raise exc_factory()

    class _Client:
        def __init__(self, **kwargs):
            self.models = _Models()

    genai_mod = types.ModuleType("google.genai")
    genai_mod.Client = _Client

    types_mod = types.ModuleType("google.genai.types")

    class _GenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    types_mod.GenerateContentConfig = _GenerateContentConfig
    genai_mod.types = types_mod

    google_mod = types.ModuleType("google")
    google_mod.genai = genai_mod

    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)
    # Waiting out a real backoff would make the suite unusable.
    monkeypatch.setattr(gemini.time, "sleep", lambda _seconds: None)


def _cfg(monkeypatch) -> Config:
    """A single-model chain: these tests are about the PER-MODEL budget.

    Falling forward to another model is a separate behaviour with its own
    file (test_gemini_chain.py). Leaving the default fallbacks in would mix
    the two and make the call counts here meaningless.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-real-one")
    return Config(gemini_model_fallbacks=[])


def test_default_budget_is_four_attempts(monkeypatch):
    """With a fallback available, four attempts is the whole budget."""
    calls: list = []
    _install_fake_genai(monkeypatch, _Unavailable, calls)

    with pytest.raises(Exception):
        gemini.generate_json("prompt", _cfg(monkeypatch), temperature=0.4)

    assert len(calls) == gemini.MAX_ATTEMPTS == 4


def test_patient_budget_is_used_when_asked(monkeypatch):
    """With nothing to fail into, the call waits considerably longer."""
    calls: list = []
    _install_fake_genai(monkeypatch, _Unavailable, calls)

    with pytest.raises(Exception):
        gemini.generate_json("prompt", _cfg(monkeypatch), temperature=0.4,
                             attempts=gemini.PATIENT_ATTEMPTS)

    assert len(calls) == gemini.PATIENT_ATTEMPTS
    assert gemini.PATIENT_ATTEMPTS > gemini.MAX_ATTEMPTS


def test_patient_budget_still_refuses_to_retry_permanent_errors(monkeypatch):
    """A retired model or a bad key must surface at once, patience or not.

    Retrying a 404 eight times only delays the one message that can fix it.
    """
    calls: list = []
    _install_fake_genai(monkeypatch, _Permanent, calls)

    with pytest.raises(Exception):
        gemini.generate_json("prompt", _cfg(monkeypatch), temperature=0.4,
                             attempts=gemini.PATIENT_ATTEMPTS)

    assert len(calls) == 1
