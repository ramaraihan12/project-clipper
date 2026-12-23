"""429 and 503 look alike and need opposite handling; the chain proves it.

Measured 23 Sep 2026: `gemini-flash-latest` returned 429 while
`gemini-3.5-flash` answered normally in the same second - quota is per model.
Retrying a 429 like a capacity blip once spent ~67 calls to do ~2 calls of work.
"""

import sys
import types

import pytest

from clipper import gemini
from clipper.config import Config


class _Status(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"{code} from fake model")
        self.code = code


def _install(monkeypatch, behaviour: dict, calls: list) -> None:
    """Fake google.genai where each model name has a scripted outcome.

    ``behaviour`` maps model name -> int status to raise, or "OK" to succeed.
    """

    class _Models:
        def generate_content(self, **kwargs):
            model = kwargs.get("model")
            calls.append(model)
            outcome = behaviour.get(model, 404)
            if outcome == "OK":
                return types.SimpleNamespace(text='[{"ok": true}]')
            raise _Status(outcome)

    class _Client:
        def __init__(self, **kwargs):
            self.models = _Models()

    genai_mod = types.ModuleType("google.genai")
    genai_mod.Client = _Client
    types_mod = types.ModuleType("google.genai.types")

    class _GCC:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    types_mod.GenerateContentConfig = _GCC
    genai_mod.types = types_mod
    google_mod = types.ModuleType("google")
    google_mod.genai = genai_mod

    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)
    monkeypatch.setattr(gemini.time, "sleep", lambda _s: None)


@pytest.fixture()
def cfg(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-real-one")
    return Config(
        gemini_model="primary",
        gemini_model_fallbacks=["second", "third"],
    )


def test_quota_exhaustion_falls_forward_to_the_next_model(cfg, monkeypatch):
    """The whole point: a 429 on one model must not end the run."""
    calls: list = []
    _install(monkeypatch, {"primary": 429, "second": "OK"}, calls)

    out = gemini.generate_json("p", cfg, temperature=0.4)

    assert out == '[{"ok": true}]'
    assert "second" in calls, "never tried the fallback"


def test_429_is_not_retried_like_a_capacity_blip(cfg, monkeypatch):
    """A spent daily quota must cost 2 calls, not the full patient budget."""
    calls: list = []
    _install(monkeypatch, {"primary": 429, "second": "OK"}, calls)

    gemini.generate_json("p", cfg, temperature=0.4,
                         attempts=gemini.PATIENT_ATTEMPTS)

    primary_calls = [c for c in calls if c == "primary"]
    assert len(primary_calls) == gemini.QUOTA_ATTEMPTS == 2, (
        f"burned {len(primary_calls)} calls on an exhausted quota")


def test_503_still_gets_the_full_patient_budget(cfg, monkeypatch):
    """Capacity genuinely recovers, so this one must keep waiting."""
    calls: list = []
    _install(monkeypatch, {"primary": 503, "second": "OK"}, calls)

    gemini.generate_json("p", cfg, temperature=0.4,
                         attempts=gemini.PATIENT_ATTEMPTS)

    primary_calls = [c for c in calls if c == "primary"]
    assert len(primary_calls) == gemini.PATIENT_ATTEMPTS == 8


def test_retired_model_switches_immediately_without_retrying(cfg, monkeypatch):
    """404 means gone - gemini-2.5-flash did exactly this."""
    calls: list = []
    _install(monkeypatch, {"primary": 404, "second": "OK"}, calls)

    gemini.generate_json("p", cfg, temperature=0.4)

    assert calls.count("primary") == 1, "retried a model that no longer exists"
    assert "second" in calls


def test_bad_key_does_not_walk_the_chain(cfg, monkeypatch):
    """403 is the same on every model; trying them all buries the message."""
    calls: list = []
    _install(monkeypatch, {"primary": 403, "second": "OK"}, calls)

    with pytest.raises(Exception):
        gemini.generate_json("p", cfg, temperature=0.4)

    assert calls == ["primary"], f"kept going after a fatal error: {calls}"


def test_every_model_exhausted_raises(cfg, monkeypatch):
    calls: list = []
    _install(monkeypatch, {"primary": 429, "second": 429, "third": 429}, calls)

    with pytest.raises(Exception):
        gemini.generate_json("p", cfg, temperature=0.4)

    assert set(calls) == {"primary", "second", "third"}


def test_chain_drops_duplicates(cfg, monkeypatch):
    """A fallback repeating the primary would double-spend a dead quota."""
    c = Config(gemini_model="primary",
               gemini_model_fallbacks=["primary", "second"])
    assert gemini.model_chain(c) == ["primary", "second"]
