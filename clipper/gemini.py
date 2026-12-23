"""One place that talks to Gemini, so both callers retry the same way.

Why this exists
---------------
Both callers - highlight selection and caption writing - are built to fall back
to an offline heuristic when the model is unreachable. That fallback is correct
and must stay. But without a retry in front of it, the fallback fires far more
often than it should: a single ``503 UNAVAILABLE`` costs a whole job its model
output, and 503 from Gemini means "busy, try again", not "this will not work".

Measured on 21 Sep 2026: a direct call succeeded, and a pipeline run seconds
later hit 503 and silently degraded every clip in the job to heuristic copy.
Retrying turns that into a two-second pause.

The transient set is deliberately narrow. A bad API key or a retired model is
permanent, and retrying those just delays an error the user needs to read.
"""

from __future__ import annotations

import random
import time

from .config import Config

# HTTP codes worth waiting out. 503 is capacity, 429 is rate limiting, and
# 500/502/504 are Google-side faults. Everything else - 400 bad request, 401
# and 403 auth - is permanent and must surface immediately.
_TRANSIENT = (429, 500, 502, 503, 504)

# Retrying these on the SAME model is pointless, but another model may well
# answer, because quota and retirement are both per-model.
#   429  our quota for this model is spent
#   404  this model is retired (gemini-2.5-flash, measured 23 Sep 2026)
_SWITCH_MODEL = (404, 429)

# Auth and request problems that no model will answer. Switching just produces
# the same error N times and buries the message the user needs to read.
_FATAL = (400, 401, 403)

MAX_ATTEMPTS = 4

# 429 gets a deliberately SHORT budget, and that is the opposite of how it
# reads. Two justifications, both measured:
#
# 1. This pipeline makes 2 model calls per job - one for selection, one for
#    captions, each covering every clip at once. A per-minute rate limit
#    therefore practically never binds. So a 429 here almost always means the
#    DAILY quota, which no amount of backoff will clear.
# 2. Retrying it does active harm: one retry storm spent ~67 calls, of which
#    ~2 did real work, and the quota they burned was the quota they were
#    waiting for.
#
# So: fail fast and hand over to the next model, which has its own bucket.
QUOTA_ATTEMPTS = 2

# When the caller has a usable offline fallback, four attempts (~16s of waiting)
# is the right budget: losing the model costs quality, not the run.
#
# When it has none - a binding campaign brief forbids the heuristic, because the
# heuristic cannot read a brief - the arithmetic inverts. Failing there throws
# away the transcription that already succeeded, so waiting minutes is cheaper
# than starting over.
PATIENT_ATTEMPTS = 8


def _status_of(exc: Exception) -> int:
    """Best-effort HTTP status from a google-genai exception."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    # Some errors only carry the status in their text.
    text = str(exc)
    for code in _TRANSIENT:
        if str(code) in text:
            return code
    return 0


def is_transient(exc: Exception) -> bool:
    return _status_of(exc) in _TRANSIENT


def model_chain(cfg: Config) -> list[str]:
    """The primary model followed by its fallbacks, without duplicates."""
    chain = [cfg.gemini_model]
    for name in (cfg.gemini_model_fallbacks or []):
        if name and name not in chain:
            chain.append(name)
    return chain


def _generate_on(model: str, prompt: str, cfg: Config, temperature: float,
                 label: str, max_attempts: int) -> str:
    """One model, with backoff. Raises once its budget is spent."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=cfg.gemini_api_key)
    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
    )

    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.models.generate_content(
                model=model, contents=prompt, config=config,
            )
            if attempt > 1:
                print(f"  {label}: recovered on attempt {attempt}")
            return resp.text
        except Exception as exc:  # noqa: BLE001 - classified just below
            status = _status_of(exc)
            # A spent quota does not refill by waiting, so it gets a much
            # shorter budget than a capacity 503 does.
            budget = QUOTA_ATTEMPTS if status == 429 else max_attempts
            if status in _FATAL or status == 404:
                raise
            if not is_transient(exc) or attempt >= budget:
                raise
            delay = min(2 ** attempt + random.random(), 30)
            print(f"  ! {label}: {status} from {model}; "
                  f"retry {attempt}/{budget - 1} in {delay:.1f}s")
            time.sleep(delay)

    raise RuntimeError("unreachable")


def generate_json(prompt: str, cfg: Config, temperature: float,
                  label: str = "gemini", attempts: int | None = None) -> str:
    """Run one JSON-mode prompt, falling forward through the model chain.

    Returns the raw response text. Raises the last exception only after every
    model has failed, which is the signal for the caller to use its offline
    fallback.

    ``attempts`` overrides the per-model retry budget; pass
    ``PATIENT_ATTEMPTS`` when there is no fallback to fail into.
    """
    max_attempts = attempts or MAX_ATTEMPTS
    chain = model_chain(cfg)

    last: Exception | None = None
    for i, model in enumerate(chain):
        try:
            text = _generate_on(model, prompt, cfg, temperature, label,
                                max_attempts)
            if i > 0:
                # Say it loudly: a fallback model answered, so this output did
                # not come from the model the config names. For brief-bound
                # selection that is a quality note worth seeing in the log.
                print(f"  {label}: answered by FALLBACK model {model} "
                      f"(primary {chain[0]} was unavailable)")
            return text
        except Exception as exc:  # noqa: BLE001 - classified right here
            last = exc
            status = _status_of(exc)
            if status in _FATAL:
                raise  # bad key or denied access; every model says the same
            remaining = chain[i + 1:]
            if not remaining:
                break
            why = {404: "retired", 429: "out of quota"}.get(status, f"{status}")
            print(f"  ! {label}: {model} {why}; switching to {remaining[0]}")

    if last is not None and _status_of(last) == 429:
        print(
            f"  ! {label}: every model in the chain is out of quota "
            f"({', '.join(chain)}).\n"
            f"    Daily quota does NOT clear by waiting. Add another model to "
            f"gemini_model_fallbacks, or resume tomorrow."
        )
    raise last if last else RuntimeError("unreachable")
