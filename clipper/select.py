"""Pick which parts of a long video become clips.

Two strategies, same output shape:

* ``gemini``    - asks Gemini Flash to pick self-contained, hook-forward moments.
* ``heuristic`` - offline scoring, used when there is no API key or the call
  fails. Rewards hooks, speech density and clean closure; penalises spans that
  refer back to material the clip does not carry.

Both snap their boundaries to sentence edges so clips never open or close
mid-word, which is the single most common reason a clip reads as low effort.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .config import Config
from .errors import BriefViolation
from .transcribe import Transcript

# Openers that tend to front-load curiosity in short form.
_HOOK_PATTERNS = (
    r"\bhow to\b", r"\bwhy\b", r"\bthe (?:secret|truth|problem|reason|trick)\b",
    r"\bnobody\b", r"\bmost people\b", r"\bhere'?s\b", r"\bnever\b", r"\balways\b",
    r"\bbiggest\b", r"\bmistake\b", r"\bactually\b", r"\bstop\b", r"\byou need to\b",
    r"\blisten\b", r"\bimagine\b", r"\bwhat if\b", r"\bthis is\b",
    # Indonesian
    r"\bcara\b", r"\bkenapa\b", r"\brahasia\b", r"\bjangan\b", r"\bternyata\b",
    r"\bkesalahan\b", r"\bpaling\b", r"\bharus\b", r"\bsebenarnya\b",
)
_HOOK_RE = re.compile("|".join(_HOOK_PATTERNS), re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?…]$|[.!?…][\"')\]]$")

# Phrases that point at material the clip will not carry with it. A viewer who
# never saw the source cannot follow these.
_BACKREF_PATTERNS = (
    r"\bas (?:i|we) (?:mentioned|said|discussed)\b",
    r"\blike i said\b",
    r"\b(?:going|getting) back to\b",
    r"\bearlier in (?:this|the) video\b",
    r"\bas you (?:saw|just saw)\b",
    r"\bthat i (?:talked|told you) about\b",
    # Indonesian
    r"\bseperti (?:yang )?(?:saya|aku|gua|gue|kita) bilang\b",
    r"\bkayak (?:yang )?(?:tadi|saya|gua|gue) bilang\b",
    r"\bbalik lagi ke\b",
    r"\btadi (?:kita|saya|gua|gue) (?:bahas|bilang)\b",
    r"\byang tadi (?:saya|kita|aku|gua|gue)\b",
)
_BACKREF_RE = re.compile("|".join(_BACKREF_PATTERNS), re.IGNORECASE)

# A first sentence that opens on a connective or a bare third-person pronoun
# reads as the middle of a conversation. Pronouns like "this"/"itu" are left
# out on purpose: they open plenty of good hooks, so penalising them would
# fight _HOOK_PATTERNS.
_DANGLING_OPENER = re.compile(
    r"^\W*(?:so|and|but|anyway|then|because|which|he|she|they"
    r"|jadi|dan|tapi|terus|nah|makanya|soalnya|dia|mereka)\b",
    re.IGNORECASE,
)


@dataclass
class Candidate:
    start: float
    end: float
    title: str
    reason: str
    score: float = 0.0
    # On-screen hook text from the model; empty for heuristic picks.
    hook: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


def _sentence_bounds(t: Transcript) -> list[tuple[float, float, str]]:
    """Group words into sentences: (start, end, text)."""
    out: list[tuple[float, float, str]] = []
    buf: list = []
    for seg in t.segments:
        for w in seg.words:
            buf.append(w)
            if _SENTENCE_END.search(w.text.strip()):
                text = " ".join(x.text.strip() for x in buf).strip()
                out.append((buf[0].start, buf[-1].end, text))
                buf = []
    if buf:
        text = " ".join(x.text.strip() for x in buf).strip()
        out.append((buf[0].start, buf[-1].end, text))
    return out


# Conversational speech runs 10-16 sentences a minute. An unpunctuated
# transcript had 0.3, and every pick then collapsed in _snap.
MIN_SENTENCES_PER_MINUTE = 2.0


def sentences_per_minute(t: Transcript) -> float:
    """Sentence edges per minute of speech - what snapping has to work with."""
    speech = sum(s.end - s.start for s in t.segments) / 60
    if speech <= 0:
        return 0.0
    return len(_sentence_bounds(t)) / speech


def _snap(sentences: list[tuple[float, float, str]], cand: Candidate,
          max_len: float) -> Candidate | None:
    """Move boundaries onto the nearest sentence edges and enforce length."""
    if not sentences:
        return None

    start = min(sentences, key=lambda s: abs(s[0] - cand.start))[0]
    usable = [s for s in sentences if s[0] >= start]
    if not usable:
        return None

    wanted = cand.duration
    end = start
    for s in usable:
        if s[1] - start > max_len:
            break
        end = s[1]
        if end - start >= wanted:
            break

    if end - start < 1.0:
        return None
    return Candidate(start=start, end=end, title=cand.title, reason=cand.reason,
                     score=cand.score, hook=cand.hook)


def _fit(cand: Candidate, cfg: Config) -> Candidate | None:
    if cand.duration < cfg.min_clip_seconds:
        return None
    if cand.duration > cfg.max_clip_seconds:
        cand = Candidate(cand.start, cand.start + cfg.max_clip_seconds,
                         cand.title, cand.reason, cand.score, cand.hook)
    return cand


def _overlaps(a: Candidate, b: Candidate, tolerance: float = 2.0) -> bool:
    return a.start < b.end - tolerance and b.start < a.end - tolerance


def _dedupe(cands: list[Candidate], limit: int) -> list[Candidate]:
    kept: list[Candidate] = []
    for c in sorted(cands, key=lambda x: x.score, reverse=True):
        if any(_overlaps(c, k) for k in kept):
            continue
        kept.append(c)
        if len(kept) >= limit:
            break
    return sorted(kept, key=lambda c: c.start)


def heuristic(t: Transcript, cfg: Config) -> list[Candidate]:
    """Offline selection: slide a window over sentences and score each span."""
    sentences = _sentence_bounds(t)
    if not sentences:
        return []

    target = (cfg.min_clip_seconds + cfg.max_clip_seconds) / 2
    cands: list[Candidate] = []

    for i, (s_start, _, _) in enumerate(sentences):
        end = s_start
        parts: list[str] = []
        for j in range(i, len(sentences)):
            if sentences[j][1] - s_start > cfg.max_clip_seconds:
                break
            end = sentences[j][1]
            parts.append(sentences[j][2])
            if end - s_start >= cfg.min_clip_seconds:
                text = " ".join(parts)
                words = len(text.split())
                if words < cfg.min_words_per_clip:
                    continue

                duration = end - s_start
                # Speech density: dead air reads as slow on short form.
                density = words / max(duration, 1e-6)
                hook = len(_HOOK_RE.findall(parts[0])) * 2.0
                hook += len(_HOOK_RE.findall(text)) * 0.5
                # Prefer durations near the middle of the allowed band.
                length_fit = 1.0 - abs(duration - target) / max(target, 1e-6)
                closure = 1.0 if _SENTENCE_END.search(text.strip()) else 0.0

                # Cost of depending on context the clip leaves behind. A
                # dangling opener is weighted below a back-reference only
                # because it is the cheaper of the two to be wrong about.
                backrefs = len(_BACKREF_RE.findall(text))
                dangling = bool(_DANGLING_OPENER.search(parts[0]))
                incoherence = backrefs * 2.0 + (1.5 if dangling else 0.0)

                score = hook + density * 0.4 + length_fit * 1.5 + closure - incoherence
                flaws = []
                if backrefs:
                    flaws.append(f"{backrefs} back-reference")
                if dangling:
                    flaws.append("dangling opener")
                reason = "heuristic: hook words, speech density, clean closure"
                if flaws:
                    reason += "; penalised for " + " and ".join(flaws)
                cands.append(Candidate(
                    start=s_start, end=end,
                    title=" ".join(text.split()[:9]),
                    reason=reason,
                    score=score,
                ))
                break

    return _dedupe(cands, cfg.target_clips)


def _transcript_for_prompt(t: Transcript, max_chars: int = 60_000) -> str:
    lines = [f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in t.segments]
    text = "\n".join(lines)
    return text[:max_chars]


def gemini(t: Transcript, cfg: Config) -> list[Candidate]:
    """Ask Gemini to pick moments. Raises on any failure; caller falls back."""
    from . import gemini as gemini_api

    # A campaign brief usually constrains *what* a clip may be about, not just
    # how good it is, so the strongest moment in a podcast can still be
    # unusable. Feed that constraint to the model instead of discovering it at
    # review time.
    campaign = str(cfg.campaign.get("name", "")).strip()
    focus = cfg.campaign_focus
    avoid = cfg.campaign_avoid

    brief_parts: list[str] = []
    if campaign or focus:
        subject = focus or campaign
        brief_parts.append(
            f'These clips are for the "{campaign or subject}" campaign, and the '
            f"brief is strict about subject matter: every clip MUST be about "
            f"{subject}. A moment that is compelling but unrelated to {subject} "
            f"will be rejected and earns nothing, so do not pick it no matter "
            f"how strong it is. Prefer moments where {subject} is named, shown, "
            f"explained, or clearly the topic being discussed."
        )
    if avoid:
        # Prohibitions are not weak preferences: a forbidden moment is worse than
        # no moment.
        forbidden = "\n".join(f"  - {item}" for item in avoid)
        brief_parts.append(
            "The brief also FORBIDS certain subject matter. Reject any moment "
            "that touches on:\n" + forbidden + "\n"
            "This overrides everything else. If a moment is excellent but "
            "touches a forbidden subject, leave it out and pick a weaker one. "
            "Returning fewer clips is correct; returning a forbidden clip is not."
        )
    if cfg.campaign_angle:
        brief_parts.append(
            "Among moments that satisfy the brief, strongly prefer this angle - "
            "it is what clips on this campaign that broke out were about: "
            f"{cfg.campaign_angle}. Never stretch a moment to fit it."
        )
    brief = ("\n\n".join(brief_parts) + "\n") if brief_parts else ""

    requirements = [
        f"be between {cfg.min_clip_seconds:.0f} and {cfg.max_clip_seconds:.0f} seconds long",
        "be self-contained and understandable with zero outside context",
        "open on a hook in the first 3 seconds (a claim, question, or tension)",
        "end on a resolution or punchline, never mid-thought",
        "not overlap any other pick",
    ]
    if campaign or focus:
        requirements.append(f"be genuinely about {focus or campaign}")
    if avoid:
        requirements.append("touch none of the forbidden subjects listed above")
    bullets = "\n".join(f"- {r}" for r in requirements)

    # Some briefs list the hooks the brand wants. Their register is part of the
    # brief.
    examples = [str(x).strip() for x in cfg.campaign.get("hook_examples", []) or []
                if str(x).strip()]
    hook_style = ""
    if examples:
        hook_style = ("\nThe brand's own example hooks - match their tone and "
                      "energy, but write each hook from what is said in that clip:\n"
                      + "\n".join(f"  - {e}" for e in examples) + "\n")

    prompt = f"""You are selecting moments from a long video to cut into vertical short-form clips.
{brief}
Transcript with timestamps in seconds:
{_transcript_for_prompt(t)}

Pick up to {cfg.target_clips} of the strongest moments. Each must:
{bullets}

For each pick also write a "hook": the on-screen text shown over the first 3
seconds, at most 60 characters, that makes a scroller stop. It must be true to
what is actually said in the clip - no invented claims, no attacking or
mocking anyone. Write "title" and "hook" in the same language as the transcript.
{hook_style}
Return ONLY a JSON array, no prose:
[{{"start": 12.4, "end": 51.0, "title": "short punchy title", "hook": "on-screen hook text", "reason": "why this works as a short"}}]
"""

    # A binding brief leaves no legal fallback, so this call is the whole run:
    # give up on it and the ingest and transcription already paid for are lost.
    text = gemini_api.generate_json(
        prompt, cfg, temperature=0.4, label="gemini selection",
        attempts=(gemini_api.PATIENT_ATTEMPTS if cfg.brief_is_binding else None),
    )

    data = json.loads(text)
    out: list[Candidate] = []
    for i, item in enumerate(data):
        out.append(Candidate(
            start=float(item["start"]),
            end=float(item["end"]),
            title=str(item.get("title", f"clip {i + 1}"))[:80],
            reason=str(item.get("reason", ""))[:300],
            score=float(len(data) - i),  # preserve model ordering
            hook=str(item.get("hook", "") or "").strip()[:80],
        ))
    return out


def choose(t: Transcript, cfg: Config) -> list[Candidate]:
    """Select clip candidates, preferring Gemini and falling back cleanly.

    The fallback is only clean when the brief does not constrain subject matter.
    The heuristic scores hooks and speech density; it has no idea what the
    campaign is about and no idea what it forbids. When ``[campaign].focus`` or
    ``[campaign].avoid`` is set, letting it take over produces clips that look
    fine and cannot be used - three 503s in a row, a silent drop to the
    heuristic, and a whole job that never knew what the brief required.
    """
    binding = cfg.brief_is_binding

    raw: list[Candidate] = []
    if cfg.gemini_available:
        try:
            raw = gemini(t, cfg)
            print(f"  selection: gemini returned {len(raw)} candidates")
        except Exception as exc:  # noqa: BLE001 - classified right here
            if binding:
                raise BriefViolation(
                    f"selection needs the model because the campaign brief "
                    f"constrains subject matter, and it failed "
                    f"({type(exc).__name__}: {exc}).\n"
                    f"The offline heuristic cannot read a brief, so falling "
                    f"back to it would produce clips that break it.\n"
                    f"Retry later, or clear [campaign].focus/avoid in "
                    f"config.toml if you are deliberately rendering a test."
                ) from exc
            print(f"  ! gemini selection failed ({type(exc).__name__}: {exc}); using heuristic")
            raw = []
    elif binding:
        reason = (
            f"no {cfg.gemini_api_key_env} in the environment"
            if cfg.use_gemini else "gemini is disabled (--no-gemini or use_gemini=false)"
        )
        raise BriefViolation(
            f"the campaign brief constrains subject matter but {reason}.\n"
            f"Only the model pass can honour a brief; the heuristic cannot.\n"
            f"Set the key, or clear [campaign].focus/avoid to render a test."
        )
    elif cfg.use_gemini:
        print(f"  selection: no {cfg.gemini_api_key_env} set, using heuristic")

    if not raw:
        return heuristic(t, cfg)

    sentences = _sentence_bounds(t)
    snapped = [
        c for c in (_snap(sentences, c, cfg.max_clip_seconds) for c in raw)
        if c is not None
    ]
    fitted = [c for c in (_fit(c, cfg) for c in snapped) if c is not None]
    result = _dedupe(fitted, cfg.target_clips)

    if not result:
        if binding:
            raise BriefViolation(
                "the model's picks did not survive snapping to sentence "
                "boundaries and length limits, leaving nothing to render.\n"
                "Falling back to the heuristic would ignore the brief, so this "
                "stops instead. Try widening min/max_clip_seconds."
            )
        print("  ! gemini picks did not survive snapping; using heuristic")
        return heuristic(t, cfg)
    return result
