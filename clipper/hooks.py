"""Second model pass: the on-screen hook and the cold-open line, per clip.

Selection writes a hook too, but it does so while reading a 60,000-character
transcript and choosing a dozen spans at once, and it shows in how flat those
hooks are. This pass sees only the finished clips, one short transcript each, so
the model spends its attention on the first three seconds.

One call for the whole job. Failure is survivable: the selection hook stays and
the clip renders without a cold open. Subject matter was already settled by
selection, so no brief rule depends on this call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .config import Config


@dataclass
class HookPick:
    hook: str
    cold_open: str  # a line copied from the clip, "" when none stands alone


def _prompt(clips: list[tuple[int, str]], cfg: Config) -> str:
    focus = cfg.campaign_focus
    avoid = cfg.campaign_avoid
    examples = [str(x).strip() for x in cfg.campaign.get("hook_examples", []) or []
                if str(x).strip()]

    context = f"\nThe clips are for a campaign about: {focus}.\n" if focus else ""
    if avoid:
        context += ("Nothing you write may touch:\n"
                    + "\n".join(f"  - {a}" for a in avoid) + "\n")
    if cfg.campaign_angle:
        context += ("Where the clip honestly supports it, frame the hook around "
                    f"this angle: {cfg.campaign_angle}.\n")
    style = ""
    if examples:
        style = ("\nThe brand's own example hooks - match their tone, energy and "
                 "casing, but every claim must come from that clip:\n"
                 + "\n".join(f"  - {e}" for e in examples) + "\n")

    blocks = "\n".join(f"--- clip {i} ---\n{text}" for i, text in clips)

    return f"""You are editing vertical short-form clips cut from a podcast.
Most viewers decide in the first 2 seconds whether to keep watching.
{context}{style}
For every clip below write two things.

"hook": the text box shown on screen while the video opens. At most 60
characters, in the same language as the transcript. It must create tension or
curiosity - a bold claim, a warning, or a question - and it must be true to
what is said in the clip: no invented numbers, no promises the clip does not
keep, no attacking or mocking anyone. Wrap the one to three most important
words in *asterisks*; they are drawn in red.

"cold_open": the single most striking sentence or phrase in the clip, copied
EXACTLY, word for word, from its transcript. It is played first as a teaser,
then the clip plays from its beginning, so it must:
  - make sense on its own, with no context
  - be about 5 to 14 words (2 to 5 seconds of speech)
  - NOT be the clip's first sentence
  - make the viewer want to hear the rest
Use "" when no line in the clip works on its own.

{blocks}

Return ONLY a JSON array, no prose:
[{{"index": 1, "hook": "...", "cold_open": "..."}}]
"""


def rewrite(clips: list[tuple[int, str]], cfg: Config) -> dict[int, HookPick]:
    """``write``, but a failure keeps the selection hooks instead of stopping."""
    if not cfg.gemini_available:
        print("  hooks: no model available; keeping selection hooks, no cold open")
        return {}
    try:
        picks = write(clips, cfg)
    except Exception as exc:  # noqa: BLE001 - the clips are still valid without it
        print(f"  ! gemini hooks failed ({type(exc).__name__}: {exc}); "
              f"keeping selection hooks, no cold open")
        return {}
    print(f"  hooks: gemini rewrote {len(picks)} of {len(clips)} clips")
    return picks


def write(clips: list[tuple[int, str]], cfg: Config) -> dict[int, HookPick]:
    """Hooks and cold-open lines keyed by clip index. Raises on any failure."""
    from . import gemini as gemini_api

    text = gemini_api.generate_json(_prompt(clips, cfg), cfg, temperature=0.6,
                                    label="gemini hooks")
    out: dict[int, HookPick] = {}
    for item in json.loads(text):
        try:
            idx = int(item["index"])
        except (KeyError, TypeError, ValueError):
            continue
        out[idx] = HookPick(
            hook=" ".join(str(item.get("hook", "") or "").split())[:80],
            cold_open=" ".join(str(item.get("cold_open", "") or "").split()),
        )
    return out
