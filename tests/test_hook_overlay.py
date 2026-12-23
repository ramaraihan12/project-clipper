"""On-screen hook: a boxed line over the opening seconds of a clip.

The hook is written by the selection model, so it has to survive every step
between Gemini's JSON and the burned-in ASS.
"""

import json

from clipper import select
from clipper.config import Config
from clipper.subtitles import build
from clipper.transcribe import Segment, Transcript, Word


def _words():
    return [Word(start=0.2 + i * 0.4, end=0.5 + i * 0.4, text=f" word{i}") for i in range(10)]


def _hook_events(ass: str) -> list[str]:
    return [l for l in ass.splitlines() if l.startswith("Dialogue:") and ",Hook," in l]


def test_hook_is_burned_over_the_opening_seconds(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0)
    ass = build(_words(), 0.0, 4.0, cfg, tmp_path / "c.ass",
                hook="NO TIME TO COOK? WATCH THIS FIRST!").read_text(encoding="utf-8")
    assert "Style: Hook," in ass
    events = _hook_events(ass)
    assert len(events) == 1
    assert events[0].startswith("Dialogue: 1,0:00:00.00,0:00:03.00,Hook,")
    assert "NO TIME TO COOK?" in events[0]


def test_hook_never_outlasts_the_clip(tmp_path):
    cfg = Config(hook_overlay_seconds=5.0)
    ass = build(_words(), 10.0, 12.5, cfg, tmp_path / "c.ass",
                hook="Short").read_text(encoding="utf-8")
    assert ",0:00:00.00,0:00:02.50,Hook," in _hook_events(ass)[0]


def test_hook_is_off_by_default(tmp_path):
    # An unrequested text box is a change nobody reviewed.
    ass = build(_words(), 0.0, 4.0, Config(), tmp_path / "c.ass",
                hook="Anything").read_text(encoding="utf-8")
    assert _hook_events(ass) == []


def test_empty_hook_draws_nothing(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0)
    ass = build(_words(), 0.0, 4.0, cfg, tmp_path / "c.ass", hook="  ").read_text(encoding="utf-8")
    assert _hook_events(ass) == []


def test_long_hook_wraps_instead_of_running_off_screen(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0, hook_max_chars=20)
    hook = "This oven bakes 20 loaves an hour and never burns one"
    ass = build(_words(), 0.0, 4.0, cfg, tmp_path / "c.ass", hook=hook).read_text(encoding="utf-8")
    text = _hook_events(ass)[0].split(",Hook,,0,0,0,,", 1)[1]
    lines = text.split("\\N")
    assert len(lines) > 1
    assert all(len(l) <= 20 for l in lines)
    assert " ".join(lines) == hook


def test_hook_braces_cannot_inject_override_tags(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0)
    ass = build(_words(), 0.0, 4.0, cfg, tmp_path / "c.ass",
                hook="{\\pos(0,0)}bread").read_text(encoding="utf-8")
    assert "{\\pos" not in _hook_events(ass)[0]


def _transcript() -> Transcript:
    words = []
    t = 0.0
    for i in range(120):
        text = f" word{i}." if i % 8 == 7 else f" word{i}"
        words.append(Word(start=t, end=t + 0.4, text=text))
        t += 0.5
    seg = Segment(start=0.0, end=t, text=" ".join(w.text.strip() for w in words), words=words)
    return Transcript(language="en", duration=t, segments=[seg])


def test_gemini_hook_survives_selection(monkeypatch):
    from clipper import gemini as gemini_api

    reply = [{"start": 0.0, "end": 40.0, "title": "Title", "reason": "r",
              "hook": "NO TIME TO COOK? WATCH THIS FIRST!"}]
    monkeypatch.setattr(gemini_api, "generate_json",
                        lambda *a, **k: json.dumps(reply))
    cfg = Config(min_clip_seconds=20, max_clip_seconds=45,
                 campaign={"name": "Example Bakery", "focus": "bread"})
    monkeypatch.setenv(cfg.gemini_api_key_env, "test")
    picks = select.choose(_transcript(), cfg)
    assert picks and picks[0].hook == "NO TIME TO COOK? WATCH THIS FIRST!"


def test_prompt_asks_for_hook_in_the_transcript_language(monkeypatch):
    from clipper import gemini as gemini_api

    seen = {}

    def fake(prompt, *a, **k):
        seen["prompt"] = prompt
        return "[]"

    monkeypatch.setattr(gemini_api, "generate_json", fake)
    select.gemini(_transcript(), Config())
    assert '"hook"' in seen["prompt"]
    assert "same language as the transcript" in seen["prompt"]


def test_brief_hook_examples_reach_the_prompt(monkeypatch):
    # Some briefs list the hooks the brand wants. The model should imitate their
    # register, not invent one.
    from clipper import gemini as gemini_api

    seen = {}

    def fake(prompt, *a, **k):
        seen["prompt"] = prompt
        return "[]"

    monkeypatch.setattr(gemini_api, "generate_json", fake)
    cfg = Config(campaign={"hook_examples": ["YOUR BREAD IS LYING TO YOU"]})
    select.gemini(_transcript(), cfg)
    assert "YOUR BREAD IS LYING TO YOU" in seen["prompt"]


# --- hook box placement and duration --------------------------------------


def _hook_style(ass: str) -> list[str]:
    line = next(l for l in ass.splitlines() if l.startswith("Style: Hook,"))
    return line.split(",")


def test_hook_min_seconds_keeps_the_box_up_past_an_early_flash(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0, hook_min_seconds=5.0)
    ass = build(_words(), 0.0, 10.0, cfg, tmp_path / "c.ass",
                hook="H", hook_seconds=2.4).read_text(encoding="utf-8")
    assert ",0:00:00.00,0:00:05.00,Hook," in _hook_events(ass)[0]


def test_hook_min_seconds_never_shortens_a_long_cold_open(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0, hook_min_seconds=5.0)
    ass = build(_words(), 0.0, 10.0, cfg, tmp_path / "c.ass",
                hook="H", hook_seconds=6.2).read_text(encoding="utf-8")
    assert ",0:00:00.00,0:00:06.20,Hook," in _hook_events(ass)[0]


def test_hook_min_seconds_still_never_outlasts_the_clip(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0, hook_min_seconds=5.0)
    ass = build(_words(), 0.0, 4.0, cfg, tmp_path / "c.ass",
                hook="H").read_text(encoding="utf-8")
    assert ",0:00:00.00,0:00:04.00,Hook," in _hook_events(ass)[0]


def test_hook_uppercase_keeps_the_red_marks(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0, hook_uppercase=True)
    ass = build(_words(), 0.0, 4.0, cfg, tmp_path / "c.ass",
                hook="Read this!! Your starter *may be dead*").read_text(encoding="utf-8")
    text = _hook_events(ass)[0].split(",Hook,,0,0,0,,", 1)[1]
    assert "READ THIS!!" in text
    assert "MAY BE DEAD{\\r}" in text
    assert "*" not in text and "read" not in text


def test_hook_uppercase_does_not_touch_override_tags(tmp_path):
    # \N line breaks and \c colour tags are case-sensitive in ASS.
    cfg = Config(hook_overlay_seconds=3.0, hook_uppercase=True, hook_max_chars=12)
    ass = build(_words(), 0.0, 4.0, cfg, tmp_path / "c.ass",
                hook="one two three *four* five six").read_text(encoding="utf-8")
    text = _hook_events(ass)[0].split(",Hook,,0,0,0,,", 1)[1]
    assert "\\N" in text and "\\n" not in text
    assert "{\\c&H000000FF&}FOUR{\\r}" in text


def test_hook_alignment_and_margin_reach_the_style(tmp_path):
    cfg = Config(hook_overlay_seconds=3.0, hook_alignment=2, hook_margin_v=560)
    ass = build(_words(), 0.0, 4.0, cfg, tmp_path / "c.ass",
                hook="H").read_text(encoding="utf-8")
    style = _hook_style(ass)
    # Format: ..., Alignment, MarginL, MarginR, MarginV, Encoding
    assert style[-5] == "2"
    assert style[-2] == "560"


def test_hook_defaults_are_unchanged(tmp_path):
    # The default box: top-centre, no forced case, no minimum.
    ass = build(_words(), 0.0, 10.0, Config(hook_overlay_seconds=3.0), tmp_path / "c.ass",
                hook="Hello *world*", hook_seconds=2.4).read_text(encoding="utf-8")
    assert _hook_style(ass)[-5] == "8"
    event = _hook_events(ass)[0]
    assert ",0:00:00.00,0:00:02.40,Hook," in event
    assert "Hello" in event


# --- campaign angle -------------------------------------------------------


def test_campaign_angle_reaches_the_selection_prompt(monkeypatch):
    from clipper import gemini as gemini_api

    seen = {}

    def fake(prompt, *a, **k):
        seen["prompt"] = prompt
        return "[]"

    monkeypatch.setattr(gemini_api, "generate_json", fake)
    cfg = Config(campaign={"focus": "bread", "angle": "why home baking is cheaper"})
    select.gemini(_transcript(), cfg)
    assert "why home baking is cheaper" in seen["prompt"]


def test_campaign_angle_reaches_the_hook_prompt():
    from clipper import hooks

    cfg = Config(campaign={"focus": "bread", "angle": "why home baking is cheaper"})
    assert "why home baking is cheaper" in hooks._prompt([(1, "text")], cfg)


def test_no_angle_leaves_the_prompts_alone(monkeypatch):
    from clipper import gemini as gemini_api, hooks

    seen = {}
    monkeypatch.setattr(gemini_api, "generate_json",
                        lambda prompt, *a, **k: seen.setdefault("p", prompt) and "[]")
    select.gemini(_transcript(), Config(campaign={"focus": "bread"}))
    assert "angle" not in seen["p"].lower()
    assert "angle" not in hooks._prompt([(1, "text")], Config(campaign={"focus": "bread"})).lower()
