"""Build ASS subtitles with per-word highlighting.

Whisper already returns a timestamp for every word, so the active word is
highlighted as it is spoken ("karaoke") instead of showing flat block subtitles.
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import Config
from .transcribe import Word

_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{font},{size},{primary},{primary},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{outline},2,2,80,80,{margin_v},1
Style: Hook,{font},{hook_size},&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,3,14,0,{hook_alignment},90,90,{hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ts(seconds: float) -> str:
    """ASS timestamp: H:MM:SS.cc"""
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _glue_fragments(words: list[Word]) -> list[Word]:
    """Rejoin the pieces Whisper splits off a word: "250" ",000", "99" "%".

    Whisper starts every new word with a space; a token without one continues
    the previous word. Shown as separate words they burned in as "250 ,000".
    All 52 such tokens in one 11k-word transcript were fragments like these,
    never a word in their own right.
    """
    out: list[Word] = []
    for w in words:
        if out and w.text and not w.text[0].isspace():
            prev = out[-1]
            out[-1] = Word(start=prev.start, end=w.end, text=prev.text + w.text)
        else:
            out.append(w)
    return out


def _group(words: list[Word], max_chars: int,
           breaks: tuple[float, ...] = ()) -> list[list[Word]]:
    """Split words into display lines that fit ``max_chars``.

    A line also ends at every time in ``breaks``: the cold open's last word and
    the clip's first word are seconds apart in the source, so one caption line
    must not carry across the flash.
    """
    lines: list[list[Word]] = []
    current: list[Word] = []
    length = 0
    for w in words:
        token = w.text.strip()
        if not token:
            continue
        addition = len(token) + (1 if current else 0)
        crosses = current and any(current[-1].start < b <= w.start for b in breaks)
        if current and (crosses or length + addition > max_chars):
            lines.append(current)
            current, length = [w], len(token)
        else:
            current.append(w)
            length += addition
    if current:
        lines.append(current)
    return lines


def _wrap(text: str, max_chars: int) -> list[str]:
    """Break a hook into lines of at most ``max_chars``, on word boundaries.

    Highlight markers (``*``) take no space on screen, so they are not counted.
    """
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if current and len(candidate.replace("*", "")) > max_chars:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


# The hook box is black on white; highlighted words go red. ASS colours are
# &HAABBGGRR.
_HOOK_HIGHLIGHT = "&H000000FF&"
_MARKED = re.compile(r"\*([^*]+)\*")


def _highlight(escaped: str) -> str:
    """Turn ``*words*`` into red text; drop any marker left unpaired."""
    out = _MARKED.sub(lambda m: f"{{\\c{_HOOK_HIGHLIGHT}}}{m[1]}{{\\r}}", escaped)
    return out.replace("*", "")


def build(words: list[Word], clip_start: float, clip_end: float,
          cfg: Config, path: Path, margin_v: int | None = None,
          hook: str = "", hook_seconds: float | None = None) -> Path:
    """Write an ASS file whose timings are relative to the clip start.

    ``margin_v`` overrides the configured bottom margin. Split framing needs it:
    the bottom half of the frame is a second speaker's face, not chrome, so the
    usual margin would park the captions across it.

    ``hook`` is drawn as a boxed line at the top for the first
    ``cfg.hook_overlay_seconds``; nothing is drawn while that is 0. Words
    wrapped in ``*`` are drawn red. ``hook_seconds`` overrides the duration -
    a cold open keeps the box up until the flash, however long the teaser is.
    """
    lines = _group(_glue_fragments(words), cfg.subtitle_max_chars,
                   breaks=(hook_seconds,) if hook_seconds is not None else ())

    events: list[str] = []

    hook_text = " ".join(hook.split())
    if cfg.hook_uppercase:
        # Before escaping and tagging: \N and \c are case-sensitive.
        hook_text = hook_text.upper()
    clip_len = clip_end - clip_start
    if hook_text and cfg.hook_overlay_seconds > 0 and clip_len > 0:
        shown = cfg.hook_overlay_seconds if hook_seconds is None else hook_seconds
        shown = max(shown, cfg.hook_min_seconds)
        hook_end = min(shown, clip_len)
        wrapped = _highlight(
            "\\N".join(_escape(l) for l in _wrap(hook_text, cfg.hook_max_chars)))
        # Layer 1 so the box sits above the karaoke line if they ever meet.
        events.append(f"Dialogue: 1,{_ts(0.0)},{_ts(hook_end)},Hook,,0,0,0,,{wrapped}")

    for line in lines:
        line_start = max(0.0, line[0].start - clip_start)
        line_end = min(clip_end - clip_start, line[-1].end - clip_start)
        if line_end <= line_start:
            continue

        # One event per word: the active word is recoloured, the rest of the
        # line stays visible so the viewer keeps the full context.
        for idx, active in enumerate(line):
            w_start = max(line_start, active.start - clip_start)
            w_end = min(line_end, active.end - clip_start)
            if idx == len(line) - 1:
                w_end = line_end
            if w_end <= w_start:
                continue

            parts = []
            for j, w in enumerate(line):
                token = _escape(w.text.strip())
                if j == idx:
                    parts.append(f"{{\\c{cfg.subtitle_highlight}}}{token}{{\\c{cfg.subtitle_primary}}}")
                else:
                    parts.append(token)
            text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{_ts(w_start)},{_ts(w_end)},Main,,0,0,0,,{text}"
            )

    header = _HEADER.format(
        w=cfg.width,
        h=cfg.height,
        font=cfg.subtitle_font,
        size=cfg.subtitle_font_size,
        primary=cfg.subtitle_primary,
        outline=cfg.subtitle_outline,
        margin_v=cfg.subtitle_margin_v if margin_v is None else margin_v,
        hook_size=cfg.hook_font_size,
        hook_margin_v=cfg.hook_margin_v,
        hook_alignment=cfg.hook_alignment,
    )
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return path
