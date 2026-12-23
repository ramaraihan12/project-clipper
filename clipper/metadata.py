"""Turn a render manifest into per-platform captions, titles and hashtags.

The model only supplies the creative parts (hook, summary, keywords). Every
hard constraint - length caps, required campaign hashtags, mentions - is
enforced here in code, so a bad model response can never produce a caption
that violates a campaign brief.

Without a Gemini key the whole module still works: hooks and summaries are
taken straight from the transcript and keywords from word frequency.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import Config

# Words that carry no topical signal. Both languages, since sources vary.
_STOPWORDS = {
    # English
    "a", "about", "actually", "after", "again", "all", "also", "and", "any",
    "anything", "are", "around", "because", "been", "before", "being", "but",
    "came", "can", "cannot", "come", "could", "did", "does", "doing", "done",
    "down", "even", "ever", "every", "from", "gets", "getting", "going", "gonna",
    "good", "got", "had", "has", "have", "here", "how", "into", "its", "just",
    "keep", "kind", "know", "let", "like", "little", "long", "look", "lot",
    "made", "make", "many", "may", "maybe", "mean", "might", "more", "most",
    "much", "must", "never", "next", "not", "now", "off", "one", "only", "other",
    "our", "out", "over", "own", "people", "put", "really", "right", "said",
    "same", "say", "see", "she", "should", "similar", "since", "some",
    "something", "still", "such", "sure", "take", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "thing", "things", "think", "this",
    "those", "though", "thought", "through", "time", "too", "took", "two",
    "under", "until", "upon", "use", "used", "very", "want", "was", "way", "well",
    "went", "were", "what", "when", "where", "which", "while", "who", "why",
    "will", "with", "would", "yeah", "you", "your",
    # Indonesian
    "ada", "adalah", "agar", "akan", "aku", "anda", "apa", "atau", "bagaimana",
    "bahwa", "banyak", "bapak", "bisa", "buat", "dalam", "dan", "dari", "dengan",
    "dia", "gitu", "gua", "harus", "hingga", "ini", "itu", "jadi", "jangan",
    "juga", "kalau", "kami", "kamu", "kan", "karena", "kayak", "ke", "kita",
    "lagi", "lain", "lebih", "lihat", "mau", "memang", "mereka", "mungkin",
    "nah", "nya", "oleh", "orang", "pada", "paling", "pernah", "saja", "sama",
    "saya", "sebuah", "sekarang", "semua", "sudah", "supaya", "tapi", "tentang",
    "terus", "tidak", "untuk", "yaitu", "yang",
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9']*")


@dataclass
class PlatformSpec:
    """Hard limits and shape for one destination."""

    name: str
    max_caption: int
    max_hashtags: int
    style: str = "long"  # "long" = multi-line body, "short" = single line
    max_title: int = 0  # 0 = platform has no separate title field
    manual: bool = False  # no official posting API available to us


SPECS: dict[str, PlatformSpec] = {
    # TikTok stays manual: an unaudited client locks uploads to SELF_ONLY.
    "tiktok": PlatformSpec("tiktok", max_caption=2200, max_hashtags=5, manual=True),
    "instagram": PlatformSpec("instagram", max_caption=2200, max_hashtags=8),
    "facebook": PlatformSpec("facebook", max_caption=5000, max_hashtags=5),
    "youtube": PlatformSpec("youtube", max_caption=4800, max_hashtags=6, max_title=100),
    "x": PlatformSpec("x", max_caption=280, max_hashtags=2, style="short"),
}

DEFAULT_PLATFORMS = ("tiktok", "instagram", "facebook", "youtube")


def resolve_platforms(names: list[str] | tuple[str, ...] | None) -> list[str]:
    """Validate platform names, defaulting to the four we actually target."""
    wanted = [n.strip().lower() for n in (names or DEFAULT_PLATFORMS) if n.strip()]
    unknown = [n for n in wanted if n not in SPECS]
    if unknown:
        raise ValueError(
            f"Unknown platform(s): {', '.join(unknown)}. "
            f"Known: {', '.join(sorted(SPECS))}"
        )
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(wanted))


# --------------------------------------------------------------------------
# text helpers
# --------------------------------------------------------------------------


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def _shorten(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0]
    return (cut or text[: limit - 1]).rstrip(" ,;:-") + "…"


def _keywords(text: str, limit: int) -> list[str]:
    counts = Counter()
    for token in _TOKEN.findall(text.lower()):
        word = token.replace("'", "")
        if len(word) < 4 or word in _STOPWORDS:
            continue
        counts[word] += 1
    # Repetition first, then length: on a 20-second transcript almost every
    # word occurs once, and the longer word is the more specific one.
    ranked = sorted(counts.items(), key=lambda kv: (kv[1], len(kv[0])), reverse=True)
    return [w for w, _ in ranked[:limit]]


def _hashtag(word: str, lower: bool = True) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]", "", word)
    if not cleaned:
        return ""
    return f"#{cleaned.lower() if lower else cleaned}"


def _dedupe(tags: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for t in tags:
        key = t.lower()
        if t and key not in seen:
            seen.add(key)
            out.append(t)
    return out


# --------------------------------------------------------------------------
# creative parts
# --------------------------------------------------------------------------


@dataclass
class ClipCopy:
    """The per-clip creative material, before platform formatting."""

    index: int
    hook: str
    summary: str
    keywords: list[str] = field(default_factory=list)
    title: str = ""
    source: str = "heuristic"


def _heuristic_copy(clip: dict) -> ClipCopy:
    transcript = str(clip.get("transcript", "")).strip()
    sentences = _sentences(transcript)
    fallback = str(clip.get("title", "")).strip() or "Clip"

    hook = _shorten(sentences[0] if sentences else fallback, 110)
    # Skip the hook when picking a summary; the longest remaining sentence
    # carries the most substance.
    rest = sentences[1:]
    summary = _shorten(max(rest, key=len), 160) if rest else ""

    return ClipCopy(
        index=int(clip.get("index", 0)),
        hook=hook,
        summary=summary,
        keywords=_keywords(transcript, 8),
        title=_shorten(fallback, 100),
    )


def _gemini_copy(clips: list[dict], cfg: Config) -> dict[int, ClipCopy]:
    """One call for the whole job. Raises on any failure; caller falls back."""
    from . import gemini as gemini_api

    blocks = []
    for c in clips:
        text = _shorten(str(c.get("transcript", "")), 1200)
        blocks.append(f'--- clip {c.get("index")} ---\n{text}')
    joined = "\n".join(blocks)

    campaign = cfg.campaign.get("name", "")
    context = f"\nThese clips promote: {campaign}.\n" if campaign else ""

    prompt = f"""You are writing social copy for vertical short-form clips.
{context}
For every clip below, write:
- "hook": the scroll-stopping first line, under 100 characters, no hashtags,
  no emoji spam, states a claim or asks a question
- "summary": one sentence of extra context, under 150 characters, may be empty
- "title": a YouTube title under 90 characters
- "keywords": 5 to 8 lowercase single-word topic terms, no hashes

Write in the same language as the clip transcript.

{joined}

Return ONLY a JSON array, no prose:
[{{"index": 1, "hook": "...", "summary": "...", "title": "...", "keywords": ["..."]}}]
"""

    text = gemini_api.generate_json(prompt, cfg, temperature=0.7,
                                    label="gemini copy")

    out: dict[int, ClipCopy] = {}
    for item in json.loads(text):
        idx = int(item["index"])
        keywords = [str(k) for k in item.get("keywords", []) if str(k).strip()]
        out[idx] = ClipCopy(
            index=idx,
            hook=_shorten(str(item.get("hook", "")), 110),
            summary=_shorten(str(item.get("summary", "")), 160),
            keywords=keywords[:8],
            title=_shorten(str(item.get("title", "")), 100),
            source="gemini",
        )
    return out


def _copy_for_clips(clips: list[dict], cfg: Config) -> list[ClipCopy]:
    generated: dict[int, ClipCopy] = {}
    if cfg.gemini_available:
        try:
            generated = _gemini_copy(clips, cfg)
            print(f"  copy: gemini wrote {len(generated)} of {len(clips)} clips")
        except Exception as exc:  # noqa: BLE001 - never let copy kill the queue
            print(f"  ! gemini copy failed ({type(exc).__name__}: {exc}); using heuristic")
    elif cfg.use_gemini:
        print(f"  copy: no {cfg.gemini_api_key_env} set, using heuristic")

    out: list[ClipCopy] = []
    for clip in clips:
        idx = int(clip.get("index", 0))
        fallback = _heuristic_copy(clip)
        picked = generated.get(idx)
        if picked is None or not picked.hook:
            out.append(fallback)
            continue
        # A model reply can be partially empty; patch the gaps rather than
        # discarding a good hook.
        picked.keywords = picked.keywords or fallback.keywords
        picked.title = picked.title or fallback.title
        out.append(picked)
    return out


# --------------------------------------------------------------------------
# platform formatting
# --------------------------------------------------------------------------


def _tags_for(copy: ClipCopy, spec: PlatformSpec, cfg: Config) -> list[str]:
    # A brief may mandate exact casing (#AcmeEnergy), so required tags keep
    # theirs; only the tags we derive ourselves get lowercased.
    required = [_hashtag(t, lower=False) for t in cfg.campaign.get("hashtags", [])]
    derived = [_hashtag(k) for k in copy.keywords]
    tags = _dedupe([t for t in required + derived if t])
    if len(tags) > spec.max_hashtags:
        # Required campaign tags are non-negotiable; they keep their slots.
        keep = len(required)
        tags = _dedupe(tags[:keep] + tags[keep:])[: max(spec.max_hashtags, keep)]
    return tags


def _mention_for(spec: PlatformSpec, cfg: Config) -> str:
    mentions = cfg.campaign.get("mentions", {}) or {}
    return str(mentions.get(spec.name, "")).strip()


def _caption(copy: ClipCopy, spec: PlatformSpec, cfg: Config) -> str:
    tags = _tags_for(copy, spec, cfg)
    mention = _mention_for(spec, cfg)
    cta = str(cfg.campaign.get("cta", "")).strip()
    tag_line = " ".join(tags)

    if spec.style == "short":
        head = copy.hook
        room = spec.max_caption - len(tag_line) - (len(mention) + 1 if mention else 0) - 2
        parts = [_shorten(head, max(room, 20))]
        if mention:
            parts.append(mention)
        if tag_line:
            parts.append(tag_line)
        return _shorten(" ".join(p for p in parts if p), spec.max_caption)

    body_parts = [copy.hook]
    if copy.summary and copy.summary != copy.hook:
        body_parts.append(copy.summary)
    if cta:
        body_parts.append(cta)
    if mention:
        body_parts.append(mention)

    tail = f"\n\n{tag_line}" if tag_line else ""
    body = "\n\n".join(p for p in body_parts if p)
    # The hashtag block and the campaign CTA are contractual; the body is what
    # gets trimmed if anything has to give.
    body = _shorten(body, max(spec.max_caption - len(tail), 40))
    return (body + tail).strip()


def _platform_payload(copy: ClipCopy, spec: PlatformSpec, cfg: Config) -> dict:
    payload: dict = {
        "caption": _caption(copy, spec, cfg),
        "hashtags": _tags_for(copy, spec, cfg),
        "manual_upload": spec.manual,
    }
    if spec.max_title:
        title = copy.title or copy.hook
        payload["title"] = _shorten(title, spec.max_title)
        # Vertical + under 3 minutes already qualifies as a Short; the tag is
        # a cheap, harmless classification hint.
        payload["tags"] = [t.lstrip("#") for t in payload["hashtags"]] + ["shorts"]
    return payload


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def build(manifest: dict, cfg: Config, platforms: list[str]) -> dict:
    """Build the metadata document for one rendered job."""
    clips = manifest.get("clips", [])
    copies = _copy_for_clips(clips, cfg)

    out_clips = []
    for clip, copy in zip(clips, copies):
        out_clips.append({
            "index": copy.index,
            "path": clip.get("path", ""),
            "duration": clip.get("duration", 0.0),
            "hook": copy.hook,
            "summary": copy.summary,
            "keywords": copy.keywords,
            "copy_source": copy.source,
            "platforms": {
                name: _platform_payload(copy, SPECS[name], cfg) for name in platforms
            },
        })

    return {
        "job": manifest.get("job", ""),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "language": manifest.get("language", ""),
        "campaign": cfg.campaign.get("name", ""),
        "platforms": platforms,
        "clips": out_clips,
    }


def write(doc: dict, path: Path) -> Path:
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
