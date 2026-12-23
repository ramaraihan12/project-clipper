"""Orchestrate: source -> transcript -> clip picks -> rendered verticals."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import edit, hooks, ingest, reframe, render, select, sources, subtitles, transcribe
from .config import Config
from .errors import BriefViolation
from .transcribe import Transcript


@dataclass
class ClipResult:
    index: int
    path: str
    start: float
    end: float
    # Seconds of the rendered file. Differs from end - start once a cold open
    # is added or pauses are cut.
    duration: float
    title: str
    reason: str
    transcript: str
    word_count: int
    framing: str
    hook: str = ""
    # The line the model picked as a teaser, and where it landed in the source
    # (None when no line qualified). Kept so a review can check the teaser is
    # really something the clip says.
    cold_open: str = ""
    cold_open_span: list | None = None
    # Output second of the flash between teaser and clip.
    flash_at: float | None = None
    # Source spans actually shown, teaser first. None = one untouched span.
    pieces: list | None = None


def render_clip(video: Path, src_w: int, src_h: int, transcript: Transcript,
                start: float, end: float, out_path: Path, cfg: Config,
                hook: str = "", cold_open: str = "") -> tuple[reframe.ReframePlan, edit.Cut]:
    """Cut, frame, subtitle and encode one clip. Shared by run and rerender.

    With no cold open and no pauses to cut this is the original single-span
    render. Otherwise the pieces go into an intermediate file first and the
    rest of the chain runs on that, as if it were a short source.
    """
    words = transcript.words_between(start, end)

    teaser = None
    if cfg.cold_open and cold_open:
        teaser = edit.cold_open_piece(words, cold_open, start)
        if teaser is None:
            print(f"      · cold open not usable ({cold_open[:60]!r}); clip opens as is")

    silences = (edit.detect_silences(video, start, end, cfg)
                if cfg.jump_cut_seconds > 0 else [])
    cut = edit.Cut(
        teaser=edit.tighten(teaser, silences) if teaser else [],
        body=edit.tighten(edit.Piece(start, end), silences),
    )
    # In split framing the lower half is a face, not chrome.
    def margin(plan: reframe.ReframePlan) -> int | None:
        return cfg.subtitle_margin_v_split if plan.mode == "split" else None

    sub_path = cfg.work_dir / f"{out_path.stem}.ass"

    if cut.is_plain:
        framing = reframe.plan(video, start, end, cfg)
        sub_file = None
        if cfg.burn_subtitles and words:
            sub_file = subtitles.build(words, start, end, cfg, sub_path,
                                       margin_v=margin(framing), hook=hook)
        render.render(video, start, end, out_path, src_w, src_h, framing, cfg, sub_file)
        return framing, edit.Cut(body=[edit.Piece(start, end)])

    fps = edit.probe_fps(video)
    cut = edit.snap(cut, fps)
    cut_file = cfg.work_dir / f"{out_path.stem}.cut.mkv"
    try:
        edit.cut_to_file(video, cut, cut_file, cfg, fps)
        length = cut.duration
        framing = reframe.plan(cut_file, 0.0, length, cfg)
        sub_file = None
        if cfg.burn_subtitles and words:
            sub_file = subtitles.build(edit.remap(words, cut), 0.0, length, cfg,
                                       sub_path, margin_v=margin(framing), hook=hook,
                                       hook_seconds=cut.flash_at)
        render.render(cut_file, 0.0, length, out_path, src_w, src_h, framing, cfg,
                      sub_file, flash_at=cut.flash_at)
    finally:
        cut_file.unlink(missing_ok=True)
    return framing, cut


def describe_cut(cut: edit.Cut) -> dict:
    """Manifest fields for a rendered cut."""
    teaser = cut.teaser
    return {
        "duration": round(cut.duration, 2),
        "cold_open_span": ([round(teaser[0].start, 2), round(teaser[-1].end, 2)]
                           if teaser else None),
        "flash_at": round(cut.flash_at, 2) if cut.flash_at else None,
        "pieces": (None if cut.is_plain else
                   [[round(p.start, 3), round(p.end, 3)] for p in cut.pieces]),
    }


def _slug(text: str, limit: int = 48) -> str:
    keep = [c if c.isalnum() or c in " -_" else " " for c in text]
    words = "".join(keep).split()
    out = "-".join(words).lower()[:limit].strip("-")
    return out or "clip"


def _check_source_allowed(source: str, source_url: str | None,
                          cfg: Config) -> None:
    """Enforce a brief that names the only sources it accepts.

    A file on disk says nothing about where it came from, so ``--source-url``
    declares which allowlist entry it is. The claim then lands in the manifest
    instead of being lost.
    """
    allowlist = cfg.campaign_allowed_sources
    if not allowlist:
        return

    if source_url and sources.matches(source_url, allowlist):
        print(f"      source ok: on the campaign allowlist "
              f"({len(allowlist)} entries)")
        return

    name = cfg.campaign.get("name") or "the campaign"
    raise BriefViolation(
        f"{name} only accepts the sources listed in its brief "
        f"({len(allowlist)} entries), and this one is not among them.\n"
        f"  file:      {source}\n"
        f"  declared:  {source_url or '(nothing)'}\n"
        f"Pass --source-url <brief link> to declare which entry the file is, or "
        f"clear [campaign].allowed_sources* in config.toml if this run is a "
        f"pipeline test rather than production."
    )


def _check_punctuation(transcript: Transcript, cfg: Config) -> None:
    """Stop before selection when the transcript has no sentence edges.

    Both selection paths cut on sentence boundaries. Without punctuation every
    pick collapses in snapping. Before this check, that was discovered only
    after 17 Gemini calls for a result that was never possible.
    """
    rate = select.sentences_per_minute(transcript)
    if rate >= select.MIN_SENTENCES_PER_MINUTE:
        return
    hint = ("set whisper_initial_prompt in config.toml to a short punctuated "
            "sentence in the source's language"
            if not cfg.whisper_initial_prompt else
            "whisper_initial_prompt is already set; try rewording it")
    raise RuntimeError(
        f"transcript has {rate:.1f} sentence ends per minute of speech (normal "
        f"speech: 10+), so no clip can be cut on a sentence edge. Whisper "
        f"dropped the punctuation; {hint}. Stopped before selection so no "
        f"Gemini quota is spent on it."
    )


def run(source: str, cfg: Config, job_name: str | None = None,
        source_url: str | None = None) -> list[ClipResult]:
    t_start = time.time()
    job = job_name or f"job-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = cfg.output_dir / job
    # Not created yet: a rejected job must leave nothing behind. An empty
    # output/<job> folder reads like a run that produced no clips, which is a
    # different and much less alarming thing than a run the brief refused.

    # Everything that can reject the job is checked before the GPU is touched.
    # Discovering a brief violation after transcription and eleven renders costs
    # minutes and hundreds of MB for clips nobody can use.
    watermark = cfg.watermark_file
    if watermark is not None and not watermark.exists():
        raise BriefViolation(
            f"config.toml sets watermark_path to {watermark}, which does not "
            f"exist. A brief that requires a visible watermark rejects every "
            f"clip without one, so this stops before rendering."
        )

    print(f"[1/6] ingest: {source}")
    video = ingest.local_video(source)
    if source_url:
        print(f"      declared origin: {source_url}")
    _check_source_allowed(source, source_url, cfg)
    # Every gate has passed; from here the job is real and may leave artefacts.
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = ingest.probe_duration(video)
    src_w, src_h = ingest.probe_dimensions(video)
    print(f"      {video.name} | {duration:.1f}s | {src_w}x{src_h}")

    print("[2/6] extract audio")
    audio = ingest.extract_audio(video, cfg)

    print(f"[3/6] transcribe ({cfg.whisper_model} on {cfg.whisper_device})")
    t0 = time.time()
    transcript = transcribe.run(audio, cfg)
    elapsed = time.time() - t0
    words = len(transcript.words)
    speed = duration / elapsed if elapsed else 0
    print(f"      {transcript.language} | {words} words | "
          f"{elapsed:.1f}s ({speed:.1f}x realtime)")
    transcript.to_json(cfg.work_dir / "transcript.json")

    if words == 0:
        print("      ! no speech detected; nothing to clip")
        return []
    _check_punctuation(transcript, cfg)

    print("[4/6] select clips")
    candidates = select.choose(transcript, cfg)
    print(f"      {len(candidates)} clips selected")
    if not candidates:
        return []

    teasers: dict[int, str] = {}
    if cfg.cold_open:
        picks = hooks.rewrite(
            [(i, transcript.text_between(c.start, c.end))
             for i, c in enumerate(candidates, start=1)], cfg)
        for i, cand in enumerate(candidates, start=1):
            pick = picks.get(i)
            if pick is None:
                continue
            if pick.hook:
                cand.hook = pick.hook
            teasers[i] = pick.cold_open

    print("[5/6] render")
    results: list[ClipResult] = []
    for i, cand in enumerate(candidates, start=1):
        name = f"{i:02d}-{_slug(cand.title)}"
        out_path = out_dir / f"{name}.mp4"

        t0 = time.time()
        try:
            framing, cut = render_clip(video, src_w, src_h, transcript,
                                       cand.start, cand.end, out_path, cfg,
                                       hook=cand.hook, cold_open=teasers.get(i, ""))
        except (render.RenderError, RuntimeError) as exc:
            print(f"      [{i:02d}] FAILED: {exc}")
            continue

        text = transcript.text_between(cand.start, cand.end)
        results.append(ClipResult(
            index=i,
            path=str(out_path),
            start=round(cand.start, 2),
            end=round(cand.end, 2),
            title=cand.title,
            reason=cand.reason,
            transcript=text,
            word_count=len(transcript.words_between(cand.start, cand.end)),
            framing=framing.label,
            hook=cand.hook,
            cold_open=teasers.get(i, ""),
            **describe_cut(cut),
        ))
        print(f"      [{i:02d}] {cut.duration:5.1f}s  {framing.label:<16} "
              f"{time.time() - t0:4.1f}s  {out_path.name}")

    manifest = out_dir / "manifest.json"
    manifest.write_text(
        json.dumps({
            "job": job,
            "source": source,
            # Set when the file was declared to be one of the brief's entries.
            # Keeping the claim makes it auditable later.
            "source_url_declared": source_url,
            "source_duration": round(duration, 2),
            "language": transcript.language,
            "campaign": cfg.campaign.get("name") or None,
            "campaign_focus": cfg.campaign_focus or None,
            "campaign_avoid": cfg.campaign_avoid or None,
            "selection": "gemini" if cfg.gemini_available else "heuristic",
            "reframe_mode": cfg.reframe_mode,
            "watermark": str(watermark) if watermark else None,
            "clips": [asdict(r) for r in results],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[6/6] cleanup")
    if cfg.cleanup_work:
        for pattern in ("audio.wav", "*.ass", "*.cut.mkv"):
            for f in cfg.work_dir.glob(pattern):
                f.unlink(missing_ok=True)

    total = time.time() - t_start
    size_mb = sum(Path(r.path).stat().st_size for r in results) / 1e6
    print(f"\nDone in {total:.1f}s -> {len(results)} clips, {size_mb:.1f} MB")
    print(f"Output:   {out_dir}")
    print(f"Manifest: {manifest}")
    return results


def disk_free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9
