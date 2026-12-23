"""Re-render clips of a finished job with the current framing code.

Selection and transcription are the expensive, non-deterministic parts of a
run; framing is neither. When only the framing was wrong, the right fix is to
keep the chosen segments and the transcript and redo only the render, not to
roll the dice on the model again.

    python rerender.py output/episode-12 --clips 2,4
    python rerender.py output/episode-12 --rehook

``--rehook`` spends one model call to rewrite the on-screen hooks and pick a
cold-open line per clip (config ``cold_open = true``), keeping the segments.
Hand edits to ``hook`` / ``cold_open`` in manifest.json are picked up by a
plain re-render, no model involved.

The previous files are moved to ``<job>/_prev/`` rather than overwritten, and
queue items keep pointing at the same path, so a clip already scheduled picks
up the new render automatically. Never re-render a clip that is already
posted and submitted: the file changes, the post does not.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from clipper import hooks, ingest
from clipper.config import Config
from clipper.pipeline import describe_cut, render_clip
from clipper.transcribe import Transcript


def main() -> int:
    p = argparse.ArgumentParser(prog="rerender.py", description=__doc__.splitlines()[0])
    p.add_argument("job", help="job folder, e.g. output/episode-12")
    p.add_argument("--clips", help="comma separated clip indexes (default: all)")
    p.add_argument("--rehook", action="store_true",
                   help="rewrite hooks and pick cold-open lines with one model call")
    p.add_argument("--config", help="path to a config.toml")
    args = p.parse_args()

    cfg = Config.load(Path(args.config) if args.config else None)
    job_dir = Path(args.job)
    manifest_path = job_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wanted = {int(x) for x in args.clips.split(",")} if args.clips else None
    clips = [c for c in manifest["clips"] if wanted is None or c["index"] in wanted]
    if not clips:
        print("no matching clips", file=sys.stderr)
        return 2

    video = ingest.local_video(manifest["source"])

    # The transcript in work/ belongs to whichever job ran last. Prove it is
    # this one before burning its words into subtitles.
    transcript = Transcript.from_json(cfg.work_dir / "transcript.json")
    for c in clips:
        n = len(transcript.words_between(c["start"], c["end"]))
        if n != c["word_count"]:
            print(f"work/transcript.json does not match {manifest['job']} clip "
                  f"{c['index']:02d} ({n} words vs {c['word_count']}); "
                  "re-run the job instead", file=sys.stderr)
            return 3

    if args.rehook:
        if not cfg.cold_open:
            print("--rehook needs cold_open = true in config.toml", file=sys.stderr)
            return 2
        # Asked for explicitly, so a failure stops here instead of quietly
        # re-rendering the old hooks.
        try:
            picks = hooks.write(
                [(c["index"], transcript.text_between(c["start"], c["end"])) for c in clips],
                cfg)
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            print(f"hook rewrite failed ({type(exc).__name__}: {exc}); nothing "
                  "was re-rendered", file=sys.stderr)
            return 4
        for c in clips:
            pick = picks.get(c["index"])
            if pick is None:
                print(f"[{c['index']:02d}] ! model returned nothing; keeping old hook")
                continue
            if pick.hook:
                c["hook"] = pick.hook
            c["cold_open"] = pick.cold_open
        # Saved before rendering: a render that fails half way must not lose
        # hooks that cost a model call.
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                 encoding="utf-8")

    src_w, src_h = ingest.probe_dimensions(video)
    prev = job_dir / "_prev"
    prev.mkdir(exist_ok=True)

    for c in clips:
        out_path = Path(c["path"])
        if out_path.exists():
            shutil.move(str(out_path), str(prev / out_path.name))
        framing, cut = render_clip(video, src_w, src_h, transcript,
                                   c["start"], c["end"], out_path, cfg,
                                   hook=c.get("hook", ""),
                                   cold_open=c.get("cold_open", ""))
        c.update(describe_cut(cut))
        print(f"[{c['index']:02d}] {c['framing']:<14} -> {framing.label:<14} "
              f"{cut.duration:5.1f}s  {out_path.name}")
        print(f"       hook: {c.get('hook', '')}")
        if cut.teaser:
            print(f"       cold open {cut.flash_at:.2f}s: {c.get('cold_open', '')}")
        for s in framing.shots:
            kind = "fit" if s.center is None else f"face@{s.center:.2f}"
            print(f"       {s.start:6.2f}-{s.end:6.2f}s  {kind}")
        c["framing"] = framing.label
        # After every clip, so an interrupted run keeps what it finished.
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                 encoding="utf-8")

    for f in cfg.work_dir.glob("*.ass"):
        f.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
