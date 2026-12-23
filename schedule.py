#!/usr/bin/env python
"""Captions, hashtags and the posting queue.

    python schedule.py add output/episode-12
    python schedule.py list --status pending
    python schedule.py due --platform tiktok
    python schedule.py export tiktok
    python schedule.py mark episode-12:01:tiktok posted --url https://...

``add`` reads a job's ``manifest.json``, writes ``metadata.json`` beside it,
and books every clip into ``state/queue.json`` at a time that respects each
platform's rate limit. Nothing here talks to a posting API; publish.py does.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from clipper import metadata, queue as queuelib
from clipper.config import ROOT, Config
from clipper.queue import Queue, QueueError

_STATUS_MARK = {"pending": " ", "posted": "x", "failed": "!", "skipped": "-"}


def _resolve_job_dir(cfg: Config, value: str) -> Path:
    """Accept either a path to a job folder or a bare job name."""
    for candidate in (Path(value), cfg.output_dir / value):
        if (candidate / "manifest.json").exists():
            return candidate
    raise SystemExit(
        f"No manifest.json found for '{value}'. "
        f"Looked in {Path(value)} and {cfg.output_dir / value}."
    )


def _when(item: queuelib.QueueItem) -> str:
    return item.when.strftime("%a %d %b %H:%M")


def _print_items(items: list[queuelib.QueueItem], show_caption: bool = False) -> None:
    if not items:
        print("(nothing)")
        return
    for i in items:
        flag = _STATUS_MARK.get(i.status, "?")
        manual = " [manual]" if i.manual_upload else ""
        print(f"[{flag}] {_when(i)}  {i.platform:<10} {i.id}{manual}")
        if i.url:
            print(f"      {i.url}")
        if show_caption:
            for line in i.caption.splitlines():
                print(f"      | {line}")
            print()


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


def cmd_add(args, cfg: Config) -> int:
    job_dir = _resolve_job_dir(cfg, args.job)
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("clips"):
        print(f"{job_dir.name}: manifest has no clips", file=sys.stderr)
        return 2

    # --platforms wins; otherwise the campaign's own channels, so a clip is
    # never spent on a platform the brief does not ask for.
    platforms = metadata.resolve_platforms(
        args.platforms.split(",") if args.platforms else (cfg.campaign_platforms or None)
    )

    meta_path = job_dir / "metadata.json"
    if meta_path.exists() and not args.regen:
        doc = json.loads(meta_path.read_text(encoding="utf-8"))
        missing = [p for p in platforms if p not in doc.get("platforms", [])]
        if missing:
            print(f"! {meta_path.name} lacks {', '.join(missing)}; regenerating")
            doc = metadata.build(manifest, cfg, platforms)
            metadata.write(doc, meta_path)
        else:
            print(f"  copy: reusing {meta_path.name} (--regen to rewrite)")
            doc["platforms"] = platforms
    else:
        doc = metadata.build(manifest, cfg, platforms)
        metadata.write(doc, meta_path)

    q = Queue.load(cfg)
    start = queuelib.parse_when(args.start)
    added = q.add_job(doc, cfg, start_at=start)

    if args.dry_run:
        print(f"\nDry run - {len(added)} item(s) would be queued:")
        _print_items(added, show_caption=args.verbose)
        return 0

    q.save()
    per_clip = 1 if cfg.one_platform_per_clip else len(platforms)
    skipped = len(doc["clips"]) * per_clip - len(added)
    print(f"\nQueued {len(added)} item(s)" + (f", {skipped} already present" if skipped else ""))
    if cfg.one_platform_per_clip:
        print("  one platform per clip ([campaign].one_platform_per_clip)")
    _print_items(added, show_caption=args.verbose)
    print(f"\nMetadata: {meta_path}")
    print(f"Queue:    {q.path}")
    return 0


def cmd_list(args, cfg: Config) -> int:
    q = Queue.load(cfg)
    items = q.filter(status=args.status, platform=args.platform, job=args.job)
    _print_items(items, show_caption=args.verbose)

    counts: dict[str, int] = {}
    for i in q.items:
        counts[i.status] = counts.get(i.status, 0) + 1
    if counts:
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        print(f"\n{len(items)} shown | total {len(q.items)} ({summary})")
    return 0


def cmd_due(args, cfg: Config) -> int:
    q = Queue.load(cfg)
    items = q.due(platform=args.platform)
    _print_items(items, show_caption=args.verbose)

    upcoming = sorted(
        (i for i in q.filter(status="pending") if i not in items),
        key=lambda i: i.scheduled_at,
    )
    if upcoming:
        print(f"\nNext up: {_when(upcoming[0])}  {upcoming[0].id}")
    return 0


def cmd_export(args, cfg: Config) -> int:
    """Write an upload checklist for a platform we cannot post to via API."""
    platform = args.platform.lower()
    if platform not in metadata.SPECS:
        print(f"Unknown platform '{platform}'", file=sys.stderr)
        return 2

    q = Queue.load(cfg)
    items = q.filter(status="pending", platform=platform, job=args.job)
    if not items:
        print(f"Nothing pending for {platform}")
        return 0

    out_dir = Path(args.out) if args.out else ROOT / "upload" / platform
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# Manual upload - {platform}",
        "",
        f"Created {datetime.now().astimezone().strftime('%d %b %Y %H:%M')}. "
        f"{len(items)} clip(s) waiting.",
        "",
        "After uploading, record the result:",
        "",
        "```",
        f"python schedule.py mark <id> posted --url <link>",
        "```",
        "",
    ]
    for i in items:
        caption_file = out_dir / f"{i.clip_index:02d}-{i.job}.txt"
        caption_file.write_text(i.caption + "\n", encoding="utf-8")
        lines += [
            f"## [ ] {i.id}",
            "",
            f"- **Scheduled:** {_when(i)}",
            f"- **Video:** `{i.clip_path}`",
            f"- **Caption:** `{caption_file}`",
            "",
            "```",
            i.caption,
            "```",
            "",
        ]

    index = out_dir / "checklist.md"
    index.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(items)} clip(s) exported to {out_dir}")
    print(f"Checklist: {index}")
    return 0


def cmd_mark(args, cfg: Config) -> int:
    q = Queue.load(cfg)
    item = q.mark(args.id, args.status, url=args.url, note=args.note)
    q.save()
    print(f"{item.id} -> {item.status}")
    return 0


def cmd_rm(args, cfg: Config) -> int:
    q = Queue.load(cfg)
    removed = q.remove_job(args.job, pending_only=not args.all)
    q.save()
    scope = "item" if args.all else "pending item"
    print(f"Removed {removed} {scope}(s) from job '{args.job}'")
    return 0


# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="schedule.py",
        description="Generate captions and schedule rendered clips for posting.",
    )
    p.add_argument("--config", help="path to a config.toml")
    p.add_argument("-v", "--verbose", action="store_true", help="show full captions")
    p.set_defaults(verbose=False)

    # Repeating the shared flags on every subcommand lets them be written on
    # either side of the command name. SUPPRESS keeps a subcommand's unused
    # default from overwriting a value given before the command.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="store_true",
                        default=argparse.SUPPRESS, help="show full captions")
    common.add_argument("--config", default=argparse.SUPPRESS,
                        help="path to a config.toml")

    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("add", parents=[common],
                       help="generate metadata and queue a rendered job")
    a.add_argument("job", help="job folder or job name under output/")
    a.add_argument("--platforms", help="comma separated (default: "
                                       + ",".join(metadata.DEFAULT_PLATFORMS) + ")")
    a.add_argument("--start", help="earliest posting time, ISO 8601 (default: now)")
    a.add_argument("--regen", action="store_true", help="rewrite metadata.json")
    a.add_argument("--no-gemini", action="store_true", help="force heuristic copy")
    a.add_argument("--dry-run", action="store_true", help="show the plan, queue nothing")
    a.set_defaults(func=cmd_add)

    l = sub.add_parser("list", parents=[common], help="show queued items")
    l.add_argument("--status", choices=queuelib.STATUSES)
    l.add_argument("--platform")
    l.add_argument("--job")
    l.set_defaults(func=cmd_list)

    d = sub.add_parser("due", parents=[common],
                       help="show items whose posting time has arrived")
    d.add_argument("--platform")
    d.set_defaults(func=cmd_due)

    e = sub.add_parser("export", parents=[common],
                       help="write an upload checklist for manual posting")
    e.add_argument("platform")
    e.add_argument("--job")
    e.add_argument("--out", help="output directory (default: upload/<platform>)")
    e.set_defaults(func=cmd_export)

    m = sub.add_parser("mark", parents=[common], help="record the outcome of a post")
    m.add_argument("id")
    m.add_argument("status", choices=queuelib.STATUSES)
    m.add_argument("--url")
    m.add_argument("--note")
    m.set_defaults(func=cmd_mark)

    r = sub.add_parser("rm", parents=[common], help="drop a job's items from the queue")
    r.add_argument("job")
    r.add_argument("--all", action="store_true", help="also remove posted items")
    r.set_defaults(func=cmd_rm)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cfg = Config.load(args.config)
    if getattr(args, "no_gemini", False):
        cfg.use_gemini = False

    try:
        return args.func(args, cfg)
    except (QueueError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
