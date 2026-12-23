#!/usr/bin/env python
"""CLI entry point.

    python run.py <video-file> [options]

Examples:
    python run.py samples/podcast.mp4
    python run.py samples/podcast.mp4 --clips 8 --min 25 --max 55
    python run.py samples/podcast.mp4 --job episode-12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clipper import pipeline
from clipper.config import Config
from clipper.errors import BriefViolation


def main() -> int:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Turn a long video into vertical short-form clips.",
    )
    p.add_argument("source", help="local video file")
    p.add_argument("--job", help="output subfolder name (default: timestamp)")
    p.add_argument("--source-url", metavar="URL",
                   help="where the file came from, for briefs that restrict "
                        "which sources may be used; nothing is downloaded")
    p.add_argument("--clips", type=int, help="how many clips to produce")
    p.add_argument("--min", type=float, dest="min_s", help="min clip seconds")
    p.add_argument("--max", type=float, dest="max_s", help="max clip seconds")
    p.add_argument("--model", help="whisper model (default: large-v3-turbo)")
    p.add_argument("--language", help="force language code, e.g. id or en")
    p.add_argument("--no-subs", action="store_true", help="skip burned subtitles")
    p.add_argument("--no-gemini", action="store_true", help="force heuristic selection")
    p.add_argument("--center", action="store_true", help="static centre crop, no face tracking")
    p.add_argument("--reframe", choices=("face", "center", "split"),
                   help="framing mode; 'split' stacks two speakers so both stay on screen")
    p.add_argument("--split-centers", metavar="A,B",
                   help="explicit split crop centres, e.g. 0.30,0.72; skips face detection")
    p.add_argument("--watermark", help="PNG to overlay (campaigns that require one)")
    p.add_argument("--keep-work", action="store_true", help="keep intermediate files")
    p.add_argument("--config", help="path to a config.toml")
    args = p.parse_args()

    cfg = Config.load(args.config)
    if args.clips:
        cfg.target_clips = args.clips
    if args.min_s:
        cfg.min_clip_seconds = args.min_s
    if args.max_s:
        cfg.max_clip_seconds = args.max_s
    if args.model:
        cfg.whisper_model = args.model
    if args.language:
        cfg.language = args.language
    if args.no_subs:
        cfg.burn_subtitles = False
    if args.no_gemini:
        cfg.use_gemini = False
    if args.center:
        cfg.reframe_mode = "center"
    if args.reframe:
        cfg.reframe_mode = args.reframe
    if args.split_centers:
        try:
            pair = [float(x) for x in args.split_centers.split(",")]
        except ValueError:
            pair = []
        if len(pair) != 2 or not all(0.0 <= v <= 1.0 for v in pair):
            p.error("--split-centers needs two values between 0 and 1, e.g. 0.30,0.72")
        cfg.split_centers = pair
        cfg.reframe_mode = "split"
    if args.watermark:
        cfg.watermark_path = args.watermark
    if args.keep_work:
        cfg.cleanup_work = False

    if args.job and (Path(args.job).name != args.job or args.job in (".", "..")):
        p.error("--job is a folder name under output/, not a path")
    if cfg.min_clip_seconds >= cfg.max_clip_seconds:
        p.error("--min must be less than --max")

    free = pipeline.disk_free_gb(cfg.work_dir)
    if free < 5:
        print(f"! Only {free:.1f} GB free on the work drive. "
              f"Renders may fail; free some space first.", file=sys.stderr)

    try:
        results = pipeline.run(args.source, cfg, args.job,
                               source_url=args.source_url)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except BriefViolation as exc:
        # Its own exit code: this is not a crash, it is the pipeline refusing to
        # produce clips it knows the campaign would reject.
        print(f"\nSTOPPED - campaign brief: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, do not traceback
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    return 0 if results else 2


if __name__ == "__main__":
    raise SystemExit(main())
