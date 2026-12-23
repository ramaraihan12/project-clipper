"""Contact sheet per rendered clip: seconds 0,1,2,3 + the middle of every shot.

    python frame_check.py output/episode-12 sheets/

Shots are re-detected from the rendered file, not taken from the log, so the
sheet shows what a viewer will actually see.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(prog="frame_check.py", description=__doc__.splitlines()[0])
    p.add_argument("job", type=Path, help="job folder, e.g. output/episode-12")
    p.add_argument("out", type=Path, help="folder for the contact sheets")
    args = p.parse_args()

    from scenedetect import ContentDetector, detect

    job, out = args.job, args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))

    for c in manifest["clips"]:
        clip = Path(c["path"])
        if not clip.is_absolute():
            clip = job.parent.parent / clip
        shots = detect(str(clip), ContentDetector())
        times = [0.0, 1.0, 2.0, 3.0]
        # With a cold open, 0-3 s is the teaser; the clip's own opening starts
        # after the flash and needs its own frame.
        flash = c.get("flash_at")
        if flash:
            times.append(round(flash + 0.3, 2))
        spans = [(s.seconds, e.seconds) for s, e in shots] or [(0.0, c["duration"])]
        times += [round((a + b) / 2, 2) for a, b in spans]
        if flash:
            # A sample on the flash itself is a white frame by design; step off it
            # so a white panel on the sheet always means a real problem.
            times = [round(flash - 0.25, 2) if abs(t - flash) < 0.15 else t for t in times]
        # A sliver of a shot at the very end puts its middle on the last frame,
        # where ffmpeg seeks past the stream and writes nothing.
        end = spans[-1][1]
        times = [min(t, round(end - 0.3, 2)) for t in times]
        frames = []
        for k, t in enumerate(times):
            f = out / f"c{c['index']:02d}_{k:02d}.jpg"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t), "-i", str(clip),
                            "-frames:v", "1", "-vf", "scale=216:-1", str(f)], check=True)
            frames.append(f)
        sheet = out / f"sheet_c{c['index']:02d}.jpg"
        inputs = []
        for f in frames:
            inputs += ["-i", str(f)]
        n = len(frames)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex",
                        "".join(f"[{i}]" for i in range(n)) + f"hstack={n}",
                        str(sheet)], check=True)
        for f in frames:
            f.unlink()
        last = " ".join(c["transcript"].split()[-40:])
        print(f"=== clip {c['index']:02d} | {c['duration']}s | {c['framing']} | shots {len(spans)} "
              f"at {[round(a, 1) for a, _ in spans]}")
        print(f"    title: {c['title']}")
        print(f"    hook : {c.get('hook', '')}")
        if flash:
            print(f"    cold open (flash at {flash}s): {c.get('cold_open', '')}")
        print(f"    ends : ...{last}")
        print(f"    sheet: {sheet.name} (times {times})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
