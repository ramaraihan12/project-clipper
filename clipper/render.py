"""Cut, reframe, subtitle, watermark and encode a single clip with NVENC."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .config import Config
from .reframe import ReframePlan, crop_graph

# Safe-zone insets on a 1080x1920 frame, wide enough for TikTok, Reels and
# Shorts at once: the right edge carries the action rail on every target platform
# and the bottom carries caption and audio-strip chrome. Scaled proportionally if
# the output size is ever changed. These are not configurable on purpose - a
# watermark the brief requires to be "clearly visible" must not end up under
# a Like button because someone nudged a margin.
_SAFE_TOP, _SAFE_BOTTOM, _SAFE_LEFT, _SAFE_RIGHT = 210, 450, 60, 150
_SAFE_REF_W, _SAFE_REF_H = 1080, 1920

_POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right")


class RenderError(RuntimeError):
    pass


def _ass_path_for_filter(path: Path) -> str:
    """Escape a Windows path for use inside an ffmpeg filter argument."""
    text = str(path.resolve()).replace("\\", "/")
    # A bare "C:" inside a filter is read as an option separator.
    text = text.replace(":", "\\:")
    # The caller wraps this in single quotes, and a folder may contain one too:
    # escape it for the option, then close and reopen the quotes around it.
    return text.replace("'", "\\'\\''")


def _watermark_graph(cfg: Config, src_label: str, out_label: str) -> str:
    """Scale the watermark, fade it back, and pin it inside the safe zone."""
    if cfg.watermark_position not in _POSITIONS:
        raise RenderError(
            f"watermark_position must be one of {', '.join(_POSITIONS)}, "
            f"got {cfg.watermark_position!r}"
        )

    sx = cfg.width / _SAFE_REF_W
    sy = cfg.height / _SAFE_REF_H
    left, right = round(_SAFE_LEFT * sx), round(_SAFE_RIGHT * sx)
    top, bottom = round(_SAFE_TOP * sy), round(_SAFE_BOTTOM * sy)

    x = f"{left}" if cfg.watermark_position.endswith("left") else f"W-w-{right}"
    y = f"{top}" if cfg.watermark_position.startswith("top") else f"H-h-{bottom}"

    width = max(2, round(cfg.width * cfg.watermark_scale))
    opacity = min(max(cfg.watermark_opacity, 0.0), 1.0)
    return (
        # -2 keeps the aspect ratio and forces an even height, which yuv420p
        # needs downstream.
        f"[1:v]format=rgba,scale={width}:-2,"
        f"colorchannelmixer=aa={opacity:g}[wm];"
        f"[{src_label}][wm]overlay={x}:{y}[{out_label}]"
    )


def flash_graph(at: float, src_label: str, out_label: str) -> str:
    """A white flash centred on ``at`` seconds: half, full, half.

    Marks the jump from a cold open back to the clip's start. Without it the
    repeat reads as a glitch; with it, as a teaser. Drawn after the subtitles so
    the flash covers them too.
    """
    steps = ((at - 0.10, at - 0.034, 0.5), (at - 0.034, at + 0.033, 1.0),
             (at + 0.033, at + 0.10, 0.5))
    boxes = ",".join(
        f"drawbox=x=0:y=0:w=iw:h=ih:color=white@{alpha:g}:t=fill:"
        f"enable='between(t,{max(0.0, a):.3f},{b:.3f})'"
        for a, b, alpha in steps
    )
    return f"[{src_label}]{boxes}[{out_label}]"


def render(source: Path, start: float, end: float, out_path: Path,
           src_w: int, src_h: int, plan: ReframePlan, cfg: Config,
           subtitle_file: Path | None = None,
           flash_at: float | None = None) -> Path:
    watermark = cfg.watermark_file
    if watermark is not None and not watermark.exists():
        raise RenderError(f"watermark file not found: {watermark}")

    # One filtergraph for every case. Branching between -vf and -filter_complex
    # by feature was how the split layout and the watermark would have ended up
    # mutually exclusive without anyone noticing.
    stages = [crop_graph(src_w, src_h, plan, cfg, "0:v", "vid")]
    last = "vid"
    if subtitle_file is not None and cfg.burn_subtitles:
        stages.append(f"[{last}]ass='{_ass_path_for_filter(subtitle_file)}'[subbed]")
        last = "subbed"
    if flash_at is not None:
        stages.append(flash_graph(flash_at, last, "flashed"))
        last = "flashed"
    if watermark is not None:
        stages.append(_watermark_graph(cfg, last, "marked"))
        last = "marked"

    audio_filter: list[str] = []
    if cfg.audio_loudnorm:
        audio_filter = ["-af", (
            f"loudnorm=I={cfg.loudnorm_i:g}"
            f":TP={cfg.loudnorm_tp:g}"
            f":LRA={cfg.loudnorm_lra:g}"
        )]

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        # -ss before -i seeks fast; -accurate_seek keeps the cut frame-exact.
        "-accurate_seek", "-ss", f"{start:.3f}",
        "-t", f"{end - start:.3f}",
        "-i", str(source),
    ]
    if watermark is not None:
        cmd += ["-i", str(watermark)]
    cmd += [
        "-filter_complex", ";".join(stages),
        "-map", f"[{last}]",
        # "?" so a source without an audio track renders instead of failing.
        "-map", "0:a?",
        *audio_filter,
        "-c:v", cfg.video_codec,
        "-preset", cfg.nvenc_preset,
        "-cq", str(cfg.nvenc_cq),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", cfg.audio_bitrate, "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out_path),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        if cfg.video_codec.endswith("_nvenc"):
            # NVENC has a concurrent-session cap and can fail under load;
            # libx264 is slower but always available.
            fallback = [c if c != cfg.video_codec else "libx264" for c in cmd]
            fallback = [c if c != cfg.nvenc_preset else "veryfast" for c in fallback]
            fallback = ["-crf" if c == "-cq" else c for c in fallback]
            retry = subprocess.run(fallback, capture_output=True, text=True)
            if retry.returncode == 0:
                print("    ! NVENC failed, rendered with libx264 instead")
                return out_path
            stderr += "\n--- libx264 fallback ---\n" + (retry.stderr or "").strip()
        raise RenderError(f"ffmpeg failed for {out_path.name}:\n{stderr[:800]}")

    return out_path
