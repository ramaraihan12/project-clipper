"""Decide how a 16:9 frame becomes a 9:16 one.

Three shapes, all producing the same output size:

* ``center`` - static centre crop.
* ``face``   - sample frames, find the dominant face, pan smoothly to it.
* ``split``  - crop two speakers and stack them, both visible the whole time.
* ``shots``  - ``face``, but decided per camera shot. A shot with no face is
  shown whole over a blurred fill instead of being cropped blind.

``shots`` exists because of a clip that had one crop position throughout, a
camera cut to the host's wide shot, and five opening seconds of empty shelf. One
number per clip cannot follow a podcast that cuts between cameras.

``split`` is here for a brief requirement rather than a taste one: some demand
that a *named person* be on screen. Face tracking cannot promise that: it follows
whoever the detector prefers, and on a two-person podcast the other person can be
absent for the entire clip. Stacking both satisfies the requirement by
construction, using the face positions we are already computing, with no
recognition model and no extra memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import pstdev

from .config import Config

# A face narrower than this fraction of the frame is not someone sitting at the
# desk. It is a picture, a poster, a monitor, or a passer-by. Measured on one
# podcast: the host's face spans ~0.13 of the width, a printed one ~0.03.
_MIN_FACE_WIDTH_FRAC = 0.05

# A detection that never moves across the whole clip is furniture. Measured on
# four windows of the same podcast: real faces drifted with a standard
# deviation of 0.006 to 0.142 of frame width, while a face-sized object in the
# background that the cascade took for a face stayed between 0.0012 and 0.0025.
# 0.004 sits in the gap.
#
# Four windows is thin evidence for a constant, and the cost of being wrong is
# asymmetric: too high and a very still second speaker is dropped, which merely
# falls back to single-subject framing; too low and an object gets stacked on
# screen. Erring high is the cheap mistake, so this errs high.
_MIN_FACE_MOTION = 0.004

# ...and an upper bound, because "it moved" and "it is a different shot" look
# identical to an averager. One of the measured windows contains a camera cut:
# five frames of one setup, then a wide shot with different faces in
# different places. Averaging across the cut invented a speaker pair that was
# never on screen together, and the jump supplied enough variance to satisfy the
# liveness test above. A person in a fixed shot drifts; a cut jumps.
_MAX_FACE_DRIFT = 0.05

# Warn once per process rather than once per clip.
_warned = False


def _warn(message: str) -> None:
    global _warned
    if not _warned:
        print(f"    ! {message}; using centre crop for this run")
        _warned = True


@dataclass
class Shot:
    """One camera shot inside a clip, in seconds from the clip's start."""

    start: float
    end: float
    center: float | None  # None = no face found: fit the whole frame instead


@dataclass
class ReframePlan:
    """What the renderer should do with this clip's framing."""

    mode: str            # "center" | "face" | "split" | "shots"
    centers: list[float]  # 0..1 fractions of source width
    shots: list[Shot] = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.mode == "shots":
            fit = sum(1 for s in self.shots if s.center is None)
            return f"shots:{len(self.shots)}" + (f"/fit{fit}" if fit else "")
        if self.mode == "split":
            return f"split@{self.centers[0]:.2f}/{self.centers[1]:.2f}"
        return f"{self.mode}@{self.centers[0]:.2f}"


def _load_cascade():
    """Return a loaded frontal-face cascade, or None with a clear reason.

    OpenCV 5.0 dropped the ``objdetect`` module, so ``cv2.CascadeClassifier``
    disappears on that version. Pin opencv-python to 4.x (see requirements.txt).
    """
    import cv2

    if not hasattr(cv2, "CascadeClassifier"):
        _warn(
            f"opencv {cv2.__version__} has no CascadeClassifier "
            f"(OpenCV 5 removed objdetect) - pin opencv-python<5"
        )
        return None

    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        _warn(f"could not load cascade from {path}")
        return None
    return cascade


def _sample_faces(video: Path, start: float, end: float,
                  samples: int = 12) -> list[list[tuple[float, float]]]:
    """Sample frames; return each frame's faces as (centre_x, width) fractions.

    One list per frame that had at least one face, largest face first. Callers
    that only want the dominant face take element zero; ``split`` needs the
    sizes too, because size is what separates a person in the room from a face
    printed on something behind them.
    """
    import cv2

    cascade = _load_cascade()
    if cascade is None:
        return []

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        _warn(f"could not open {video.name} for face detection")
        return []

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1
    frames: list[list[float]] = []
    span = max(end - start, 0.1)

    try:
        for i in range(samples):
            t = start + span * (i + 0.5) / samples
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6,
                                             minSize=(60, 60))
            if len(faces) == 0:
                continue
            ordered = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            frames.append([((x + w / 2.0) / width, w / width)
                           for x, _, w, _ in ordered])
    finally:
        cap.release()

    return frames


def _smooth(values: list[float], factor: float) -> float:
    """Exponentially weighted mean, biased toward the middle of the clip."""
    if not values:
        return 0.5
    acc = values[0]
    for v in values[1:]:
        acc = acc * (1 - factor) + v * factor
    return acc


def _two_speakers(frames: list[list[tuple[float, float]]],
                  cfg: Config) -> tuple[float, float] | None:
    """Average left and right speaker positions, or None if there is only one.

    Three filters, and the size ones are not theoretical. On a real podcast, the
    first version of this function stacked one speaker on top of themselves: the
    cascade detected a printed face in the background, which sits perfectly
    still in a spot far enough away to clear the separation check. The guard
    written for "one face wobbling between samples" was aimed at the wrong risk.

    Size is what separates a person in the room from a face on a poster
    or a monitor: a printed face is small, and it never matches the scale of
    someone sitting at the same desk as the camera.
    """
    pairs: list[list[float]] = []
    for faces in frames:
        big = [f for f in faces if f[1] >= _MIN_FACE_WIDTH_FRAC]
        if len(big) < 2:
            continue
        (ax, aw), (bx, bw) = big[0], big[1]
        # Two people sharing a desk are photographed at roughly one scale.
        if bw / aw < cfg.split_min_face_ratio:
            continue
        pairs.append(sorted([ax, bx]))

    # Two faces must be present in most of the frames that saw any face at all,
    # so a single frame with a stray detection cannot decide the whole clip.
    if not frames or len(pairs) < 2 or len(pairs) * 2 < len(frames):
        return None

    lefts = [p[0] for p in pairs]
    rights = [p[1] for p in pairs]
    # Both have to be alive, and both have to be the same shot throughout. Size
    # cannot tell a face-width object apart from a face, but
    # stillness can; and nothing but the upper bound catches a camera cut.
    for series in (lefts, rights):
        spread = pstdev(series)
        if spread < _MIN_FACE_MOTION or spread > _MAX_FACE_DRIFT:
            return None

    left = sum(lefts) / len(lefts)
    right = sum(rights) / len(rights)
    if right - left < cfg.split_min_separation:
        return None
    return left, right


# A "shot" shorter than this is a detector flicker or a transition frame, not
# something a viewer registers. Folding it into its neighbour avoids a crop
# that jumps for three frames.
_MIN_SHOT_SECONDS = 0.6

# Crop centres closer than this are the same framing; one static crop is then
# indistinguishable from per-shot crops and renders with a simpler graph.
_SAME_CENTER = 0.03


def _detect_cuts(video: Path, start: float, end: float) -> list[float]:
    """Camera cuts strictly inside (start, end), as absolute seconds."""
    from scenedetect import SceneManager, open_video
    from scenedetect.detectors import ContentDetector

    stream = open_video(str(video))
    stream.seek(start)
    manager = SceneManager()
    manager.add_detector(ContentDetector())
    manager.detect_scenes(stream, end_time=end)
    cuts = [scene[0].get_seconds() for scene in manager.get_scene_list()]
    return [c for c in cuts if start < c < end]


def _merge_short(bounds: list[float], min_len: float) -> list[float]:
    """Drop inner boundaries that would leave a shot shorter than ``min_len``.

    ``bounds`` runs from the clip start to its end, inclusive; both ends are
    always kept.
    """
    if len(bounds) <= 2:
        return list(bounds)
    kept = [bounds[0]]
    for b in bounds[1:-1]:
        if b - kept[-1] >= min_len:
            kept.append(b)
    # The last shot must be long enough too; if not, it joins the one before.
    if len(kept) > 1 and bounds[-1] - kept[-1] < min_len:
        kept.pop()
    kept.append(bounds[-1])
    return kept


def _shot_center(video: Path, start: float, end: float) -> float | None:
    """Median x of the dominant real face in this shot, or None if there is none."""
    samples = max(2, min(6, round((end - start) / 1.5)))
    xs = []
    for faces in _sample_faces(video, start, end, samples=samples):
        x, width = faces[0]
        if width >= _MIN_FACE_WIDTH_FRAC:  # not a face in a picture
            xs.append(x)
    if not xs:
        return None
    xs.sort()
    return xs[len(xs) // 2]


def _plan_shots(video: Path, start: float, end: float) -> ReframePlan | None:
    """Per-shot framing, or None when detection is unavailable."""
    try:
        cuts = _detect_cuts(video, start, end)
    except Exception as exc:  # noqa: BLE001 - reframing must never break a render
        _warn(f"shot detection failed ({type(exc).__name__}: {exc})")
        return None

    bounds = _merge_short([start, *cuts, end], _MIN_SHOT_SECONDS)
    shots = [
        Shot(a - start, b - start, _shot_center(video, a, b))
        for a, b in zip(bounds, bounds[1:])
    ]
    centers = [s.center for s in shots]
    if all(c is not None for c in centers) and max(centers) - min(centers) < _SAME_CENTER:
        return ReframePlan("face", [sum(centers) / len(centers)])
    known = [c for c in centers if c is not None]
    return ReframePlan("shots", [known[0] if known else 0.5], shots)


def plan(video: Path, start: float, end: float, cfg: Config) -> ReframePlan:
    """Choose the framing for one clip."""
    if cfg.reframe_mode == "center":
        return ReframePlan("center", [0.5])

    # Explicit positions skip detection entirely, and for anything a brief
    # actually depends on this is the path to use. Two numbers read off a single
    # frame of the source beat a cascade that can mistake an object for a
    # co-host - and unlike the detector they cannot change their mind per clip.
    if cfg.reframe_mode == "split" and len(cfg.split_centers) == 2:
        a, b = sorted(float(x) for x in cfg.split_centers)
        return ReframePlan("split", [a, b])

    try:
        frames = _sample_faces(video, start, end)
    except Exception as exc:  # noqa: BLE001 - reframing must never break a render
        _warn(f"face detection failed ({type(exc).__name__}: {exc})")
        return ReframePlan("center", [0.5])

    if cfg.reframe_mode == "split":
        pair = _two_speakers(frames, cfg)
        if pair is not None:
            return ReframePlan("split", [pair[0], pair[1]])
        # Falling back to single-subject framing is correct here, but a brief
        # that asked for split asked for a reason, so say so per clip.
        print("      · split: only one speaker found, framing as single")

    shots = _plan_shots(video, start, end)
    if shots is not None:
        return shots

    dominant = [f[0][0] for f in frames]
    if not dominant:
        return ReframePlan("center", [0.5])
    return ReframePlan("face", [_smooth(sorted(dominant), cfg.face_smoothing)])


def _single_crop(src_w: int, src_h: int, center: float,
                 out_w: int, out_h: int) -> tuple[int, int, int, int]:
    """Crop rectangle (w, h, x, y) that fills out_w x out_h from the source."""
    target_ratio = out_w / out_h

    if src_w / src_h > target_ratio:
        # Source is wider than the target - crop horizontally around ``center``.
        crop_w = max(2, int(round(src_h * target_ratio)) // 2 * 2)
        crop_w = min(crop_w, src_w // 2 * 2)
        crop_h = src_h
        x = int(round(center * src_w - crop_w / 2))
        x = max(0, min(x, max(0, src_w - crop_w)))
        y = 0
    else:
        # Source is taller than the target - crop vertically, keep upper body.
        crop_w = src_w
        crop_h = max(2, int(round(src_w / target_ratio)) // 2 * 2)
        crop_h = min(crop_h, src_h)
        x = 0
        y = max(0, (src_h - crop_h) // 3)

    return crop_w, crop_h, x, y


def crop_graph(src_w: int, src_h: int, plan: ReframePlan, cfg: Config,
               src_label: str, out_label: str) -> str:
    """Build the filtergraph fragment that turns the source into one vertical frame.

    Returns a ``;``-joined fragment consuming ``[src_label]`` and producing
    ``[out_label]``.
    """
    if plan.mode == "split":
        panel_h = cfg.height // 2 // 2 * 2
        cw, ch, _, y = _single_crop(src_w, src_h, 0.5, cfg.width, panel_h)
        xs = []
        for center in plan.centers[:2]:
            x = int(round(center * src_w - cw / 2))
            xs.append(max(0, min(x, max(0, src_w - cw))))
        scale = f"scale={cfg.width}:{panel_h}:flags=lanczos"
        return (
            f"[{src_label}]split=2[sp0][sp1];"
            f"[sp0]crop={cw}:{ch}:{xs[0]}:{y},{scale}[pane0];"
            f"[sp1]crop={cw}:{ch}:{xs[1]}:{y},{scale}[pane1];"
            f"[pane0][pane1]vstack=inputs=2,fps={cfg.fps}[{out_label}]"
        )

    if plan.mode == "shots" and plan.shots:
        return _shots_graph(src_w, src_h, plan.shots, cfg, src_label, out_label)

    cw, ch, x, y = _single_crop(src_w, src_h, plan.centers[0], cfg.width, cfg.height)
    return (
        f"[{src_label}]crop={cw}:{ch}:{x}:{y},"
        f"scale={cfg.width}:{cfg.height}:flags=lanczos,"
        f"fps={cfg.fps}[{out_label}]"
    )


def _shots_graph(src_w: int, src_h: int, shots: list[Shot], cfg: Config,
                 src_label: str, out_label: str) -> str:
    """Trim the clip into shots, frame each on its own, and join them again.

    A shot with a face is cropped around it. A shot without one is shown whole,
    scaled to the output width over a blurred copy of itself: the viewer sees
    the room and whoever is in it, rather than the empty middle of the set.
    """
    w, h = cfg.width, cfg.height
    # Blur at 1/8 size: same look, a fraction of the CPU of blurring 1080x1920.
    bw, bh = max(2, w // 8 // 2 * 2), max(2, h // 8 // 2 * 2)
    n = len(shots)
    parts = []
    if n > 1:
        parts.append(f"[{src_label}]split={n}" + "".join(f"[sh{i}]" for i in range(n)))
    for i, shot in enumerate(shots):
        src = f"[sh{i}]" if n > 1 else f"[{src_label}]"
        # The last shot runs to the end of the stream, so rounding in the cut
        # times can never shave frames off the clip.
        end = "" if i == n - 1 else f":end={shot.end:.3f}"
        trim = f"trim=start={shot.start:.3f}{end},setpts=PTS-STARTPTS"
        if shot.center is not None:
            cw, ch, x, y = _single_crop(src_w, src_h, shot.center, w, h)
            parts.append(f"{src}{trim},crop={cw}:{ch}:{x}:{y},"
                         f"scale={w}:{h}:flags=lanczos,setsar=1[v{i}]")
        else:
            parts.append(
                f"{src}{trim},split[fa{i}][fb{i}];"
                f"[fa{i}]scale={bw}:{bh}:force_original_aspect_ratio=increase,"
                f"crop={bw}:{bh},boxblur=6:2,scale={w}:{h},setsar=1[bg{i}];"
                f"[fb{i}]scale={w}:-2:flags=lanczos,setsar=1[fg{i}];"
                f"[bg{i}][fg{i}]overlay=0:(H-h)/2[v{i}]"
            )
    joined = "".join(f"[v{i}]" for i in range(n))
    parts.append(f"{joined}concat=n={n}:v=1:a=0,fps={cfg.fps}[{out_label}]")
    return ";".join(parts)
