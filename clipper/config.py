"""Pipeline configuration.

Defaults follow what most short-form briefs ask for: vertical 1080x1920,
30-60s, burned-in subtitles, no watermark. Override any field in
``config.toml`` at the project root (start from ``config.example.toml``).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def write_private(path: Path, text: str) -> None:
    """Write a credential file that only its owner can read.

    The mode is a no-op on Windows, where the user profile's own permissions
    already keep other accounts out.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    path.chmod(0o600)  # O_CREAT leaves the mode of an existing file alone


@dataclass
class Config:
    # --- paths ---
    work_dir: Path = ROOT / "work"
    output_dir: Path = ROOT / "output"
    # Durable state (the posting queue). Unlike work_dir this is never cleaned.
    state_dir: Path = ROOT / "state"
    # OAuth client files and tokens. Never committed, never logged.
    secrets_dir: Path = ROOT / "secrets"

    # --- transcription ---
    # large-v3-turbo measured at 24.4x realtime on an RTX 3060 6GB versus 3.3x
    # for large-v3, with equivalent transcript quality. Do not downgrade without
    # evidence that accuracy is insufficient for the target language.
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "int8_float16"
    language: str | None = None  # None = autodetect
    # Whisper sometimes settles into an unpunctuated, lowercase style for an
    # entire source. One 66-minute podcast came back with 20 sentence ends, so
    # selection could not snap a single pick to a sentence edge.
    # A short, punctuated prompt in the source's language pulls it back: 0 -> 47
    # sentence ends per 3 minutes on the same audio. Empty = no prompt.
    whisper_initial_prompt: str = ""
    # faster-whisper builds the whole mel spectrogram before decoding, and that
    # array grows with the length of the audio: a 2-hour podcast asked for a
    # 2.1 GiB complex128 allocation and died. Typical sources are podcasts and
    # livestreams, so long audio is the normal case, not the edge case. Anything
    # past this many seconds is transcribed in overlapping slices instead.
    # 900s costs about 290 MB per slice.
    transcribe_chunk_seconds: int = 900
    # Slices overlap so a word spoken across a cut is not lost. Duplicate
    # segments from the overlap are dropped when the slices are merged.
    transcribe_overlap_seconds: float = 3.0

    # --- clip selection ---
    min_clip_seconds: float = 30.0
    max_clip_seconds: float = 60.0
    target_clips: int = 12
    # Favour fewer strong clips over many weak ones.
    min_words_per_clip: int = 40

    # --- output format ---
    width: int = 1080
    height: int = 1920
    fps: int = 30

    # --- render ---
    video_codec: str = "h264_nvenc"
    nvenc_preset: str = "p5"
    nvenc_cq: int = 23
    audio_bitrate: str = "192k"
    # Every target platform normalises playback to roughly -14 LUFS. A clip that
    # arrives far below that gets gained up together with its noise floor, and
    # one far above gets compressed; either sounds worse than arriving correct.
    # Footage comes from many different recordings, so loudness is never
    # consistent between jobs. Single pass: a two-pass loudnorm would
    # need a separate analysis run per clip for a difference nobody can hear.
    audio_loudnorm: bool = True
    loudnorm_i: float = -14.0  # integrated loudness target, LUFS
    loudnorm_tp: float = -1.0  # true peak ceiling, dBFS
    loudnorm_lra: float = 11.0  # allowed loudness range

    # --- subtitles ---
    burn_subtitles: bool = True
    subtitle_font: str = "Arial"
    subtitle_font_size: int = 64
    subtitle_primary: str = "&H00FFFFFF"  # white, ASS BGR order
    subtitle_highlight: str = "&H0000E5FF"  # amber
    subtitle_outline: int = 4
    subtitle_margin_v: int = 420  # distance from bottom, keeps text off UI chrome
    subtitle_max_chars: int = 28  # per displayed line
    # In "split" mode the bottom half is a whole second speaker, so the usual
    # bottom margin drops captions across that person's face. 900 puts the text
    # just under the seam between the two panels, where it covers the dead space
    # both crops contribute anyway.
    subtitle_margin_v_split: int = 900

    # --- on-screen hook ---
    # A boxed line of text over the first seconds of each clip, written by the
    # selection model. 0 = off, which is the default: an unrequested text box is
    # a change nobody reviewed.
    hook_overlay_seconds: float = 0.0
    hook_font_size: int = 58
    # Distance from the edge named by hook_alignment (top for 8). The top UI
    # band is 150-210px on the target platforms, so 280 clears it with room to
    # spare.
    hook_margin_v: int = 280
    hook_max_chars: int = 24  # per displayed line
    # ASS numpad position of the box: 8 = top centre (margin from the top),
    # 2 = bottom centre (margin from the bottom).
    hook_alignment: int = 8
    # Keep the box up at least this long, even when a cold open flashes
    # earlier; 0 = until the flash.
    hook_min_seconds: float = 0.0
    hook_uppercase: bool = False

    # --- cold open + jump cuts (clipper/edit.py) ---
    # Both aim at the first few seconds, where most viewers leave.
    #
    # cold_open: a second model pass rewrites the hook and picks the clip's
    # sharpest line, which then plays first under the hook, followed by a white
    # flash and the clip from its start. Off by default for the same reason as
    # the hook box.
    cold_open: bool = False
    # Pauses at least this long are cut out; 0 = off. Found by ffmpeg
    # silencedetect in the audio, never from Whisper's word gaps (see edit.py).
    jump_cut_seconds: float = 0.0
    # What counts as silence. Measured on one clean studio podcast: noise floor
    # -60 dB, speech RMS -14.5 dB; -35 dB found the same pauses as -40 without
    # picking up breaths the way -30 did. Raise it for noisier recordings.
    jump_cut_noise_db: float = -35.0

    # --- watermark ---
    # Some briefs make a visible watermark a hard requirement. Empty means no
    # overlay, which is the right default - an unrequested watermark on a
    # campaign that bans logos is a rejection.
    watermark_path: str = ""
    watermark_scale: float = 0.18  # width as a fraction of the output width
    watermark_opacity: float = 0.85
    # Corner: top-left, top-right, bottom-left, bottom-right. Default top-left
    # because the right edge is the action rail on every target platform and the
    # bottom is caption and audio-strip chrome. The insets live in render.py;
    # they are not configurable because getting them wrong silently hides the
    # thing the brief demands be visible.
    watermark_position: str = "top-left"

    # --- reframing ---
    # "face"   tracks the dominant face with a smoothed pan
    # "center" is a static centre crop
    # "split"  stacks two speakers, one above the other, both in frame
    #
    # "split" exists for briefs that require a specific person to be visible.
    # Tracking the dominant face cannot promise that: on a two-person podcast it
    # locks onto whoever the detector likes and the other person may never
    # appear. Stacking both satisfies the requirement by construction, with no
    # face recognition and no extra model. Costs one more crop+scale per clip.
    reframe_mode: str = "face"
    face_smoothing: float = 0.12  # 0..1, lower = smoother pan
    # Two faces must sit at least this far apart (as a fraction of source width)
    # before "split" believes it really found two speakers rather than one face
    # wobbling between samples. Below this it falls back to "face".
    split_min_separation: float = 0.18
    # ...and they must be roughly the same size. Separation alone is not enough:
    # a printed face in the background can pass for a second speaker. Two people
    # at one desk are photographed at one scale; a printed face is not.
    split_min_face_ratio: float = 0.6
    # Two explicit crop centres (0..1 of source width), e.g. [0.30, 0.72]. When
    # set, "split" uses them and never runs detection. Auto-detection is a
    # convenience; this is the path for a brief that genuinely requires a named
    # person on screen, because it cannot be fooled and cannot change its mind
    # between clips. Read the numbers off one frame of the source.
    split_centers: list = field(default_factory=list)

    # --- highlight selection ---
    use_gemini: bool = True
    gemini_model: str = "gemini-flash-latest"
    gemini_api_key_env: str = "GEMINI_API_KEY"
    # Tried in order when the primary runs out of quota (429) or turns out to
    # be retired (404). Each model has its OWN quota bucket - measured
    # 23 Sep 2026, when gemini-flash-latest returned 429 while gemini-3.5-flash
    # answered normally in the same second. So this multiplies the usable free
    # tier without costing anything, which is the whole point.
    #
    # Ordered by capability, because a weaker model still beats the offline
    # heuristic: the heuristic cannot read a campaign brief at all.
    gemini_model_fallbacks: list = field(default_factory=lambda: [
        "gemini-flash-latest",
        "gemini-flash-lite-latest",
    ])

    # --- scheduling ---
    # Posts per rolling 24 hours. YouTube's 100 is the documented videos.insert
    # bucket; Instagram's 25 is the conservative end of a 25-100 range;
    # Facebook's 30 is the documented Reels API cap, which is far below the
    # general Page call budget and is the one that actually binds; TikTok is
    # hand-uploaded, so the real limit is human patience.
    platform_daily_limit: dict = field(default_factory=lambda: {
        "youtube": 100, "instagram": 25, "facebook": 30, "tiktok": 10, "x": 20,
    })
    # Minutes between two posts on the same platform. Dumping a day's clips in
    # one burst reads as spam to both the platform and the audience.
    platform_min_gap_minutes: dict = field(default_factory=lambda: {
        "youtube": 30, "instagram": 45, "facebook": 30, "tiktok": 60, "x": 20,
    })
    # Local hours [start, end) in which posting is allowed. Set to [0, 24] to
    # post around the clock.
    posting_hours: list = field(default_factory=lambda: [7, 23])

    # --- youtube ---
    # Until the API project passes YouTube's compliance audit, uploads from it
    # are forced private by YouTube anyway. Requesting "public" before then
    # would only make our own records wrong. Flip this after the audit passes.
    youtube_privacy_status: str = "private"
    youtube_category_id: int = 22  # People & Blogs

    # --- meta: facebook + instagram ---
    # One app, one token, two destinations. A Development Mode app already has
    # full access to Pages and IG accounts its own admin controls, so unlike
    # YouTube there is no audit standing between this and a live post.
    meta_api_version: str = "v25.0"
    meta_upload_timeout: int = 600  # seconds for one binary upload attempt
    # Empty = use the Page stored by `publish.py meta-auth`. Set either only if
    # the account administers several Pages and the default picks the wrong one.
    facebook_page_id: str = ""
    instagram_user_id: str = ""
    # PUBLISHED posts immediately; DRAFT lands in Meta Business Suite for a
    # human to release. DRAFT is the safe setting while a campaign brief is
    # still unconfirmed.
    facebook_video_state: str = "PUBLISHED"
    # Show the Reel on the main grid as well as in the Reels tab.
    instagram_share_to_feed: bool = True
    # Instagram transcodes before it will accept a publish call. Containers
    # stay valid for 24h, so a timeout here is recoverable, not fatal.
    instagram_poll_seconds: int = 5
    instagram_processing_timeout: int = 600

    # --- campaign brief ---
    # What the clips have to comply with: required hashtags, the handle to
    # mention per platform, and any mandated call to action. Everything here is
    # enforced in code so a caption can never silently drop a requirement.
    #
    # Two keys change how selection behaves:
    #   focus - what every clip must be about
    #   avoid - subject matter the brief forbids (list of strings)
    # Setting either makes the brief *binding*: selection may no longer fall
    # back to the offline heuristic, because the heuristic cannot read a brief.
    campaign: dict = field(default_factory=dict)

    # --- housekeeping ---
    # Long sources and near-lossless intermediates fill a disk quickly.
    cleanup_work: bool = True

    def __post_init__(self) -> None:
        self.work_dir = Path(self.work_dir)
        self.output_dir = Path(self.output_dir)
        self.state_dir = Path(self.state_dir)
        self.secrets_dir = Path(self.secrets_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.secrets_dir.mkdir(parents=True, exist_ok=True)

    def daily_limit(self, platform: str) -> int:
        """Posts per rolling 24h: the API ceiling, capped by the campaign pace.

        ``platform_daily_limit`` records what the platform *allows* (measured,
        not guessed); ``[campaign].daily_per_platform`` is how fast we *choose*
        to post. Keeping them apart means lowering the pace never overwrites a
        measured quota.
        """
        limit = int(self.platform_daily_limit.get(platform, 25))
        pace = int(self.campaign.get("daily_per_platform", 0) or 0)
        if pace > 0:
            limit = min(limit, pace) if limit > 0 else pace
        return limit

    def min_gap_minutes(self, platform: str) -> int:
        return int(self.platform_min_gap_minutes.get(platform, 30))

    @property
    def gemini_api_key(self) -> str | None:
        return os.environ.get(self.gemini_api_key_env) or None

    @property
    def gemini_available(self) -> bool:
        return bool(self.use_gemini and self.gemini_api_key)

    @property
    def campaign_platforms(self) -> list[str]:
        """Platforms the campaign asks for; empty means "use the defaults"."""
        raw = self.campaign.get("platforms") or []
        if isinstance(raw, str):
            raw = [raw]
        return [str(x).strip().lower() for x in raw if str(x).strip()]

    @property
    def one_platform_per_clip(self) -> bool:
        """For briefs that accept each clip only once.

        When set, each clip is queued on exactly one platform instead of all of
        them, so the same video is never submitted twice.
        """
        return bool(self.campaign.get("one_platform_per_clip", False))

    @property
    def campaign_focus(self) -> str:
        return str(self.campaign.get("focus", "")).strip()

    @property
    def campaign_angle(self) -> str:
        """Which valid moments to prefer. A preference, never a requirement:
        focus/avoid say what the brief allows, angle says what tends to spread."""
        return str(self.campaign.get("angle", "")).strip()

    @property
    def campaign_avoid(self) -> list[str]:
        """Subject matter the brief forbids, normalised to a list."""
        raw = self.campaign.get("avoid") or []
        if isinstance(raw, str):
            raw = [raw]
        return [str(x).strip() for x in raw if str(x).strip()]

    @property
    def campaign_allowed_sources(self) -> list[str]:
        """Sources the brief permits, from an inline list and/or a file.

        Empty means unrestricted. A long list belongs in a file rather than
        inline: it keeps config.toml readable and diffs cleanly when the brief
        gains an entry.
        """
        from . import sources as _sources

        raw = self.campaign.get("allowed_sources") or []
        if isinstance(raw, str):
            raw = [raw]
        return _sources.load_allowlist(
            list(raw), self.campaign.get("allowed_sources_file"), ROOT,
        )

    @property
    def brief_is_binding(self) -> bool:
        """True when the brief constrains subject matter, not just quality.

        When this is set, a run that loses the model has lost its only way of
        honouring the brief, and must stop instead of quietly producing clips
        nobody can submit.
        """
        return bool(self.campaign_focus or self.campaign_avoid)

    @property
    def watermark_file(self) -> Path | None:
        return Path(self.watermark_path) if self.watermark_path else None

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Config":
        path = Path(path) if path else ROOT / "config.toml"
        if not path.exists():
            return cls()
        with path.open("rb") as fh:
            data = tomllib.load(fh)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**data)
