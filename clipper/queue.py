"""Scheduling queue that spaces posts inside each platform's rate limit.

Rendering is faster than any platform will accept posts. This module is the
governor: it assigns every clip a concrete posting time that respects a
per-platform daily cap, a minimum gap between posts, and an allowed hour window,
then persists the plan so publish.py only has to ask "what is due right now?".

State lives in ``state/queue.json`` and is written atomically, so an
interrupted run can never leave a half-written queue behind.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from .config import Config

STATUSES = ("pending", "posted", "failed", "skipped")

# Times that are already committed and therefore consume rate-limit budget.
_BUDGETED = ("pending", "posted")


class QueueError(RuntimeError):
    pass


@dataclass
class QueueItem:
    id: str
    job: str
    clip_index: int
    clip_path: str
    platform: str
    scheduled_at: str  # ISO 8601 with offset
    status: str = "pending"
    caption: str = ""
    hashtags: list[str] = field(default_factory=list)
    title: str = ""
    tags: list[str] = field(default_factory=list)
    manual_upload: bool = False
    posted_at: str | None = None
    url: str | None = None
    note: str | None = None

    @property
    def when(self) -> datetime:
        return datetime.fromisoformat(self.scheduled_at)


def _now() -> datetime:
    return datetime.now().astimezone().replace(microsecond=0)


def parse_when(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise QueueError(f"Cannot read '{text}' as a date/time (use ISO 8601)") from exc
    # A bare "2026-09-22 08:00" is meant as local time.
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.replace(microsecond=0)


def _shift_into_hours(t: datetime, hours: list[int]) -> datetime:
    """Move ``t`` forward into the allowed posting window."""
    if not hours or len(hours) != 2:
        return t
    start, end = int(hours[0]), int(hours[1])
    if not (0 <= start < end <= 24):
        # An unusable window would loop forever; treat it as "any hour".
        return t
    if t.hour < start:
        return t.replace(hour=start, minute=0, second=0, microsecond=0)
    if t.hour >= end:
        nxt = t + timedelta(days=1)
        return nxt.replace(hour=start, minute=0, second=0, microsecond=0)
    return t


def _next_slot(taken: list[datetime], earliest: datetime,
               daily_limit: int, gap_minutes: int, hours: list[int]) -> datetime:
    """First time at or after ``earliest`` that satisfies every constraint."""
    taken = sorted(taken)
    gap = timedelta(minutes=max(0, gap_minutes))
    day = timedelta(hours=24)
    t = earliest

    # Each branch moves ``t`` strictly forward, so this terminates.
    for _ in range(10_000):
        shifted = _shift_into_hours(t, hours)
        if shifted != t:
            t = shifted
            continue
        if taken and gap and t < taken[-1] + gap:
            t = taken[-1] + gap
            continue
        window = [x for x in taken if x > t - day]
        if daily_limit > 0 and len(window) >= daily_limit:
            # Wait until the oldest post in the trailing 24h leaves the window.
            t = min(window) + day + timedelta(seconds=1)
            continue
        return t

    raise QueueError("Could not find a free slot; check the rate-limit settings")


@dataclass
class Queue:
    path: Path
    items: list[QueueItem] = field(default_factory=list)

    # -- persistence -------------------------------------------------------

    @classmethod
    def load(cls, cfg: Config) -> "Queue":
        path = cfg.state_dir / "queue.json"
        if not path.exists():
            return cls(path=path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(path=path, items=[QueueItem(**i) for i in data.get("items", [])])

    def save(self) -> None:
        self.items.sort(key=lambda i: (i.scheduled_at, i.platform, i.clip_index))
        payload = {
            "updated_at": _now().isoformat(timespec="seconds"),
            "items": [asdict(i) for i in self.items],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a sibling temp file, then replace: a crash mid-write leaves
        # the previous queue intact instead of a truncated file.
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # -- queries -----------------------------------------------------------

    def by_id(self, item_id: str) -> QueueItem | None:
        for i in self.items:
            if i.id == item_id:
                return i
        return None

    def filter(self, status: str | None = None, platform: str | None = None,
               job: str | None = None) -> list[QueueItem]:
        out = self.items
        if status:
            out = [i for i in out if i.status == status]
        if platform:
            out = [i for i in out if i.platform == platform.lower()]
        if job:
            out = [i for i in out if i.job == job]
        return out

    def due(self, platform: str | None = None, now: datetime | None = None) -> list[QueueItem]:
        moment = now or _now()
        return [
            i for i in self.filter(status="pending", platform=platform)
            if i.when <= moment
        ]

    # -- mutations ---------------------------------------------------------

    def add_job(self, meta: dict, cfg: Config,
                start_at: datetime | None = None) -> list[QueueItem]:
        """Schedule every clip of a job across every platform in ``meta``."""
        job = str(meta.get("job", "")).strip()
        if not job:
            raise QueueError("metadata has no job name")

        platforms = meta.get("platforms", [])
        earliest = start_at or _now()

        if cfg.one_platform_per_clip:
            return self._add_job_spread(meta, job, platforms, earliest, cfg)

        added: list[QueueItem] = []

        # Budget is per platform, so plan one platform fully before the next.
        for platform in platforms:
            taken = [
                i.when for i in self.items
                if i.platform == platform and i.status in _BUDGETED
            ]
            limit = cfg.daily_limit(platform)
            gap = cfg.min_gap_minutes(platform)

            for clip in meta.get("clips", []):
                payload = clip.get("platforms", {}).get(platform)
                if payload is None:
                    continue
                item_id = f"{job}:{clip['index']:02d}:{platform}"
                if self.by_id(item_id) is not None:
                    continue  # already queued; re-running add must not duplicate

                slot = _next_slot(taken, earliest, limit, gap, cfg.posting_hours)
                item = QueueItem(
                    id=item_id,
                    job=job,
                    clip_index=int(clip["index"]),
                    clip_path=str(clip.get("path", "")),
                    platform=platform,
                    scheduled_at=slot.isoformat(timespec="seconds"),
                    caption=payload.get("caption", ""),
                    hashtags=list(payload.get("hashtags", [])),
                    title=payload.get("title", ""),
                    tags=list(payload.get("tags", [])),
                    manual_upload=bool(payload.get("manual_upload", False)),
                )
                self.items.append(item)
                added.append(item)
                taken.append(slot)

        return added

    def _add_job_spread(self, meta: dict, job: str, platforms: list[str],
                        earliest: datetime, cfg: Config) -> list[QueueItem]:
        """Queue each clip on exactly one platform.

        For briefs that accept a clip only once. Each clip goes to whichever
        platform has the earliest free slot, which alternates platforms and
        keeps every one of them at its daily pace.
        """
        taken = {
            p: [i.when for i in self.items
                if i.platform == p and i.status in _BUDGETED]
            for p in platforms
        }
        # A clip already pending or posted anywhere is spoken for. Skipped and
        # failed ones are not, so a clip dropped on one platform can be retried.
        assigned = {
            i.clip_index for i in self.items
            if i.job == job and i.status in _BUDGETED
        }
        added: list[QueueItem] = []

        for clip in meta.get("clips", []):
            index = int(clip["index"])
            if index in assigned:
                continue
            options = []
            for order, platform in enumerate(platforms):
                payload = clip.get("platforms", {}).get(platform)
                if payload is None:
                    continue
                if self.by_id(f"{job}:{index:02d}:{platform}") is not None:
                    continue  # this pairing was tried and dropped; don't revive it
                slot = _next_slot(taken[platform], earliest,
                                  cfg.daily_limit(platform),
                                  cfg.min_gap_minutes(platform),
                                  cfg.posting_hours)
                options.append((slot, order, platform, payload))
            if not options:
                continue

            slot, _, platform, payload = min(options, key=lambda o: (o[0], o[1]))
            item = QueueItem(
                id=f"{job}:{index:02d}:{platform}",
                job=job,
                clip_index=index,
                clip_path=str(clip.get("path", "")),
                platform=platform,
                scheduled_at=slot.isoformat(timespec="seconds"),
                caption=payload.get("caption", ""),
                hashtags=list(payload.get("hashtags", [])),
                title=payload.get("title", ""),
                tags=list(payload.get("tags", [])),
                manual_upload=bool(payload.get("manual_upload", False)),
            )
            self.items.append(item)
            added.append(item)
            taken[platform].append(slot)
            assigned.add(index)

        return added

    def mark(self, item_id: str, status: str,
             url: str | None = None, note: str | None = None) -> QueueItem:
        if status not in STATUSES:
            raise QueueError(f"Unknown status '{status}'. Use: {', '.join(STATUSES)}")
        item = self.by_id(item_id)
        if item is None:
            raise QueueError(f"No queue item with id '{item_id}'")
        item.status = status
        item.posted_at = _now().isoformat(timespec="seconds") if status == "posted" else None
        if url is not None:
            item.url = url
        if note is not None:
            item.note = note
        return item

    def remove_job(self, job: str, pending_only: bool = True) -> int:
        before = len(self.items)
        self.items = [
            i for i in self.items
            if not (i.job == job and (i.status == "pending" or not pending_only))
        ]
        return before - len(self.items)
