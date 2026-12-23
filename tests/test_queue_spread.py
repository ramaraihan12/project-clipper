"""One clip, one platform.

Some briefs accept each clip only once. By default `schedule.py add` queues
every clip on every platform; `one_platform_per_clip` spreads them instead.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from clipper.config import Config
from clipper.queue import Queue, QueueItem

LOCAL = timezone(timedelta(hours=7))
START = datetime(2026, 9, 24, 6, 0, tzinfo=LOCAL)


def _cfg(tmp_path: Path, **campaign) -> Config:
    return Config(
        work_dir=tmp_path / "work", output_dir=tmp_path / "out",
        state_dir=tmp_path / "state", secrets_dir=tmp_path / "secrets",
        posting_hours=[7, 12],
        platform_daily_limit={"instagram": 100, "tiktok": 10},
        platform_min_gap_minutes={"instagram": 45, "tiktok": 60},
        campaign={"one_platform_per_clip": True, "daily_per_platform": 1, **campaign},
    )


def _meta(job: str, n: int) -> dict:
    payload = {"caption": "c", "hashtags": ["#ExampleBrand"]}
    return {
        "job": job,
        "platforms": ["instagram", "tiktok"],
        "clips": [
            {"index": i, "path": f"{i}.mp4",
             "platforms": {"instagram": dict(payload),
                           "tiktok": dict(payload, manual_upload=True)}}
            for i in range(1, n + 1)
        ],
    }


def test_each_clip_lands_on_exactly_one_platform(tmp_path: Path) -> None:
    q = Queue(path=tmp_path / "q.json")
    added = q.add_job(_meta("j", 4), _cfg(tmp_path), start_at=START)
    assert len(added) == 4
    assert sorted(i.clip_index for i in added) == [1, 2, 3, 4]


def test_platforms_alternate_at_one_per_day(tmp_path: Path) -> None:
    q = Queue(path=tmp_path / "q.json")
    added = q.add_job(_meta("j", 4), _cfg(tmp_path), start_at=START)
    for platform in ("instagram", "tiktok"):
        days = sorted(i.when.date() for i in added if i.platform == platform)
        assert len(days) == 2
        assert len(set(days)) == 2, f"{platform} got two posts on one day"


def test_pace_never_overwrites_measured_quota(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.platform_daily_limit["instagram"] == 100
    assert cfg.daily_limit("instagram") == 1


def test_clip_already_posted_elsewhere_is_not_requeued(tmp_path: Path) -> None:
    q = Queue(path=tmp_path / "q.json")
    q.items.append(QueueItem(
        id="j:01:tiktok", job="j", clip_index=1, clip_path="1.mp4",
        platform="tiktok", scheduled_at=START.isoformat(), status="posted",
    ))
    added = q.add_job(_meta("j", 2), _cfg(tmp_path), start_at=START)
    assert [i.clip_index for i in added] == [2]


def test_skipped_pairing_is_not_revived(tmp_path: Path) -> None:
    """A clip dropped on one platform may go to another, never back."""
    q = Queue(path=tmp_path / "q.json")
    q.items.append(QueueItem(
        id="j:01:instagram", job="j", clip_index=1, clip_path="1.mp4",
        platform="instagram", scheduled_at=START.isoformat(), status="skipped",
    ))
    added = q.add_job(_meta("j", 1), _cfg(tmp_path), start_at=START)
    assert [(i.clip_index, i.platform) for i in added] == [(1, "tiktok")]
