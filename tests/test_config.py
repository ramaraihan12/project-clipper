"""Config loading tests.

These exist because of a silent failure: the Meta settings once sat below
`[platform_min_gap_minutes]` in config.toml, so every key in them became a
member of that table instead of a top-level key. `Config` never saw them, and
`facebook_video_state` stayed at its dataclass default of "PUBLISHED" no matter
what the file said -- silently disabling the DRAFT safeguard.

Nothing raised: `platform_min_gap_minutes` is a legitimate key, so the
`unknown = set(data) - known` guard in `Config.load` saw nothing wrong, and the
consumers use `.get(platform, default)`, so the stray keys were ignored rather
than fatal.

The tests below target that whole class of bug, not just the one instance.
"""

from __future__ import annotations

import tomllib
from dataclasses import fields
from pathlib import Path

import pytest

from clipper.config import Config

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.example.toml"

# The only keys that may appear in the per-platform tables. Anything else is a
# top-level setting that drifted below a [table] header.
PLATFORMS = {"youtube", "instagram", "facebook", "tiktok", "x"}

# Tables whose contents are keyed by platform name.
PLATFORM_TABLES = ("platform_daily_limit", "platform_min_gap_minutes")


@pytest.fixture(scope="module")
def raw() -> dict:
    """The example config parsed as-is, without going through Config."""
    with CONFIG_PATH.open("rb") as fh:
        return tomllib.load(fh)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config.load(CONFIG_PATH)


def test_config_file_exists() -> None:
    assert CONFIG_PATH.exists(), f"missing {CONFIG_PATH}"


def test_example_config_loads(cfg: Config) -> None:
    """The config a new user copies must load without raising."""
    assert isinstance(cfg, Config)


def test_every_top_level_key_is_a_known_field(raw: dict) -> None:
    """Guards the `unknown` check from the other direction.

    `Config.load` already raises on unknown top-level keys. This asserts the
    same thing directly so the failure message names the key.
    """
    known = {f.name for f in fields(Config)}
    assert set(raw) <= known, f"unknown top-level keys: {sorted(set(raw) - known)}"


@pytest.mark.parametrize("table", PLATFORM_TABLES)
def test_platform_tables_contain_only_platform_names(raw: dict, table: str) -> None:
    """The actual regression test.

    A top-level setting written below a [table] header silently becomes a
    member of that table. Since every legitimate member of these tables is a
    platform name, any other key means a setting drifted and is being ignored.
    """
    strays = set(raw.get(table, {})) - PLATFORMS
    assert not strays, (
        f"[{table}] contains non-platform keys {sorted(strays)}. "
        "These are top-level settings that fell below a [table] header in "
        "the file and are being silently ignored by Config.load. Move them "
        "above every [table] header."
    )


@pytest.mark.parametrize("table", PLATFORM_TABLES)
def test_platform_table_values_are_ints(cfg: Config, table: str) -> None:
    for platform, value in getattr(cfg, table).items():
        assert isinstance(value, int) and not isinstance(value, bool), (
            f"[{table}].{platform} = {value!r} is not an int"
        )


def test_hand_edited_keys_reach_the_dataclass(raw: dict, cfg: Config) -> None:
    """Every scalar a human wrote at top level must survive into Config.

    This is the assertion that would have caught the original bug: the file said
    DRAFT while `Config.facebook_video_state` said PUBLISHED.
    """
    for key, want in raw.items():
        if isinstance(want, dict):  # tables are checked separately
            continue
        got = getattr(cfg, key)
        assert got == want, f"the file has {key}={want!r} but Config has {got!r}"


def test_meta_settings_are_top_level(raw: dict) -> None:
    """The settings that were misplaced, named explicitly.

    A generic check can be satisfied by deleting the keys; this one fails if
    they go missing as well as if they drift.
    """
    for key in (
        "facebook_video_state",
        "instagram_share_to_feed",
        "instagram_processing_timeout",
    ):
        assert key in raw, (
            f"{key} is not a top-level key in the file. Either it was "
            "removed or it drifted below a [table] header."
        )


def test_example_config_carries_no_account_ids(cfg: Config) -> None:
    """Ids belong in a private config.toml, never in the example."""
    assert cfg.facebook_page_id == ""
    assert cfg.instagram_user_id == ""


def test_nothing_goes_public_by_default(cfg: Config) -> None:
    """Whoever copies the example has to ask for a public post."""
    assert cfg.youtube_privacy_status == "private"
    assert cfg.facebook_video_state == "DRAFT"


def test_posting_hours_is_a_sane_range(cfg: Config) -> None:
    hours = cfg.posting_hours
    assert len(hours) == 2, f"posting_hours={hours!r} must be [start, end]"
    start, end = hours
    assert 0 <= start < end <= 24, f"posting_hours={hours!r} is not a valid range"


def test_defaults_load_when_file_is_absent(tmp_path: Path) -> None:
    """A missing config must fall back to defaults, not crash."""
    cfg = Config.load(tmp_path / "does-not-exist.toml")
    assert cfg.facebook_video_state == "PUBLISHED"  # the dataclass default


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    """The guard that did not fire for the real bug still fires for typos."""
    bad = tmp_path / "config.toml"
    bad.write_text('facebook_vidoe_state = "DRAFT"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        Config.load(bad)


def test_misplaced_setting_is_caught(tmp_path: Path) -> None:
    """Reproduces the original bug in miniature, and proves the check catches it.

    Without the platform-table assertion this file loads cleanly and
    facebook_video_state silently stays PUBLISHED.
    """
    bad = tmp_path / "config.toml"
    bad.write_text(
        "[platform_min_gap_minutes]\n"
        "youtube = 30\n"
        'facebook_video_state = "DRAFT"\n',
        encoding="utf-8",
    )
    cfg = Config.load(bad)
    # The bug: the file says DRAFT, the config says PUBLISHED, nothing raised.
    assert cfg.facebook_video_state == "PUBLISHED"

    with bad.open("rb") as fh:
        raw = tomllib.load(fh)
    strays = set(raw["platform_min_gap_minutes"]) - PLATFORMS
    assert strays == {"facebook_video_state"}
