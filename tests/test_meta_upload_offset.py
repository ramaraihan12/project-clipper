"""The resume probe must survive Instagram's answer shape.

On the first real Instagram upload the send failed, the retry branch asked the
graph how many bytes had landed, and `uploaded_offset` crashed with
`AttributeError: 'str' object has no attribute 'get'`. Facebook video sessions
answer `status` as an object carrying `uploading_phase`; Instagram containers
answer it as a plain string ("IN_PROGRESS", "FINISHED"). The crash happened
inside the error handler, so it swallowed the upload error that caused it -
the failure was invisible, not just unhandled.
"""

import pytest

from clipper import meta
from clipper.config import Config


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-real-one")
    return Config(work_dir=tmp_path / "work")


def _answer(monkeypatch, payload):
    """Replace the graph read; no byte leaves this process."""
    monkeypatch.setattr(meta, "graph_get", lambda *a, **k: payload)


def test_instagram_string_status_is_not_a_crash(cfg, monkeypatch):
    """The exact payload that broke the first real IG upload."""
    _answer(monkeypatch, {"id": "10000000000000001", "status": "IN_PROGRESS",
                          "status_code": "IN_PROGRESS"})

    assert meta.uploaded_offset("10000000000000001", "token", cfg) == 0


def test_facebook_object_status_still_reports_bytes(cfg, monkeypatch):
    """The shape the function was written for must keep working."""
    _answer(monkeypatch, {"status": {"uploading_phase": {
        "status": "in_progress", "bytes_transferred": 4_194_304}}})

    assert meta.uploaded_offset("v1", "token", cfg) == 4_194_304


def test_meta_spells_transferred_both_ways(cfg, monkeypatch):
    """Meta's own docs and responses disagree; accept either spelling."""
    _answer(monkeypatch, {"status": {"uploading_phase": {
        "bytes_transfered": 128}}})

    assert meta.uploaded_offset("v1", "token", cfg) == 128


def test_missing_status_resumes_from_zero(cfg, monkeypatch):
    _answer(monkeypatch, {"id": "v1"})

    assert meta.uploaded_offset("v1", "token", cfg) == 0


def test_unparsable_byte_count_resumes_from_zero(cfg, monkeypatch):
    """Resuming at byte 0 is wasteful but correct; guessing is neither."""
    _answer(monkeypatch, {"status": {"uploading_phase": {
        "bytes_transferred": "not a number"}}})

    assert meta.uploaded_offset("v1", "token", cfg) == 0


def test_a_failed_probe_is_not_fatal(cfg, monkeypatch):
    """This runs while handling an upload error; it must not raise a second."""
    def boom(*a, **k):
        raise meta.MetaError("graph unreachable")

    monkeypatch.setattr(meta, "graph_get", boom)

    assert meta.uploaded_offset("v1", "token", cfg) == 0
