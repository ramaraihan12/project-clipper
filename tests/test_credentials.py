"""Credentials must not reach the console, the queue file or other accounts."""

from __future__ import annotations

import os
import stat
import types

import pytest

from clipper import meta
from clipper.config import Config, write_private


class _NetworkError(Exception):
    pass


def test_network_failure_does_not_print_the_token(monkeypatch, tmp_path, capsys):
    """requests puts the whole URL, query string included, in its exceptions.

    publish.py stores the error text in state/queue.json, so a dropped
    connection used to write the access token there.
    """
    def dropped(method, url, params=None, **_):
        raise _NetworkError(f"Max retries exceeded with url: {url}?{params}")

    monkeypatch.setattr(meta, "_requests", lambda: types.SimpleNamespace(
        request=dropped, RequestException=_NetworkError))
    monkeypatch.setattr(meta.time, "sleep", lambda _s: None)
    cfg = Config(secrets_dir=tmp_path / "s")

    with pytest.raises(meta.MetaError) as caught:
        meta.graph_get("me/accounts", cfg, {"access_token": "TOKEN-VALUE",
                                            "client_secret": "SECRET-VALUE"})

    out = capsys.readouterr()
    for text in (str(caught.value), out.out, out.err):
        assert "TOKEN-VALUE" not in text and "SECRET-VALUE" not in text
    assert "_NetworkError" in str(caught.value)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_token_file_is_readable_by_its_owner_only(tmp_path):
    path = tmp_path / "secrets" / "token.json"
    write_private(path, "one")
    path.chmod(0o644)
    write_private(path, "two")
    assert path.read_text(encoding="utf-8") == "two"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
