"""Shared Meta Graph API plumbing for the Facebook and Instagram publishers.

Both destinations sit behind the same app, the same token and the same upload
host, so the transport lives here and the two publisher modules only describe
the shape of their own requests.

Token model, and why it looks like this
---------------------------------------
Meta has no desktop loopback flow worth using while the app is in Development
Mode: Facebook Login wants a registered HTTPS redirect URI, which we do not
have and do not want to pay for. The documented path for an app acting on its
own owner's assets is to take a short-lived User token from the Graph API
Explorer and exchange it server-side for a long-lived one.

That gives a two-step ladder:

* short-lived User token  - hours, pasted in once by hand
* long-lived User token   - ~60 days, obtained via ``fb_exchange_token``
* Page access token       - derived from the long-lived User token and, per
                            Meta's documentation, carries no expiry of its own

So the Page token is what actually does the publishing, and it keeps working
after the User token lapses. ``meta-refresh`` exists for the case where it does
not: revoked permissions, a password change, a new Page.

Nothing here ever prints a token. ``whoami`` reports ids, names and expiry.
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

from .config import Config, write_private

GRAPH_HOST = "https://graph.facebook.com"
RUPLOAD_HOST = "https://rupload.facebook.com"

# Permissions the publishers need. Requested once in the Graph API Explorer.
#   pages_show_list / pages_read_engagement / pages_manage_posts
#       -> list the Page, read it, publish a Reel to it
#   instagram_basic / instagram_content_publish
#       -> resolve the linked IG professional account and publish to it
#   business_management
#       -> required when the Page sits in a Business portfolio
SCOPES = [
    "pages_show_list",
    "pages_read_engagement",
    "pages_manage_posts",
    "instagram_basic",
    "instagram_content_publish",
    "business_management",
]

# Graph error codes worth retrying. 1/2 are transient platform faults, 4/17/32
# and 613 are rate limiting, 341 is an app-level throttle.
_RETRIABLE_CODES = {1, 2, 4, 17, 32, 341, 613}
_RETRIABLE_STATUS = (429, 500, 502, 503, 504)
_MAX_ATTEMPTS = 5


class MetaError(RuntimeError):
    pass


class MetaAuthError(MetaError):
    """Raised when credentials are missing or no longer usable."""


# --------------------------------------------------------------------------
# credential files
# --------------------------------------------------------------------------


def app_path(cfg: Config) -> Path:
    return cfg.secrets_dir / "meta_app.json"


def token_path(cfg: Config) -> Path:
    return cfg.secrets_dir / "meta_token.json"


def app_credentials(cfg: Config) -> tuple[str, str]:
    path = app_path(cfg)
    if not path.exists():
        raise MetaAuthError(
            f"Missing {path}.\n"
            'Create it with: {"app_id": "...", "app_secret": "..."}\n'
            "Both values are on the Meta app dashboard under App settings > Basic."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    app_id = str(data.get("app_id", "")).strip()
    app_secret = str(data.get("app_secret", "")).strip()
    if not app_id or not app_secret:
        raise MetaAuthError(f"{path} needs both 'app_id' and 'app_secret'")
    return app_id, app_secret


def load_tokens(cfg: Config) -> dict | None:
    path = token_path(cfg)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_tokens(cfg: Config, data: dict) -> Path:
    path = token_path(cfg)
    data["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    write_private(path, json.dumps(data, ensure_ascii=False, indent=2))
    return path


def revoke(cfg: Config) -> bool:
    """Delete the stored tokens. Access itself is revoked in Meta settings."""
    path = token_path(cfg)
    if path.exists():
        path.unlink()
        return True
    return False


# --------------------------------------------------------------------------
# transport
# --------------------------------------------------------------------------


def _requests():
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - environment problem
        raise MetaError(
            "The 'requests' package is required for Meta publishing.\n"
            "Install it with: pip install requests"
        ) from exc
    return requests


def _describe_error(payload: dict, status: int) -> tuple[str, int, bool]:
    """Return (message, code, retriable) for a Graph error body."""
    err = payload.get("error", {}) if isinstance(payload, dict) else {}
    code = int(err.get("code", 0) or 0)
    message = str(err.get("message", "")) or f"HTTP {status}"
    subcode = err.get("error_subcode")
    trace = err.get("fbtrace_id")
    detail = str(err.get("error_user_msg", "")).strip()
    if detail and detail not in message:
        message = f"{message} - {detail}"
    if subcode:
        message = f"{message} (subcode {subcode})"
    if trace:
        message = f"{message} [trace {trace}]"
    retriable = bool(err.get("is_transient")) or code in _RETRIABLE_CODES
    return message, code, retriable


def _sleep_for(attempt: int) -> float:
    delay = min(2 ** attempt + random.random(), 60)
    time.sleep(delay)
    return delay


def request(method: str, url: str, cfg: Config, *, params: dict | None = None,
            data: dict | None = None, headers: dict | None = None,
            body: bytes | None = None, timeout: int = 180,
            label: str = "") -> dict:
    """One Graph/rupload call with backoff on transient failures.

    Returns the decoded JSON body. Raises ``MetaError`` with the message Meta
    actually gave us - those messages are specific and worth surfacing intact
    rather than flattening into "request failed".
    """
    requests = _requests()
    attempt = 0

    while True:
        try:
            resp = requests.request(
                method, url, params=params, headers=headers, timeout=timeout,
                # Raw bytes and form fields are mutually exclusive: an upload
                # sends a body, every other call sends form fields.
                data=body if body is not None else data,
            )
        except requests.RequestException as exc:
            if attempt < _MAX_ATTEMPTS:
                attempt += 1
                delay = _sleep_for(attempt)
                print(f"      ! network error ({type(exc).__name__}); "
                      f"retry {attempt}/{_MAX_ATTEMPTS} in {delay:.1f}s")
                continue
            # Never the exception text: requests puts the full URL in it, and
            # for a GET that includes access_token and client_secret.
            raise MetaError(f"{label or url}: {type(exc).__name__}") from None

        try:
            payload = resp.json()
        except ValueError:
            payload = {}

        if resp.ok and "error" not in payload:
            return payload

        message, code, retriable = _describe_error(payload, resp.status_code)
        if (retriable or resp.status_code in _RETRIABLE_STATUS) and attempt < _MAX_ATTEMPTS:
            attempt += 1
            delay = _sleep_for(attempt)
            print(f"      ! {message}; retry {attempt}/{_MAX_ATTEMPTS} in {delay:.1f}s")
            continue

        # 190 = invalid/expired token. That is not a bug in the call, it is a
        # credential that needs renewing, so say exactly that.
        if code == 190:
            raise MetaAuthError(
                f"{message}\nThe stored token is no longer valid. "
                "Run: python publish.py meta-auth"
            )
        raise MetaError(f"{label or url}: {message}")


def graph_get(path: str, cfg: Config, params: dict, label: str = "") -> dict:
    url = f"{GRAPH_HOST}/{cfg.meta_api_version}/{path.lstrip('/')}"
    return request("GET", url, cfg, params=params, label=label or f"GET {path}")


def graph_post(path: str, cfg: Config, data: dict, label: str = "") -> dict:
    url = f"{GRAPH_HOST}/{cfg.meta_api_version}/{path.lstrip('/')}"
    return request("POST", url, cfg, data=data, label=label or f"POST {path}")


# --------------------------------------------------------------------------
# authorisation
# --------------------------------------------------------------------------


def exchange_long_lived(short_token: str, cfg: Config) -> dict:
    """Trade a short-lived User token for one that lasts ~60 days."""
    app_id, app_secret = app_credentials(cfg)
    payload = graph_get("oauth/access_token", cfg, {
        "grant_type": "fb_exchange_token",
        "client_id": app_id,
        "client_secret": app_secret,
        "fb_exchange_token": short_token,
    }, label="token exchange")

    token = payload.get("access_token", "")
    if not token:
        raise MetaAuthError("Exchange returned no access_token")

    expires_in = int(payload.get("expires_in", 0) or 0)
    expires_at = (
        (datetime.now().astimezone() + timedelta(seconds=expires_in))
        .isoformat(timespec="seconds")
        if expires_in else ""
    )
    return {"access_token": token, "expires_at": expires_at}


def discover_pages(user_token: str, cfg: Config) -> list[dict]:
    """List the Pages this token administers, with their IG accounts."""
    payload = graph_get("me/accounts", cfg, {
        "access_token": user_token,
        "fields": "id,name,access_token,instagram_business_account{id,username}",
        "limit": 100,
    }, label="list pages")

    pages = []
    for entry in payload.get("data", []):
        ig = entry.get("instagram_business_account") or {}
        pages.append({
            "id": str(entry.get("id", "")),
            "name": str(entry.get("name", "")),
            "access_token": str(entry.get("access_token", "")),
            "instagram_user_id": str(ig.get("id", "")),
            "instagram_username": str(ig.get("username", "")),
        })
    return pages


def authorize(cfg: Config, short_token: str) -> dict:
    """Full setup: exchange, discover Pages, persist. Returns the store."""
    short_token = short_token.strip()
    if not short_token:
        raise MetaAuthError("No token given")

    app_id, _ = app_credentials(cfg)

    print("  exchanging for a long-lived user token...")
    long_lived = exchange_long_lived(short_token, cfg)

    print("  looking up Pages and linked Instagram accounts...")
    pages = discover_pages(long_lived["access_token"], cfg)
    if not pages:
        raise MetaAuthError(
            "This token administers no Pages.\n"
            "Check that the token was generated with pages_show_list and that "
            "you are an admin of the Page."
        )

    previous = load_tokens(cfg) or {}
    default_page = cfg.facebook_page_id or previous.get("default_page_id") or pages[0]["id"]
    if not any(p["id"] == default_page for p in pages):
        default_page = pages[0]["id"]

    store = {
        "app_id": app_id,
        "user_token": long_lived["access_token"],
        "user_token_expires_at": long_lived["expires_at"],
        "pages": pages,
        "default_page_id": default_page,
    }
    save_tokens(cfg, store)
    return store


def refresh(cfg: Config) -> dict:
    """Re-run the exchange and Page lookup using the stored User token."""
    store = load_tokens(cfg)
    if not store or not store.get("user_token"):
        raise MetaAuthError("Nothing stored yet. Run: python publish.py meta-auth")
    long_lived = exchange_long_lived(store["user_token"], cfg)
    store["user_token"] = long_lived["access_token"]
    store["user_token_expires_at"] = long_lived["expires_at"]
    store["pages"] = discover_pages(long_lived["access_token"], cfg) or store["pages"]
    save_tokens(cfg, store)
    return store


# --------------------------------------------------------------------------
# resolving a target
# --------------------------------------------------------------------------


def _store(cfg: Config) -> dict:
    store = load_tokens(cfg)
    if not store:
        raise MetaAuthError(
            f"No Meta credentials at {token_path(cfg)}.\n"
            "Run: python publish.py meta-auth"
        )
    return store


def page(cfg: Config, page_id: str | None = None) -> dict:
    """Return the Page entry to publish to, with its access token."""
    store = _store(cfg)
    wanted = (page_id or cfg.facebook_page_id or store.get("default_page_id") or "").strip()
    pages = store.get("pages", [])
    if not pages:
        raise MetaAuthError("No Pages stored. Run: python publish.py meta-auth")

    if not wanted:
        return pages[0]
    for entry in pages:
        if entry["id"] == wanted or entry["name"].lower() == wanted.lower():
            return entry

    known = ", ".join(f"{p['name']} ({p['id']})" for p in pages)
    raise MetaAuthError(f"No stored Page matching '{wanted}'. Known: {known}")


def instagram_account(cfg: Config, page_id: str | None = None) -> tuple[str, str]:
    """Return (ig_user_id, page_access_token) for the linked IG account."""
    entry = page(cfg, page_id)
    override = cfg.instagram_user_id.strip()
    ig_id = override or entry.get("instagram_user_id", "")
    if not ig_id:
        raise MetaAuthError(
            f"Page '{entry['name']}' has no linked Instagram professional account.\n"
            "In the Facebook Page settings, link an Instagram account that is set "
            "to Professional, then re-run: python publish.py meta-auth"
        )
    return ig_id, entry["access_token"]


# --------------------------------------------------------------------------
# uploads
# --------------------------------------------------------------------------


def uploaded_offset(node_id: str, token: str, cfg: Config) -> int:
    """Bytes the upload host already holds, for resuming after a failure."""
    try:
        payload = graph_get(node_id, cfg, {
            "access_token": token,
            "fields": "status,status_code",
        }, label="upload status")
    except MetaError:
        return 0
    # Facebook video sessions answer with a status object; Instagram containers
    # answer with a plain string ("IN_PROGRESS", "FINISHED"). Only the former
    # carries a byte count, so anything else means "resume from zero".
    status = payload.get("status")
    if not isinstance(status, dict):
        return 0
    phase = status.get("uploading_phase") or {}
    # Meta spells this both ways across its own docs and responses.
    for key in ("bytes_transferred", "bytes_transfered"):
        if key in phase:
            try:
                return int(phase[key])
            except (TypeError, ValueError):
                return 0
    return 0


def upload_file(upload_url: str, token: str, video_path: Path, cfg: Config,
                node_id: str = "") -> dict:
    """Send the clip to rupload.facebook.com, resuming if a send dies.

    Note the two deliberate differences from every other call in this module:
    the host is the upload host, and the Authorization header is ``OAuth``,
    not ``Bearer``. Both are what Meta documents; neither is a typo.
    """
    if not video_path.exists():
        raise MetaError(f"No such file: {video_path}")

    size = video_path.stat().st_size
    if size == 0:
        raise MetaError(f"{video_path} is empty")

    offset = 0
    attempt = 0
    while True:
        with video_path.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read()

        headers = {
            "Authorization": f"OAuth {token}",
            "offset": str(offset),
            "file_size": str(size),
            "Content-Type": "application/octet-stream",
        }
        try:
            payload = request("POST", upload_url, cfg, headers=headers, body=chunk,
                              timeout=cfg.meta_upload_timeout, label="video upload")
        except MetaAuthError:
            raise
        except MetaError as exc:
            if attempt >= _MAX_ATTEMPTS or not node_id:
                raise
            attempt += 1
            resumed = uploaded_offset(node_id, token, cfg)
            if resumed <= offset and attempt > 2:
                raise MetaError(f"upload stalled at byte {offset}: {exc}") from exc
            offset = resumed
            delay = _sleep_for(attempt)
            print(f"      ! upload interrupted; resuming at byte {offset} "
                  f"in {delay:.1f}s ({attempt}/{_MAX_ATTEMPTS})")
            continue

        if not payload.get("success", True):
            raise MetaError(f"upload rejected: {payload}")
        return payload


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------


def whoami(cfg: Config) -> dict | None:
    """Describe the stored credentials without revealing any token."""
    store = load_tokens(cfg)
    if not store:
        return None
    expires = store.get("user_token_expires_at", "")
    days_left = None
    if expires:
        try:
            delta = datetime.fromisoformat(expires) - datetime.now().astimezone()
            days_left = max(0, delta.days)
        except ValueError:
            pass
    return {
        "path": str(token_path(cfg)),
        "app_id": store.get("app_id", ""),
        "user_token_expires_at": expires,
        "user_token_days_left": days_left,
        "default_page_id": store.get("default_page_id", ""),
        "pages": [
            {
                "id": p["id"],
                "name": p["name"],
                "has_token": bool(p.get("access_token")),
                "instagram_user_id": p.get("instagram_user_id", ""),
                "instagram_username": p.get("instagram_username", ""),
            }
            for p in store.get("pages", [])
        ],
        "updated_at": store.get("updated_at", ""),
    }
