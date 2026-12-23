#!/usr/bin/env python
"""Publish queued clips through official platform APIs.

YouTube (Google OAuth):
    python publish.py auth                 # one-time Google consent flow
    python publish.py whoami               # show the stored token (no secrets)
    python publish.py revoke               # delete the local token

Facebook + Instagram (one Meta app, one token):
    python publish.py meta-auth            # exchange a short-lived user token
    python publish.py meta-whoami          # show Pages and IG accounts found
    python publish.py meta-refresh         # renew before the ~60 day expiry
    python publish.py meta-limits          # remaining Instagram 24h quota
    python publish.py meta-revoke          # delete the local token

Publishing:
    python publish.py youtube --due        # upload everything YouTube-due now
    python publish.py facebook --due
    python publish.py instagram --due
    python publish.py due                  # every automated platform at once
    python publish.py <platform> <item-id> # one specific queue item

Status:
    python publish.py status <video-id>        # YouTube
    python publish.py fb-status <video-id>     # Facebook Reel
    python publish.py ig-resume <container-id> # finish a stuck IG container

TikTok stays manual via `schedule.py export tiktok`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from clipper import facebook, instagram, meta, youtube
from clipper.config import Config
from clipper.meta import MetaAuthError, MetaError
from clipper.queue import Queue, QueueError
from clipper.youtube import YouTubeError

# Platforms this CLI can publish to without a human in the loop.
AUTOMATED = ("youtube", "facebook", "instagram")


# --------------------------------------------------------------------------
# youtube auth
# --------------------------------------------------------------------------


def cmd_auth(args, cfg: Config) -> int:
    creds = youtube.authorize(cfg, force=args.force)
    info = youtube.token_info(cfg)
    print("\nAuthorised.")
    print(f"  scopes        : {', '.join(info['scopes'])}")
    print(f"  refresh token : {'yes' if info['has_refresh_token'] else 'no'}")
    print(f"  stored at     : {info['path']}")
    print("\nRevoke any time at https://myaccount.google.com/permissions")
    return 0 if creds else 1


def cmd_whoami(args, cfg: Config) -> int:
    info = youtube.token_info(cfg)
    if info is None:
        print("No stored token. Run: python publish.py auth")
        return 2
    print(f"token    : {info['path']}")
    print(f"scopes   : {', '.join(info['scopes'])}")
    print(f"refresh  : {'yes' if info['has_refresh_token'] else 'no'}")
    print(f"expiry   : {info['expiry'] or '(unknown)'}")
    return 0


def cmd_revoke(args, cfg: Config) -> int:
    removed = youtube.revoke(cfg)
    print("Local token deleted." if removed else "No local token to delete.")
    print("Also revoke the app's access at https://myaccount.google.com/permissions")
    return 0


# --------------------------------------------------------------------------
# meta auth
# --------------------------------------------------------------------------


def _read_short_token(args) -> str:
    """Get the pasted token without putting it in the shell history."""
    if args.token:
        return args.token.strip()

    from_env = os.environ.get("META_USER_TOKEN", "").strip()
    if from_env:
        print("  using META_USER_TOKEN from the environment")
        return from_env

    print(
        "\nGenerate a short-lived User token first:\n"
        "  1. open https://developers.facebook.com/tools/explorer/\n"
        "  2. pick your app, then 'Get User Access Token'\n"
        "  3. tick these permissions:\n"
        f"     {', '.join(meta.SCOPES)}\n"
        "  4. copy the token\n\n"
        "It is not echoed as you paste it."
    )
    import getpass

    return getpass.getpass("Short-lived user token: ").strip()


def cmd_meta_auth(args, cfg: Config) -> int:
    token = _read_short_token(args)
    if not token:
        print("No token given.", file=sys.stderr)
        return 1

    store = meta.authorize(cfg, token)

    print("\nAuthorised.")
    print(f"  stored at : {meta.token_path(cfg)}")
    expires = store.get("user_token_expires_at", "")
    print(f"  user token expires : {expires or '(unknown)'}")
    print(f"\n  {len(store['pages'])} Page(s):")
    for p in store["pages"]:
        mark = "*" if p["id"] == store["default_page_id"] else " "
        ig = (f"IG @{p['instagram_username']} ({p['instagram_user_id']})"
              if p["instagram_user_id"] else "no linked Instagram account")
        print(f"   {mark} {p['name']} ({p['id']}) - {ig}")
    print("\n  * = default target. Override with --page or facebook_page_id in config.toml")

    if not any(p["instagram_user_id"] for p in store["pages"]):
        print(
            "\n  NOTE: no Instagram account is linked to any Page. Instagram "
            "publishing will not work until one is linked and set to "
            "Professional, then meta-auth is re-run."
        )
    return 0


def cmd_meta_whoami(args, cfg: Config) -> int:
    info = meta.whoami(cfg)
    if info is None:
        print("No stored Meta token. Run: python publish.py meta-auth")
        return 2

    print(f"token    : {info['path']}")
    print(f"app id   : {info['app_id']}")
    expiry = info["user_token_expires_at"] or "(unknown)"
    days = info["user_token_days_left"]
    suffix = f" ({days} days left)" if days is not None else ""
    print(f"expiry   : {expiry}{suffix}")
    print(f"updated  : {info['updated_at']}")
    print(f"\n{len(info['pages'])} Page(s):")
    for p in info["pages"]:
        mark = "*" if p["id"] == info["default_page_id"] else " "
        ig = (f"IG @{p['instagram_username']} ({p['instagram_user_id']})"
              if p["instagram_user_id"] else "no linked Instagram account")
        token_state = "token ok" if p["has_token"] else "NO TOKEN"
        print(f" {mark} {p['name']} ({p['id']}) - {token_state} - {ig}")

    if days is not None and days < 7:
        print("\n  Page tokens do not expire, but renew the user token anyway:")
        print("  python publish.py meta-refresh")
    return 0


def cmd_meta_refresh(args, cfg: Config) -> int:
    store = meta.refresh(cfg)
    print("Refreshed.")
    print(f"  user token expires : {store.get('user_token_expires_at') or '(unknown)'}")
    print(f"  pages              : {len(store.get('pages', []))}")
    return 0


def cmd_meta_revoke(args, cfg: Config) -> int:
    removed = meta.revoke(cfg)
    print("Local Meta token deleted." if removed else "No local Meta token to delete.")
    print("Also remove the app at https://www.facebook.com/settings?tab=business_tools")
    return 0


def cmd_meta_limits(args, cfg: Config) -> int:
    info = instagram.limits(cfg, page_id=args.page)
    total = info["total"] or "?"
    print(f"Instagram publishing quota: {info['used']} / {total} "
          f"used in the last {info['window_hours'] or 24}h")
    if info["total"]:
        print(f"  remaining: {max(0, info['total'] - info['used'])}")
    return 0


# --------------------------------------------------------------------------
# publishing
# --------------------------------------------------------------------------


def _caption_for(item) -> str:
    return item.caption or item.title or ""


def _preflight(platform: str, cfg: Config, ctx: dict, args) -> None:
    """Prove the credentials work before any clip is touched.

    Without this, a missing token surfaces as a failure on whichever clip
    happened to be first, and that clip gets marked ``failed`` in the queue for
    a problem that has nothing to do with it. Failing here instead leaves the
    whole queue pending and says what to fix.
    """
    if platform == "youtube":
        if ctx.get("yt_service") is None:
            ctx["yt_service"] = youtube.build_service(cfg)
    else:
        meta.page(cfg, args.page)


def _publish_youtube(item, path: Path, cfg: Config, ctx: dict, args):
    result = youtube.upload(
        path,
        title=item.title or (item.caption.splitlines() or [path.stem])[0],
        description=item.caption,
        tags=item.tags,
        cfg=cfg,
        service=ctx["yt_service"],
    )
    note = f"privacy={result.privacy_status}"
    extra = []
    if result.privacy_status == "private":
        extra.append("private is expected until the compliance audit passes")
    return result.url, note, extra


def _publish_facebook(item, path: Path, cfg: Config, ctx: dict, args):
    result = facebook.publish(path, _caption_for(item), cfg, page_id=args.page)
    return result.url, f"page={result.page_name} state={result.state}", []


def _publish_instagram(item, path: Path, cfg: Config, ctx: dict, args):
    result = instagram.publish(path, _caption_for(item), cfg, page_id=args.page)
    return result.url, f"container={result.container_id}", []


_PUBLISHERS = {
    "youtube": _publish_youtube,
    "facebook": _publish_facebook,
    "instagram": _publish_instagram,
}


def _publish_item(item, cfg: Config, q: Queue, ctx: dict, args) -> bool:
    path = Path(item.clip_path)
    print(f"\n[{item.id}]")
    print(f"  file  : {path.name}")
    print(f"  title : {item.title or '(none)'}")

    if args.dry_run:
        print("  (dry run - nothing published)")
        return True

    if item.manual_upload:
        print(f"  SKIPPED: {item.platform} has no posting API; use "
              f"`python schedule.py export {item.platform}`")
        return False

    if not path.exists():
        q.mark(item.id, "failed", note=f"file missing: {path}")
        print("  FAILED: file not found")
        return False

    publisher = _PUBLISHERS.get(item.platform)
    if publisher is None:
        print(f"  SKIPPED: no publisher for platform '{item.platform}'")
        return False

    try:
        url, note, extra = publisher(item, path, cfg, ctx, args)
    except MetaAuthError:
        # A credential that stopped working mid-run is not this clip's fault.
        # Leave it pending and let the caller stop the whole platform.
        raise
    except (YouTubeError, MetaError) as exc:
        q.mark(item.id, "failed", note=str(exc)[:300])
        print(f"  FAILED: {exc}")
        return False

    q.mark(item.id, "posted", url=url, note=note)
    print(f"  OK    : {url}")
    print(f"  status: {note}")
    for line in extra:
        print(f"  note  : {line}")
    return True


def _select_items(q: Queue, platform: str, args) -> list | None:
    """Resolve the CLI arguments into a list of queue items, or None on error."""
    if getattr(args, "item_id", None):
        item = q.by_id(args.item_id)
        if item is None:
            print(f"No queue item '{args.item_id}'", file=sys.stderr)
            return None
        if item.platform != platform:
            print(f"'{args.item_id}' is a {item.platform} item, not {platform}",
                  file=sys.stderr)
            return None
        return [item]

    items = q.due(platform=platform) if args.due else q.filter(
        status="pending", platform=platform)
    if args.limit:
        items = items[: args.limit]
    return items


def _run_platform(platform: str, cfg: Config, q: Queue, ctx: dict, args) -> tuple[int, int]:
    items = _select_items(q, platform, args)
    if items is None:
        return (0, -1)
    if not items:
        return (0, 0)

    # Before the header, so a credential error is not preceded by a banner
    # announcing work that never starts.
    if not args.dry_run:
        _preflight(platform, cfg, ctx, args)

    print(f"\n=== {platform}: {len(items)} item(s)"
          + (" (dry run)" if args.dry_run else "") + " ===")

    ok = 0
    for item in items:
        if _publish_item(item, cfg, q, ctx, args):
            ok += 1
        if not args.dry_run:
            q.save()  # persist after each item; a crash must not lose progress
    return (ok, len(items))


def _platform_command(platform: str):
    def run(args, cfg: Config) -> int:
        q = Queue.load(cfg)
        ok, total = _run_platform(platform, cfg, q, {}, args)
        if total < 0:
            return 1
        if total == 0:
            print("Nothing to publish.")
            return 0
        print(f"\n{ok}/{total} succeeded")
        return 0 if ok == total else 1
    return run


def cmd_due(args, cfg: Config) -> int:
    """Publish everything due right now, on every automated platform."""
    q = Queue.load(cfg)
    ctx: dict = {}
    args.due = True
    args.item_id = None

    total_ok = total_all = 0
    failures: list[str] = []

    for platform in AUTOMATED:
        if args.platforms and platform not in args.platforms:
            continue
        try:
            ok, count = _run_platform(platform, cfg, q, ctx, args)
        except (MetaAuthError, YouTubeError) as exc:
            # One unconfigured platform must not stop the others, and nothing
            # it would have posted gets marked failed - it stays pending.
            print(f"\n=== {platform}: skipped ===\n  {exc}")
            failures.append(platform)
            continue
        if count > 0:
            total_ok += ok
            total_all += count

    if total_all == 0 and not failures:
        print("Nothing due.")
        return 0

    print(f"\n{total_ok}/{total_all} succeeded")
    if failures:
        print(f"skipped (not configured): {', '.join(failures)}")
    return 0 if total_ok == total_all and not failures else 1


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------


def cmd_status(args, cfg: Config) -> int:
    info = youtube.status(args.video_id, cfg)
    for key in ("title", "privacy_status", "upload_status", "processing_status", "url"):
        print(f"{key:18}: {info[key]}")
    return 0


def cmd_fb_status(args, cfg: Config) -> int:
    info = facebook.status(args.video_id, cfg, page_id=args.page)
    for key in ("uploading", "processing", "publishing", "publish_status", "url"):
        print(f"{key:16}: {info[key]}")
    if info["error"]:
        print(f"{'error':16}: {info['error']}")
    return 0


def cmd_ig_resume(args, cfg: Config) -> int:
    result = instagram.resume(args.container_id, cfg, page_id=args.page)
    print(f"Published: {result.url}")

    if args.item_id:
        q = Queue.load(cfg)
        q.mark(args.item_id, "posted", url=result.url,
               note=f"container={result.container_id}")
        q.save()
        print(f"Queue item {args.item_id} marked posted.")
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------


def _add_publish_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("item_id", nargs="?", help="a single queue item id")
    p.add_argument("--due", action="store_true", help="only items whose time has come")
    p.add_argument("--limit", type=int, help="stop after N posts")
    p.add_argument("--dry-run", action="store_true", help="show what would publish")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="publish.py",
        description="Publish queued clips through official platform APIs.",
    )
    p.add_argument("--config", help="path to a config.toml")
    sub = p.add_subparsers(dest="command", required=True)

    # Shared by every command that talks to Meta. Declared as a parent rather
    # than on the top-level parser so it can be written after the subcommand,
    # which is where anyone would naturally type it.
    page_opt = argparse.ArgumentParser(add_help=False)
    page_opt.add_argument("--page", help="Facebook Page id or name to target")

    # -- youtube auth --
    a = sub.add_parser("auth", help="run the Google consent flow")
    a.add_argument("--force", action="store_true", help="ignore any stored token")
    a.set_defaults(func=cmd_auth)

    sub.add_parser("whoami", help="describe the stored Google token").set_defaults(
        func=cmd_whoami)
    sub.add_parser("revoke", help="delete the stored Google token").set_defaults(
        func=cmd_revoke)

    # -- meta auth --
    m = sub.add_parser("meta-auth", help="store a long-lived Meta token")
    m.add_argument("--token", help="short-lived user token (prefer the prompt)")
    m.set_defaults(func=cmd_meta_auth)

    sub.add_parser("meta-whoami", help="show stored Pages and IG accounts").set_defaults(
        func=cmd_meta_whoami)
    sub.add_parser("meta-refresh", help="renew the long-lived user token").set_defaults(
        func=cmd_meta_refresh)
    sub.add_parser("meta-revoke", help="delete the stored Meta token").set_defaults(
        func=cmd_meta_revoke)
    sub.add_parser("meta-limits", parents=[page_opt],
                   help="remaining Instagram 24h quota").set_defaults(
        func=cmd_meta_limits)

    # -- publishing --
    for platform in AUTOMATED:
        sp = sub.add_parser(platform, parents=[page_opt],
                            help=f"publish queued {platform} items")
        _add_publish_args(sp)
        sp.set_defaults(func=_platform_command(platform))

    d = sub.add_parser("due", parents=[page_opt],
                       help="publish everything due on every platform")
    d.add_argument("--platforms", nargs="+", choices=AUTOMATED,
                   help="limit to these platforms")
    d.add_argument("--limit", type=int, help="stop after N posts per platform")
    d.add_argument("--dry-run", action="store_true", help="show what would publish")
    d.set_defaults(func=cmd_due)

    # -- status --
    s = sub.add_parser("status", help="read a YouTube video's status")
    s.add_argument("video_id")
    s.set_defaults(func=cmd_status)

    f = sub.add_parser("fb-status", parents=[page_opt],
                       help="read a Facebook Reel's status")
    f.add_argument("video_id")
    f.set_defaults(func=cmd_fb_status)

    r = sub.add_parser("ig-resume", parents=[page_opt],
                       help="publish a container that stalled")
    r.add_argument("container_id")
    r.add_argument("--item-id", help="queue item to mark posted on success")
    r.set_defaults(func=cmd_ig_resume)

    return p


def main() -> int:
    args = build_parser().parse_args()
    cfg = Config.load(args.config)
    try:
        return args.func(args, cfg)
    except (YouTubeError, MetaError, QueueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
