"""The small page a player sees after tapping a button in an email (a port of the old `resultPage`)."""

from __future__ import annotations

from html import escape
from typing import Any
from urllib.parse import quote

DONE = {
    "checkin": "You're checked in",
    "vote": "Thanks, your vote is in",
    "confirm": "Result confirmed",
    "leave": "You left the queue",
}
DETAIL = {
    "checkin": "The game starts as soon as both players are at the table.",
    "vote": "Play continues once both players have decided.",
    "confirm": "Ratings update once both players confirm.",
}
SIGN = '"Big Shoulders","Arial Narrow","Roboto Condensed",sans-serif'
MONO = '"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace'
CSS = (
    'body{margin:0;background:#1c2723;color:#ecefe9;font:15px/1.45 "Instrument Sans",system-ui,-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}'
    "main{box-sizing:border-box;max-width:460px;margin:0 auto;padding:16px 20px 26px;display:flex;flex-direction:column;gap:18px}"
    ".top{display:flex;align-items:center;justify-content:space-between;gap:12px;min-height:44px}"
    f".mark{{display:flex;align-items:center;gap:10px}}.mark b{{font:800 22px/1 {SIGN};letter-spacing:.06em}}"
    f".ticket{{font:500 13px {MONO};color:#e5ad3e}}"
    ".said{display:flex;flex-direction:column;gap:8px}"
    f".label{{font:500 11px/1.3 {MONO};letter-spacing:.14em;text-transform:uppercase;color:#67d394}}.label.no{{color:#ff7a6b}}"
    f"h1{{margin:0;font:800 42px/.95 {SIGN};letter-spacing:.01em;text-transform:uppercase;text-wrap:balance}}"
    "p{margin:0;font-size:15px;color:#a4afa8}"
    "a{display:flex;align-items:center;justify-content:center;border-radius:8px;text-decoration:none}a:focus-visible{outline:2px solid #8fbcf2;outline-offset:2px}"
    f".cta{{min-height:54px;background:#5b9be8;color:#0e1714;font:800 21px/1 {SIGN};letter-spacing:.06em;text-transform:uppercase}}"
    ".quiet{min-height:48px;border:1px solid #3a4842;color:#ecefe9;font-weight:600;font-size:15px}"
)
MARK = (
    '<svg width="26" height="24" viewBox="0 0 26 24" aria-hidden="true"><path d="M13 2.5 24 21.5H2Z" fill="none" '
    'stroke="#e5ad3e" stroke-width="2.2" stroke-linejoin="round"/><circle cx="13" cy="15" r="3.4" fill="#ecefe9"/></svg>'
)


def result_page(response: dict[str, Any], action: str, base: str) -> str:
    me = response.get("me")
    table = ""
    if me and me.get("table"):
        table = next((t["name"] for t in response["tables"] if t["id"] == me["table"]), "")
    ok = response.get("ok") is not False
    title = (
        (DONE.get(action, "Done") + (f" at {table}" if action == "checkin" and table else ""))
        if ok
        else "That didn't go through"
    )
    detail = (
        DETAIL.get(action, "Put your name back on the board any time.") if ok else response.get("error", "")
    )
    app = f"{base}/pool-app#mobile"
    # "Open my ticket" only when the link matched a ticket that is still on the board or at a table.
    has_ticket = bool(me) and response.get("code") != 403 and me.get("status") != "left"
    if has_ticket:
        button = (
            f'<a class="cta" href="{escape(app + "&t=" + quote(me["ticket"], safe=""))}">Open my ticket</a>'
        )
    else:
        button = f'<a class="quiet" href="{escape(app)}">See the tables and the queue</a>'
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="dark">'
        "<title>Loopool</title>"
        '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Big+Shoulders:wght@800&family=IBM+Plex+Mono:wght@500&family=Instrument+Sans:wght@400;600&display=swap">'
        f"<style>{CSS}</style></head><body><main>"
        f'<div class="top"><div class="mark">{MARK}<b>LOOPOOL</b></div>'
        + (f'<span class="ticket">{escape(me["ticket"])}</span>' if has_ticket else "")
        + "</div>"
        f'<div class="said"><span class="label{"" if ok else " no"}">{"Done" if ok else "Not done"}</span>'
        f"<h1>{escape(title)}</h1><p>{escape(str(detail))}</p></div>{button}</main></body></html>"
    )
