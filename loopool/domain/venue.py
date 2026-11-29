"""The bar's profile and its events: validation and the actions of the "Bar setup" screen.

A port of the old engine's `venueProfile`, `cleanEvent`, `venueAction` and `publicEvents`, with the same limits and the
same messages (the UI shows them). Nothing here knows about games or the queue.
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from .rules.types import GAME_TYPES, js_round
from .state import VenueState, log_feed

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
EVENT_KINDS = ("tournament", "league", "social", "lesson")
_CONTROL = re.compile(r"[\x00-\x1f]")
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def clean(v: Any, max_len: int) -> str:
    """The old `str()`: text with control characters turned to spaces, trimmed and cut to a length."""
    return _CONTROL.sub(" ", "" if v is None else _text(v)).strip()[:max_len]


def _text(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def hhmm(v: Any) -> str:
    return _text(v) if v and _HHMM.match(_text(v)) else ""


def iso_day(v: Any) -> str:
    return _text(v) if v and _ISO_DAY.match(_text(v)) else ""


def number(v: Any) -> float:
    """JavaScript's Number(): a number, or NaN if it is not one (an empty string is 0)."""
    if v is None or isinstance(v, bool):
        return float(v) if isinstance(v, bool) else math.nan
    if isinstance(v, int | float):
        return float(v)
    t = str(v).strip()
    if t == "":
        return 0.0
    try:
        return float(t)
    except ValueError:
        return math.nan


def _https(v: Any) -> bool:
    return str(v or "").startswith("https://")


def venue_profile(v: dict[str, Any] | None, table_count: int) -> dict[str, Any]:
    """A bar profile made valid: every field present, trimmed and limited, the week's hours filled in."""
    v = dict(v or {})
    hours: dict[str, dict[str, Any]] = {}
    for d in DAYS:
        h = (v.get("hours") or {}).get(d) or {}
        late = d in ("fri", "sat")
        hours[d] = {
            "open": hhmm(h.get("open")) or "16:00",
            "close": hhmm(h.get("close")) or ("02:00" if late else "00:00"),
            "closed": bool(h.get("closed")),
        }
    n = number(v.get("tableCount"))
    n = js_round(n) if not math.isnan(n) else math.nan
    lat, lng = number(v.get("lat")), number(v.get("lng"))
    cues = number(v.get("cues"))
    cues = 0 if math.isnan(cues) else js_round(cues)
    opened = v.get("open") is not False
    out = dict(v)
    out.update(
        {
            "name": clean(v.get("name"), 40) or "Loopool",
            "note": clean(v.get("note"), 80),
            "address": clean(v.get("address"), 120),
            "mapsUrl": clean(v.get("mapsUrl"), 300) if _https(v.get("mapsUrl")) else "",
            "phone": clean(v.get("phone"), 30),
            "website": clean(v.get("website"), 200) if _https(v.get("website")) else "",
            "about": clean(v.get("about"), 280),
            "hours": hours,
            "tableCount": int(n) if not math.isnan(n) and 1 <= n <= 40 else (table_count or 4),
            "tableBrand": clean(v.get("tableBrand"), 40),
            "tableSize": clean(v.get("tableSize"), 20),
            "cues": max(0, min(200, cues)),
            "lat": _coord(lat, 90, v.get("lat")),
            "lng": _coord(lng, 180, v.get("lng")),
            "open": opened,
            "openedAt": v.get("openedAt") or None,
            "eventId": _text(v["eventId"]) if opened and v.get("eventId") else None,
            "setup": bool(v.get("setup")),
        }
    )
    return out


def _coord(x: float, limit: float, raw: Any) -> float | None:
    return x if not math.isnan(x) and abs(x) <= limit and raw not in ("", None) else None


def clean_event(e: dict[str, Any], old: dict[str, Any] | None) -> dict[str, Any]:
    cap = number(e.get("cap"))
    cap = js_round(cap) if not math.isnan(cap) else 0
    return {
        "id": old["id"] if old else "",
        "title": clean(e.get("title"), 60),
        "kind": e.get("kind") if e.get("kind") in EVENT_KINDS else "tournament",
        "date": iso_day(e.get("date")),
        "time": hhmm(e.get("time")) or "19:00",
        "gameType": e.get("gameType") if e.get("gameType") in GAME_TYPES else "8-ball",
        "cap": cap if 0 < cap <= 256 else 0,
        "fee": clean(e.get("fee"), 30),
        "prize": clean(e.get("prize"), 60),
        "about": clean(e.get("about"), 280),
        "players": old["players"] if old else [],
    }


def read_json(v: Any) -> dict[str, Any] | None:
    if isinstance(v, dict):
        return v
    try:
        parsed = json.loads(str(v or ""))
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def venue_action(s: VenueState, action: str, p: dict[str, Any], now: int) -> str:
    """The venue and event actions. Returns an error message, or '' when it worked."""
    if action == "venue_save":
        v = read_json(p.get("profile"))
        if not v:
            return "The profile is missing."
        if not clean(v.get("name"), 40):
            return "Give the bar a name."
        if v.get("mapsUrl") and not _https(v["mapsUrl"]):
            return "The Google Maps link should start with https://"
        if v.get("website") and not _https(v["website"]):
            return "The website link should start with https://"
        first = not s.venue.get("setup")
        keep = {
            "open": s.venue.get("open"),
            "openedAt": s.venue.get("openedAt"),
            "eventId": s.venue.get("eventId"),
            "setup": True,
        }
        s.venue = venue_profile({**s.venue, **v, **keep}, len(s.tables))
        log_feed(
            s,
            now,
            "venue",
            f"{s.venue['name']} is set up on Loopool" if first else "The bar profile was updated",
        )
        return ""
    if action == "venue_open":
        opened = p.get("open") in (True, "1", "true")
        event = (
            next((x for x in s.events if x["id"] == str(p.get("event"))), None)
            if opened and p.get("event")
            else None
        )
        if opened and p.get("event") and not event:
            return "That event no longer exists."
        s.venue["open"], s.venue["openedAt"], s.venue["eventId"] = (
            opened,
            now if opened else None,
            event["id"] if event else None,
        )
        name = s.venue["name"]
        log_feed(
            s,
            now,
            "venue",
            (f"{event['title']} has started at {name}" if event else f"{name} started tonight’s session")
            if opened
            else f"{name} ended the session",
        )
        return ""
    if action == "venue_delete":
        s.venue = venue_profile({"name": "New bar", "open": False, "setup": False}, len(s.tables))
        s.events = []
        log_feed(s, now, "venue", "The bar profile was deleted")
        return ""
    if action == "event_save":
        e = read_json(p.get("event"))
        if not e:
            return "The event is missing."
        old = next((x for x in s.events if x["id"] == e.get("id")), None) if e.get("id") else None
        if e.get("id") and not old:
            return "That event no longer exists."
        ev = clean_event(e, old)
        if not ev["title"]:
            return "Give the event a name."
        if not ev["date"]:
            return "Pick a date for the event."
        if old:
            old.update(ev)
        else:
            s.event_seq += 1
            ev["id"] = f"e{s.event_seq}"
            s.events.append(ev)
            if len(s.events) > 40:
                s.events.pop(0)
        log_feed(s, now, "venue", ("Event updated: " if old else "New event: ") + ev["title"])
        return ""
    ev = next((x for x in s.events if x["id"] == str(p.get("id") or "")), None)
    if not ev:
        return "That event no longer exists."
    if action == "event_remove":
        s.events = [x for x in s.events if x is not ev]
        log_feed(s, now, "venue", f"Event cancelled: {ev['title']}")
        return ""
    q = s.find_ticket(p.get("ticket"))
    name = clean(p.get("name"), 24) or (q.name if q else "")
    if not name:
        return "Please enter your name."
    mine = [x for x in ev["players"] if x["name"].lower() == name.lower()]
    if action == "event_join":
        if mine:
            return f"{name} is already signed up."
        if ev["cap"] and len(ev["players"]) >= ev["cap"]:
            return f"{ev['title']} is full."
        ev["players"].append({"name": name, "at": now})
        log_feed(s, now, "venue", f"{name} signed up for {ev['title']}")
        return ""
    if action == "event_leave":
        if not mine:
            return f"{name} isn't signed up."
        ev["players"] = [x for x in ev["players"] if x not in mine]
        log_feed(s, now, "venue", f"{name} dropped out of {ev['title']}")
        return ""
    return f"Unknown action: {action}"


def public_events(s: VenueState, now: int) -> list[dict[str, Any]]:
    """Today's and later events (a day of slack for time zones), soonest first."""
    since = (datetime.fromtimestamp(now / 1000, UTC) - timedelta(days=1)).strftime("%Y-%m-%d")
    out = []
    for e in sorted((e for e in s.events if e["date"] >= since), key=lambda e: e["date"] + e["time"]):
        out.append(
            {
                "id": e["id"], "live": bool(s.venue.get("open") and s.venue.get("eventId") == e["id"]),
                "title": e["title"], "kind": e["kind"], "date": e["date"], "time": e["time"],
                "gameType": e["gameType"], "cap": e["cap"], "fee": e["fee"], "prize": e["prize"],
                "about": e["about"], "count": len(e["players"]), "names": [x["name"] for x in e["players"]][:64],
            }
        )  # fmt: skip
    return out
