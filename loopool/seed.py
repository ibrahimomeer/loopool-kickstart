"""Demo data for a venue: a bar profile, an event, a few players with ratings from some rated games, and a short queue.

    python -m loopool.seed                      # into the database named by DATABASE_URL (data/loopool.db)
    python scripts/seed_demo.py --reset         # the same, after emptying the venue

The people are made up. It goes through the same actions the app uses (so everything is as the rules and the rating
system make it), on a venue you can look at, and is never run by the server by itself.
"""

from __future__ import annotations

import argparse
import json
import time

from .db.store import Store
from .domain.actions import handle
from .domain.state import VenueState

PROFILE = {
    "name": "The Corner Pocket",
    "about": "Four tables, cheap pints and a camera referee on Table 1.",
    "address": "12 Water St, Vancouver, BC",
    "phone": "+1 604-555-0199",
    "tableCount": 4,
    "tableBrand": "Diamond",
    "tableSize": "7 ft",
    "cues": 12,
}
EVENT = {
    "title": "Thursday 8-ball league",
    "kind": "league",
    "gameType": "8-ball",
    "date": "2027-01-14",
    "time": "19:00",
    "cap": 16,
    "fee": "$5",
    "prize": "A round on the house",
    "about": "Eight-week league. Bring a friend.",
}
# (winner, loser): rated games on Table 1, in the order played
RESULTS = [
    ("Sam", "Lee"),
    ("Lee", "Ana"),
    ("Sam", "Ana"),
    ("Bo", "Lee"),
    ("Ana", "Bo"),
    ("Sam", "Bo"),
    ("Lee", "Cy"),
    ("Ana", "Cy"),
]
WAITING = ["Dee", "Eli", "Fay"]


def seed(store: Store, now_ms: int | None = None) -> VenueState:
    """Fill `store`'s venue. Times run forward from `now_ms` minus the evening's games, so the history looks recent."""
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    t = now - (len(RESULTS) * 42 + 12) * 60_000  # the evening's games, ending a few minutes ago
    with store.transaction() as v:
        out = handle(v, "venue_save", {"profile": json.dumps(PROFILE)}, t)
        assert out.ok, out.response.get("error")
        handle(v, "venue_open", {"open": "1"}, t)
        handle(v, "event_save", {"event": json.dumps(EVENT)}, t)
        for winner, loser in RESULTS:
            t += 22 * 60_000
            ok = handle(v, "start_match", {"table": "T1", "players": f"{winner}, {loser}", "force": "1"}, t)
            assert ok.ok, ok.response.get("error")
            t += 20 * 60_000
            assert handle(v, "end_match", {"table": "T1", "winner": winner}, t).ok
        # a game is left on, so the TV and the board have something to show, and then a few people join and wait
        assert handle(
            v, "start_match", {"table": "T1", "players": "Sam, Ana", "force": "1"}, now - 8 * 60_000
        ).ok
        for i, name in enumerate(WAITING):
            handle(v, "join", {"name": name, "gameType": "8-ball", "refOnly": "true"}, now - (6 - i) * 60_000)
    return store.read()


def main(argv: list[str] | None = None) -> int:
    from .api.runtime import build_runtime

    ap = argparse.ArgumentParser(description="Fill the venue with made-up demo data.")
    ap.add_argument(
        "--reset", action="store_true", help="empty the venue first (its players, queue, games and settings)"
    )
    args = ap.parse_args(argv)
    rt = build_runtime()
    store = rt.store
    if args.reset:
        with store.transaction() as v:
            fresh = type(v)()
            for f in v.__dataclass_fields__:
                setattr(v, f, getattr(fresh, f))
            v.tables = Store("sqlite://").read().tables
    elif store.read().players:
        print("The venue already has players. Use --reset to start over.")
        return 1
    state = seed(store)
    print(
        f"Seeded {len(state.players)} players, {len(state.queue)} in the queue, {len(state.history)} results."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
