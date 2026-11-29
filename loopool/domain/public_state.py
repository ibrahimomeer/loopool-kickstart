"""The public state: the one JSON object every screen of the UI polls, field for field as the old engine built it.

The UI depends on this shape (CHANGELOG.md section 2.2), so the names, the units (positions on the 1000 x 500 canvas) and the
rules for what is shown (the top ten, the last 14 shots, the badges) are the old ones. Fields the new system adds are
only ever extra keys, which the old UI ignores.
"""

from __future__ import annotations

from typing import Any

from ..queue.base import Waiter
from ..queue.strategies import choices, max_wait_minutes
from .lifecycle import (
    CHECKIN_SEC,
    MAX_WINS,
    MIN,
    eligible,
    etas,
    is_refereed,
    queue_strategy,
    rating_of,
    side_of,
    table_of,
    waiting_position,
)
from .rules.types import js_round
from .state import Seat, TableState, VenueState
from .venue import public_events


def _seat_pub(s: VenueState, seat: Seat | None, t: TableState, side: str, now: int) -> dict[str, Any] | None:
    if seat is None:
        return None
    player = s.players.get(seat.pid)
    left = None
    if not seat.present and seat.called_at:
        left = max(0, js_round((CHECKIN_SEC * 1000 - (now - seat.called_at)) / 1000))
    return {
        "name": seat.name,
        "rating": s.ratings.display(player) if player else s.ratings.start_rating(),
        "provisional": s.ratings.provisional(player, now) if player else True,
        "present": bool(seat.present),
        "real": bool(seat.real),
        "ticket": seat.ticket or None,
        "checkinLeft": left,
        "streak": t.streak if side == "champ" else 0,
    }


def _queue_rules(s: VenueState) -> dict[str, Any]:
    """Who plays whom at this venue, and the choices the bar app offers."""
    st = queue_strategy(s)
    return {
        "strategy": st.name,
        "label": st.label,
        "about": st.about,
        "keepsWinner": st.keeps_winner,
        "maxWins": st.max_wins,
        "maxWaitMin": max_wait_minutes(s.settings),
        "rules": st.describe(),
        "choices": choices(),
    }


def _next_up(s: VenueState, now: int) -> dict[str, list[str]]:
    """For each table in play, the waiting players the queue would call for it next. Tables that will free up first
    choose first, and nobody is named for two tables."""
    st = queue_strategy(s)
    out: dict[str, list[str]] = {}
    taken: set[str] = set()
    busy = [t for t in s.tables if t.game or (t.champ and t.challenger)]
    for t in sorted(busy, key=lambda t: t.game.started_at if t.game else 0):
        waiting = [q for q in s.queue if eligible(q, t) and q.ticket not in taken]
        picks = st.choose(
            [Waiter(q.ticket, q.joined_at, rating_of(s, q.pid)) for q in waiting],
            1 if st.keeps_winner else 2,
            None,
            now,
        )
        taken.update(picks)
        out[t.id] = [q.name for q in (s.find_ticket(p) for p in picks) if q]
    return out


def _win_prob(s: VenueState, t: TableState, now: int) -> dict[str, int] | None:
    """The chance (in whole percent, adding up to 100) that each side wins, once both seats are taken."""
    if not (t.champ and t.challenger):
        return None
    a, b = s.players.get(t.champ.pid), s.players.get(t.challenger.pid)
    p = s.ratings.win_probability(a, b, now) if a and b else None
    if p is None:
        return None
    champ = js_round(100 * p)
    return {"champ": champ, "challenger": 100 - champ}


def _table_pub(
    s: VenueState, t: TableState, now: int, next_up: dict[str, list[str]] | None = None
) -> dict[str, Any]:
    g = t.game
    status = "empty"
    if g:
        status = (
            ("staff" if g.review and g.review.staff else "review")
            if g.status == "review"
            else "confirm"
            if g.status == "confirm"
            else "playing"
        )
    elif t.champ and t.challenger:
        status = "checkin"
    elif t.champ:
        status = "waiting"
    pub: dict[str, Any] = {
        "id": t.id,
        "name": t.name,
        "ref": t.ref,
        "camera": is_refereed(t),
        "camLive": t.camera_on,
        "gameType": t.game_type,
        "status": status,
        "streak": t.streak,
        "champ": _seat_pub(s, t.champ, t, "champ", now),
        "challenger": _seat_pub(s, t.challenger, t, "challenger", now),
        "lastGame": t.last_game or None,
        "frameAt": t.frame_at or None,
        "practice": t.practice or None,
        "canUndo": bool(s.undo.get(t.id)),
        "winProb": _win_prob(s, t, now),
        "nextUp": (next_up or {}).get(t.id, []),
    }
    if g:
        game = {
            "id": g.id,
            "mode": g.mode,
            "rated": t.game_rated,
            "startedAt": g.started_at,
            "minutes": max(0, js_round((now - g.started_at) / MIN)),
            "left": None,
            "status": g.status,
        }
        if g.mode == "camera":
            game.update({k: v for k, v in g.to_public().items() if k not in game and k != "mode"})
        else:
            game.update({"winner": g.winner, "confirm": dict(g.confirm)})
        pub["game"] = game
    return pub


def _leaderboard(s: VenueState, now: int) -> list[dict[str, Any]]:
    rows = []
    for pid, p in s.players.items():
        n = p.w + p.l
        rows.append(
            {
                "pid": pid, "name": p.name, "rating": s.ratings.display(p), "w": p.w, "l": p.l, "matches": n,
                "provisional": s.ratings.provisional(p, now), "rd": s.ratings.deviation(p, now),
                "winRate": js_round(100 * p.w / n) if n else None, "shots": p.shots,
                "avgShot": js_round(p.score_sum / p.shots) if p.shots else None,
                "fouls": p.fouls, "best": p.best, "badges": [],
            }
        )  # fmt: skip

    def top(key, ok):
        pool = [r for r in rows if ok(r)]
        # JavaScript's sort is stable and descending by the key: the first of equals (in player order) wins
        return sorted(pool, key=lambda r: -key(r))[0] if pool else None

    sharp = top(lambda r: r["avgShot"], lambda r: r["shots"] >= 5)
    if sharp:
        sharp["badges"].append("sharpshooter")
    fair = top(lambda r: -r["fouls"] / r["shots"], lambda r: r["shots"] >= 5)
    if fair:
        fair["badges"].append("fair_play")
    best = top(lambda r: r["best"], lambda r: r["shots"] >= 1)
    if best and best["best"] >= 85:
        best["badges"].append("best_shot")
    rows.sort(key=lambda r: -r["rating"])
    return rows


def public_state(
    s: VenueState, now: int, ticket: str | None = None, player: str | None = None
) -> dict[str, Any]:
    eta = etas(s, now)
    next_up = _next_up(s, now)
    tables = [_table_pub(s, t, now, next_up) for t in s.tables]
    live = [q for q in s.queue if q.status in ("waiting", "called")]
    queue = []
    for q in live:
        tbl = s.table(q.table) if q.table else None
        queue.append(
            {
                "ticket": q.ticket, "name": q.name, "gameType": q.game_type, "refOnly": q.ref_only,
                "status": q.status, "table": tbl.name if tbl else None, "eta": eta.get(q.ticket) or None,
                "position": waiting_position(s, q),
            }
        )  # fmt: skip
    board = _leaderboard(s, now)
    pname = str(player or "").strip().lower()
    mi = next((i for i, r in enumerate(board) if r["name"].lower() == pname), -1) if pname else -1
    my = None
    if mi >= 0:
        games = [h for h in s.history if h["winner"].lower() == pname or h["loser"].lower() == pname][:8]
        my = {
            **board[mi],
            "rank": mi + 1,
            "of": len(board),
            "games": [
                {
                    "at": h["at"], "table": h["table"], "won": h["winner"].lower() == pname,
                    "opponent": h["loser"] if h["winner"].lower() == pname else h["winner"],
                    "rated": h["rated"], "delta": h["delta"],
                }
                for h in games
            ],
        }  # fmt: skip
    out: dict[str, Any] = {
        "ok": True,
        "now": now,
        "venue": s.venue,
        "rules": {"maxWins": MAX_WINS, "checkinSec": CHECKIN_SEC, "startRating": s.ratings.start_rating()},
        "queueRules": _queue_rules(s),
        "tables": tables,
        "queue": queue,
        "leaderboard": board[:10],
        "recent": s.history[:6],
        "feed": list(reversed(s.feed[-14:])),
        "events": public_events(s, now),
        "directory": s.directory,
        "my": my,
    }
    q = s.find_ticket(ticket)
    if q:
        t = table_of(s, q)
        player_row = s.players.get(q.pid)
        out["me"] = {
            "ticket": q.ticket, "name": q.name, "pid": q.pid, "emailOn": bool(q.email), "gameType": q.game_type,
            "refOnly": q.ref_only, "status": q.status,
            "rating": s.ratings.display(player_row) if player_row else s.ratings.start_rating(),
            "provisional": s.ratings.provisional(player_row, now) if player_row else True,
            "rd": s.ratings.deviation(player_row, now) if player_row else None,
            "position": waiting_position(s, q), "eta": eta.get(q.ticket) or None, "table": t.id if t else None,
            "side": side_of(t, q), "result": q.result or None,
            "texts": [{"at": n["at"], "text": n["text"]} for n in reversed([n for n in s.outbox if n["ticket"] == q.ticket][-4:])],
        }  # fmt: skip
    return out
