"""A table's life: the queue calls two players, they check in, a game starts, it finishes, the winner stays on.

A port of the old engine's `settle`, `startGame`, `finishGame` and `etas`, minus the pretend players (sim games, auto
check-in, auto votes, walk-ins), which were demo fakery. A finished rated game is rated by the venue's rating system
(`VenueState.ratings`, Glicko-2). Phase 8 replaces the queue's choice of who plays whom; its shape is still the old one.

Everything works on a `VenueState` in place and appends to `notes` the messages that should be delivered by email.
"""

from __future__ import annotations

import re
from typing import Any

from ..queue import eta as queue_eta
from ..queue.base import QueueStrategy, Seated, Waiter
from ..queue.strategies import from_settings
from ..ratings.system import GameFacts
from .rules import engine as rules
from .rules.types import Finished, Log, Notify, js_round, other_side
from .state import (
    ACTIVE_STATUSES,
    HISTORY_KEEP,
    OUTBOX_KEEP,
    Seat,
    TableState,
    Ticket,
    VenueState,
    log_feed,
)

MIN = 60_000
MAX_WINS = 3  # winner stays on, but at most this many games in a row if someone is waiting
CHECKIN_SEC = 180
LINK_ACTIONS = ("checkin", "vote", "confirm", "leave")


def is_refereed(t: TableState) -> bool:
    """A table is refereed by a camera: Table 1 always, any other while a camera source runs for it."""
    return t.ref or t.camera_on


def queue_strategy(s: VenueState) -> QueueStrategy:
    """Who plays whom, as the venue has chosen (a setting kept with the venue)."""
    return from_settings(s.settings)


def eligible(q: Ticket, t: TableState) -> bool:
    return q.status == "waiting" and q.game_type == t.game_type and (not q.ref_only or t.ref)


def rating_of(s: VenueState, pid: str) -> float:
    p = s.players.get(pid)
    return p.rating if p else s.ratings.start_fields()["rating"]


def seat_from_ticket(q: Ticket, now: int) -> Seat:
    return Seat(pid=q.pid, name=q.name, ticket=q.ticket, real=q.real, present=False, called_at=now)


def find_pid(s: VenueState, name: str, create: bool = False) -> str | None:
    n = " ".join(str(name or "").split())[:24]
    if not n:
        return None
    pid = next((k for k, p in s.players.items() if p.name.lower() == n.lower()), None)
    if not pid and create:
        s.seq += 1
        pid = f"p_{re.sub(r'[^a-z0-9]+', '', n.lower())}_{s.seq}"
        s.new_player(pid, n)
    return pid


def side_of(t: TableState | None, q: Ticket | None) -> str | None:
    if t is None or q is None:
        return None
    if t.champ and t.champ.ticket == q.ticket:
        return "champ"
    if t.challenger and t.challenger.ticket == q.ticket:
        return "challenger"
    return None


def table_of(s: VenueState, q: Ticket | None) -> TableState | None:
    return s.table(q.table) if q and q.table else None


# ------------------------------------------------------------------ messages
def act_link(s: VenueState, q: Ticket, action: str, vote: str | None) -> str:
    from urllib.parse import quote

    return f"{s.base}/pool-act?a={action}&t={quote(q.ticket, safe='')}&k={q.key}" + (
        f"&v={vote}" if vote else ""
    )


def text_ticket(
    s: VenueState,
    now: int,
    ticket: str | None,
    msg: str,
    notes: list[dict[str, Any]],
    subject: str | None = None,
    buttons: tuple[tuple[str, str, str | None, str], ...] = (),
) -> None:
    """A message to one player: kept in their in-app list, and queued for email if they gave an address."""
    from urllib.parse import quote

    q = s.find_ticket(ticket)
    if q is None or not q.real:
        return
    note = {
        "at": now,
        "ticket": ticket,
        "name": q.name,
        "email": q.email or "",
        "subject": subject or msg,
        "text": msg,
        "buttons": [{"label": b[0], "url": act_link(s, q, b[1], b[2]), "style": b[3] or ""} for b in buttons],
        "page": f"{s.base}/pool-app#mobile&t={quote(q.ticket, safe='')}",
    }
    s.outbox.append({"at": now, "ticket": ticket, "text": msg})
    if len(s.outbox) > OUTBOX_KEEP:
        del s.outbox[: len(s.outbox) - OUTBOX_KEEP]
    if q.email:
        notes.append(note)


def text_seats(
    s: VenueState,
    t: TableState,
    now: int,
    notes: list[dict[str, Any]],
    texts: dict[str, str],
    subject: str,
    buttons: tuple[tuple[str, str, str | None, str], ...] = (),
) -> None:
    for side in ("champ", "challenger"):
        seat = getattr(t, side)
        if seat and seat.ticket:
            text_ticket(s, now, seat.ticket, texts[side], notes, subject, buttons)


def apply_effects(
    s: VenueState, t: TableState, effects: list[Any], now: int, notes: list[dict[str, Any]]
) -> None:
    """Carry out what the rules engine asked for: feed lines, messages to the players, "the game is over"."""
    for e in effects:
        if isinstance(e, Log):
            ref = None
            if e.kind == "staff" and t.game and t.game.review:  # the counter tablet shows this one in red
                ref = {"table": t.id, "game": t.game.id, "shot": t.game.review.shot_no}
            log_feed(s, now, e.kind, e.text, ref)
        elif isinstance(e, Notify):
            text_seats(s, t, now, notes, e.texts, e.subject, e.buttons)
        elif isinstance(e, Finished):
            finish_game(s, t, e.winner, now, notes, e.reason)  # type: ignore[arg-type]


# ------------------------------------------------------------------ games start and finish
def start_game(s: VenueState, t: TableState, now: int) -> None:
    assert t.champ and t.challenger
    real = t.champ.real or t.challenger.real or t.champ.staff or t.challenger.staff
    mode = "camera" if is_refereed(t) and real else "manual"
    s.seq += 1
    g = rules.new_game(
        t.game_type,
        t.champ.name,
        t.challenger.name,
        game_id=f"g{s.seq}",
        now=now,
        breaker=t.breaker or "challenger",  # type: ignore[arg-type]
        mode=mode,
        table_name=t.name,
    )
    t.game, t.game_rated, t.breaker = g, t.ref, None
    for seat in (t.champ, t.challenger):
        q = s.find_ticket(seat.ticket)
        if q:
            q.status = "playing"
    log_feed(
        s,
        now,
        "table",
        f"{t.champ.name} vs {t.challenger.name} started on {t.name}"
        + (" (camera referee)" if mode == "camera" else ""),
    )


def finish_game(
    s: VenueState, t: TableState, win_side: str, now: int, notes: list[dict[str, Any]], reason: str | None
) -> None:
    g = t.game
    assert g is not None
    strategy = queue_strategy(s)
    lose_side = other_side(win_side)  # type: ignore[arg-type]
    win, lose = getattr(t, win_side), getattr(t, lose_side)
    queue_eta.record_duration(s.durations, g.game_type, g.started_at, now)  # how long games really take
    delta = loss_delta = 0
    if t.game_rated and win.pid in s.players and lose.pid in s.players:
        delta, loss_delta = s.ratings.rate_game(
            s.players[win.pid], s.players[lose.pid], GameFacts(g, win_side, lose_side), now
        )
        s.players[win.pid].w += 1
        s.players[lose.pid].l += 1
    s.finished += 1
    s.history.insert(
        0,
        {
            "at": now,
            "table": t.name,
            "winner": win.name,
            "loser": lose.name,
            "rated": t.game_rated,
            "delta": delta,
            "lossDelta": loss_delta,
            "reason": reason or "",
        },
    )
    del s.history[HISTORY_KEEP:]
    t.streak = (t.streak + 1 if win_side == "champ" else 1) if strategy.keeps_winner else 0
    log_feed(
        s,
        now,
        "result",
        f"{win.name} beat {lose.name} on {t.name}"
        + (f" (+{delta} rating)" if t.game_rated else "")
        + (f" · {reason}" if reason else ""),
    )
    lq = s.find_ticket(lose.ticket)
    if lq:
        lq.status = "done"
        lq.result = {
            "won": False,
            "gameId": g.id,
            "opponent": win.name,
            "delta": loss_delta,
            "rated": t.game_rated,
            "rating": s.ratings.display(s.players[lose.pid]) if lose.pid in s.players else None,
            "table": t.name,
        }
        text_ticket(
            s, now, lq.ticket,
            f"Good game! {win.name} won on {t.name}" + (f" ({loss_delta} rating)" if t.game_rated else "") + ". Want another? Put your name back on the board.",
            notes, f"Good game on {t.name}",
        )  # fmt: skip
    wq = s.find_ticket(win.ticket)
    if wq:
        wq.result = {
            "won": True,
            "gameId": g.id,
            "opponent": lose.name,
            "delta": delta,
            "rated": t.game_rated,
            "rating": s.ratings.display(s.players[win.pid]) if win.pid in s.players else None,
            "table": t.name,
            "streak": t.streak,
            "stayOn": strategy.keeps_winner,
        }
        after = (
            "Winner stays on, so the table is yours for the next game."
            if strategy.keeps_winner
            else "Good game! Put your name back on the board to play again."
        )
        text_ticket(
            s, now, wq.ticket,
            f"You beat {lose.name} on {t.name}" + (f" (+{delta} rating, now {wq.result['rating']})" if t.game_rated else "") + f". {after}",
            notes, f"You won on {t.name}",
        )  # fmt: skip
        if not strategy.keeps_winner:
            wq.status = "done"
    t.last_game = {"id": g.id, "winner": win.name, "loser": lose.name, "at": now}
    t.game = None
    if not strategy.keeps_winner:  # nobody keeps the table: the next players are called from the queue
        t.champ = t.challenger = None
        return
    t.champ = Seat(
        pid=win.pid,
        name=win.name,
        ticket=win.ticket,
        real=win.real,
        present=True,
        staff=win.staff,
        called_at=win.called_at,
    )
    t.challenger = None
    waiting = any(eligible(q, t) for q in s.queue)
    if strategy.max_wins and t.streak >= strategy.max_wins and waiting:
        log_feed(
            s,
            now,
            "table",
            f"{win.name} won {t.streak} in a row and hands over {t.name} (house rule: max {strategy.max_wins})",
        )
        if wq:
            wq.status = "done"
            wq.result["stayOn"] = False
            wq.result["retired"] = True
            text_ticket(
                s,
                now,
                wq.ticket,
                f"You won {t.streak} in a row. House rule: the table goes to the next players now. Nice run!",
                notes,
            )
        t.champ = None
        t.streak = 0


# ------------------------------------------------------------------ the queue
def settle(s: VenueState, now: int, notes: list[dict[str, Any]]) -> None:
    """Move every table along: expire a missed check-in, promote the challenger, call the next names from the queue
    and start the game when both players are there. Repeats until nothing changes."""
    strategy = queue_strategy(s)
    changed, guard = True, 0
    while changed and guard < 30:
        guard += 1
        changed = False
        for t in s.tables:
            if t.game:
                continue
            for side in ("champ", "challenger"):
                seat: Seat | None = getattr(t, side)
                if (
                    seat
                    and not seat.present
                    and seat.real
                    and seat.called_at is not None
                    and now - seat.called_at >= CHECKIN_SEC * 1000
                ):
                    q = s.find_ticket(seat.ticket)
                    if q:
                        q.status = "missed"
                        text_ticket(
                            s, now, q.ticket,
                            f"You missed your turn at {t.name}, so the next name on the board was called. Put your name back on the board any time.",
                            notes, f"You missed your turn at {t.name}",
                        )  # fmt: skip
                    log_feed(s, now, "queue", f"{seat.name} missed the check-in for {t.name}")
                    setattr(t, side, None)
                    changed = True
            if not t.champ and t.challenger:
                t.champ, t.challenger, t.streak = t.challenger, None, 0
                changed = True
            called: list[tuple[Ticket, str]] = []
            empty = [side for side in ("champ", "challenger") if not getattr(t, side)]
            if empty:
                waiting = [x for x in s.queue if eligible(x, t)]
                other = (
                    getattr(t, "challenger" if empty[0] == "champ" else "champ") if len(empty) == 1 else None
                )
                picks = strategy.choose(
                    [Waiter(x.ticket, x.joined_at, rating_of(s, x.pid)) for x in waiting],
                    len(empty),
                    Seated(rating_of(s, other.pid)) if other else None,
                    now,
                )
                for side, ticket in zip(empty, picks, strict=False):
                    q = s.find_ticket(ticket)
                    assert q is not None
                    q.status, q.table, q.called_at, q.seat = "called", t.id, now, side
                    setattr(t, side, seat_from_ticket(q, now))
                    log_feed(s, now, "queue", f"{q.name} was called to {t.name}")
                    called.append((q, side))
                    changed = True
            for q, side in called:  # after both seats are filled, so the message can name the opponent
                opp = t.challenger if side == "champ" else t.champ
                text_ticket(
                    s, now, q.ticket,
                    f"It's your turn! Go to {t.name}" + (f" to play {opp.name}" if opp else "")
                    + f". Check in within {round(CHECKIN_SEC / 60)} minutes, or your spot goes to the next name on the board.",
                    notes, f"Your table is ready: {t.name}" + (f" vs {opp.name}" if opp else ""),
                    (("I'm at the table", "checkin", None, ""),),
                )  # fmt: skip
            if t.champ and t.challenger and t.champ.present and t.challenger.present:
                start_game(s, t, now)
                changed = True


def etas(s: VenueState, now: int) -> dict[str, dict[str, Any] | None]:
    """When each waiting player can expect a table: the earliest one free for their game type, plus an average game.

    Game lengths are the measured averages (`queue/eta.py`). Where the winner stays, each waiting player takes one game
    of a table (the winner is already there); where both leave, two waiting players share each game. The order is the
    order they joined, which is exactly right for winner stays on and round robin and an estimate for skill matching
    (which may call a later joiner first, but never one that has waited past the limit)."""
    strategy = queue_strategy(s)
    per_game = 1 if strategy.keeps_winner else 2
    avg = {t.id: queue_eta.average_minutes(s.durations, t.game_type) * MIN for t in s.tables}
    free: dict[str, float] = {}
    open_seats: dict[str, int] = {}
    for t in s.tables:
        if t.game:
            free[t.id], open_seats[t.id] = max(now + 2 * MIN, t.game.started_at + avg[t.id]), per_game
        elif t.champ and t.challenger:
            free[t.id], open_seats[t.id] = now + 2 * MIN, per_game
        else:  # a table with nobody, or with one player waiting for an opponent
            lone = bool(t.champ or t.challenger)
            free[t.id], open_seats[t.id] = now, (1 if lone and per_game == 2 else per_game)
    out: dict[str, dict[str, Any] | None] = {}
    for q in (x for x in s.queue if x.status == "waiting"):
        cands = [t for t in s.tables if t.game_type == q.game_type and (not q.ref_only or t.ref)]
        if not cands:
            out[q.ticket] = None
            continue
        best = cands[0]
        for t in cands:
            if free[t.id] < free[best.id]:
                best = t
        out[q.ticket] = {"min": max(0, js_round((free[best.id] - now) / MIN)), "table": best.name}
        open_seats[best.id] -= 1
        if (
            open_seats[best.id] <= 0
        ):  # the game that table was waiting to start has its players: the next one follows
            free[best.id] += avg[best.id]
            open_seats[best.id] = per_game
    return out


def waiting_position(s: VenueState, q: Ticket) -> int:
    waiting = [x for x in s.queue if x.status == "waiting"]
    return waiting.index(q) + 1 if q.status == "waiting" and q in waiting else 0


def active_ticket(s: VenueState, pid: str) -> Ticket | None:
    return next((x for x in s.queue if x.pid == pid and x.status in ACTIVE_STATUSES), None)
