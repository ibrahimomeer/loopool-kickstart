"""Every action a screen can send, as one function over the venue state: `handle(state, action, params, now)`.

A port of the old engine's `handle` with the same parameters, the same refusals (message and HTTP code) and the same
reply: the full public state. What it leaves out on purpose: the demo-only actions (`advance`, `skip`, `reset`), the
pretend players, and the photo-reading AI path (`shot_ai`). Authorisation (who may call staff and bar actions) is not
decided here but by the API layer, which knows who is asking.

The state is changed in place, like the old engine; the caller (the API's transaction) saves it afterwards.
"""

from __future__ import annotations

import copy
import re
import secrets
from dataclasses import dataclass, field
from typing import Any

from ..queue import strategies as queue_settings
from . import auth
from . import lifecycle as life
from .public_state import public_state
from .rules import engine as rules
from .rules.types import (
    DEFAULT_OPTIONS,
    GAME_TYPES,
    RuleError,
    RuleOptions,
    ShotInput,
)
from .state import UNDO_DEPTH, Seat, TableState, Ticket, VenueState, log_feed
from .venue import read_json, venue_action

STAFF_ACTIONS = (
    "start_match",
    "switch_turn",
    "foul",
    "set_group",
    "end_match",
    "next_match",
    "undo",
    "reset_table",
)
BAR_ACTIONS = ("venue_save", "venue_open", "venue_delete", "event_save", "event_remove", "queue_save")
EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


@dataclass
class Outcome:
    response: dict[str, Any]
    notify: list[dict[str, Any]] = field(
        default_factory=list
    )  # messages to email (the caller decides if it can)
    finished: list[dict[str, Any]] | None = None  # games that finished in this request (history rows)

    @property
    def ok(self) -> bool:
        return self.response.get("ok") is not False


def new_key() -> str:
    """A per-ticket secret for the links in emails (never shown to anyone else)."""
    return secrets.token_urlsafe(6)


class _Fail(Exception):
    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.message, self.code = message, code


def _truthy(v: Any) -> bool:
    return v is True or v in ("true", "1")


def handle(
    s: VenueState,
    action: str,
    p: dict[str, Any],
    now: int,
    options: RuleOptions = DEFAULT_OPTIONS,
) -> Outcome:
    s.ratings = options.ratings
    notes: list[dict[str, Any]] = []
    fin_before = s.finished
    extra: dict[str, Any] = {}
    ticket = p.get("ticket")
    try:
        if p.get("k") not in (None, ""):
            kq = s.find_ticket(ticket)
            if not kq or not kq.key or kq.key != str(p["k"]):
                raise _Fail("This link doesn't match a ticket.", 403)
        life.settle(s, now, notes)
        ticket = _dispatch(s, action, p, now, notes, options, extra) or ticket
    except _Fail as f:
        return Outcome(
            {
                **public_state(s, now, p.get("ticket"), p.get("player")),
                "ok": False,
                "error": f.message,
                "code": f.code,
            },
            notes,
        )
    except RuleError as e:
        return Outcome(
            {
                **public_state(s, now, p.get("ticket"), p.get("player")),
                "ok": False,
                "error": e.message,
                "code": e.code,
            },
            notes,
        )
    n = s.finished - fin_before
    finished = s.history[:n] if n > 0 else None
    return Outcome({**public_state(s, now, ticket, p.get("player")), **extra}, notes, finished)


# ------------------------------------------------------------------ undo (the table, players, results and queue)
def push_undo(s: VenueState, t: TableState) -> None:
    stack = s.undo.setdefault(t.id, [])
    stack.append(
        copy.deepcopy(
            {
                "table": _table_dict(t),
                "players": {k: v.__dict__ for k, v in s.players.items()},
                "history": s.history,
                "queue": [q.__dict__ for q in s.queue],
                "finished": s.finished,
                "durations": s.durations,
            }
        )
    )
    if len(stack) > UNDO_DEPTH:
        stack.pop(0)


def pop_undo(s: VenueState, t: TableState) -> None:
    if s.undo.get(t.id):
        s.undo[t.id].pop()


def _table_dict(t: TableState) -> dict[str, Any]:
    return VenueState(tables=[t]).to_dict()["tables"][0]


def do_undo(s: VenueState, t: TableState, now: int) -> bool:
    stack = s.undo.get(t.id)
    if not stack:
        return False
    snap = stack.pop()
    restored = VenueState.from_dict(
        {
            "tables": [snap["table"]],
            "players": snap["players"],
            "queue": snap["queue"],
            "history": snap["history"],
            "finished": snap["finished"],
            "durations": snap.get("durations", {}),
        }
    )
    old = t
    new_table = restored.tables[0]
    new_table.camera_on = old.camera_on  # a runtime fact about the camera, not part of the game
    s.tables[s.tables.index(old)] = new_table
    s.players, s.history, s.queue, s.finished, s.durations = (
        restored.players,
        restored.history,
        restored.queue,
        restored.finished,
        restored.durations,
    )
    log_feed(s, now, "table", f"Staff undid the last change on {new_table.name}")
    return True


# ------------------------------------------------------------------ the dispatcher
def _dispatch(
    s: VenueState,
    action: str,
    p: dict[str, Any],
    now: int,
    notes: list[dict[str, Any]],
    options: RuleOptions,
    extra: dict[str, Any],
) -> str | None:
    q = s.find_ticket(p.get("ticket"))
    if action == "state":
        return None
    if action == "join":
        return _join(s, p, now, notes)
    if action == "checkin":
        t = life.table_of(s, q)
        side = life.side_of(t, q)
        if not q or q.status != "called" or not side:
            raise _Fail("You haven't been called to a table yet.")
        getattr(t, side).present = True
        log_feed(s, now, "queue", f"{q.name} checked in at {t.name}")
        life.settle(s, now, notes)
        return None
    if action == "leave":
        if not q:
            raise _Fail("Ticket not found.")
        t = life.table_of(s, q)
        side = life.side_of(t, q)
        if t and t.game:
            raise _Fail("Finish your game first.")
        if t and side:
            setattr(t, side, None)
            if side == "champ":
                t.streak = 0
        q.status = "left"
        log_feed(s, now, "queue", f"{q.name} left the queue")
        life.settle(s, now, notes)
        return None
    if action == "shot":
        return _shot_event(s, p, now, notes, options)
    if action == "flag":
        t = life.table_of(s, q)
        side = life.side_of(t, q)
        g = t.game if t else None
        if not g or g.mode != "camera" or g.status != "live" or not g.shots:
            raise _Fail("There's no shot to flag right now.")
        assert q and t and side
        res = rules.flag_shot(g, side, q.name, now)  # type: ignore[arg-type]
        t.game = res.game
        life.apply_effects(s, t, res.effects, now, notes)
        return None
    if action == "vote":
        t = life.table_of(s, q)
        side = life.side_of(t, q)
        g = t.game if t else None
        if not g or g.status != "review" or not side:
            raise _Fail("There's nothing to review.")
        assert q and t
        res = rules.cast_vote(g, side, p.get("vote"), q.name, now)  # type: ignore[arg-type]
        t.game = res.game
        life.apply_effects(s, t, res.effects, now, notes)
        life.settle(s, now, notes)
        return None
    if action == "staff":
        t = s.table(str(p.get("table")))
        g = t.game if t else None
        if not t or not g or g.status != "review":
            raise _Fail("No review waiting on that table.")
        push_undo(s, t)
        res = rules.staff_resolve(g, str(p.get("decision")), now)
        t.game = res.game
        life.apply_effects(s, t, res.effects, now, notes)
        return None
    if action == "report":
        t = life.table_of(s, q)
        side = life.side_of(t, q)
        g = t.game if t else None
        if not g or g.mode != "manual" or not side:
            raise _Fail("No game to report.")
        assert q and t
        res = rules.report_result(g, side, str(p.get("result")), q.name, now)  # type: ignore[arg-type]
        t.game = res.game
        life.apply_effects(s, t, res.effects, now, notes)
        life.settle(s, now, notes)
        return None
    if action == "confirm":
        t = life.table_of(s, q)
        side = life.side_of(t, q)
        g = t.game if t else None
        if not g or g.status != "confirm" or not side:
            raise _Fail("Nothing to confirm.")
        assert t
        push_undo(s, t)
        res = rules.confirm_result(g, side, now)  # type: ignore[arg-type]
        t.game = res.game
        life.apply_effects(s, t, res.effects, now, notes)
        life.settle(s, now, notes)
        return None
    if action in ("account_create", "account_login"):
        _account(s, action, p, now, extra)
        return None
    if action in (
        "venue_save",
        "venue_open",
        "venue_delete",
        "event_save",
        "event_remove",
        "event_join",
        "event_leave",
    ):
        err = venue_action(s, action, p, now)
        if err:
            raise _Fail(err)
        return None
    if action == "queue_save":
        _queue_save(s, p, now)
        return None
    if action not in STAFF_ACTIONS:
        raise _Fail(f"Unknown action: {action}")
    return _staff(s, action, p, now, notes)


def _queue_save(s: VenueState, p: dict[str, Any], now: int) -> None:
    """The bar app's choice of who plays whom: `strategy` (winner_stays, round_robin or skill_matched) and, for skill
    matching, `maxWaitMin`. Seats are always filled as soon as someone can take them, so there is nothing to redo: the
    new strategy decides the next time a table needs players or a game ends."""
    try:
        s.settings = {
            **s.settings,
            **queue_settings.validate(p.get("strategy"), p.get("maxWaitMin"), s.settings),
        }
    except ValueError as e:
        raise _Fail(str(e)) from e
    log_feed(s, now, "table", f"The queue now runs as: {life.queue_strategy(s).label}")


def _join(s: VenueState, p: dict[str, Any], now: int, notes: list[dict[str, Any]]) -> str | None:
    name = str(p.get("name") or "").strip()[:24]
    if not name:
        raise _Fail("Please enter your name.")
    game_type = p.get("gameType") if p.get("gameType") in GAME_TYPES else "8-ball"
    ref_only = _truthy(p.get("refOnly")) and game_type == "8-ball"
    em = str(p.get("email") or "").strip()[:80]
    email = em if EMAIL.match(em) else ""
    if em and not email:
        raise _Fail("That email address doesn't look right.")
    acct = s.accounts.get(email.lower()) if email else None
    if acct and not auth.proves_account(acct, p):
        raise _Fail(f"There's an account for {email}. Log in to join the queue.", 401)
    pid = next((k for k, pl in s.players.items() if pl.name.lower() == name.lower()), None)
    # Already on the board or at a table under this name: if it's the same person (same ticket or same email), hand
    # their ticket back instead of refusing, so a lost page or a second tap never locks them out.
    active = life.active_ticket(s, pid) if pid else None
    if active:
        same = (p.get("ticket") and p["ticket"] == active.ticket) or (
            email and active.email and active.email.lower() == email.lower()
        )
        if not same:
            raise _Fail(
                f"{name} is already on the board. Use a different name, or the email you joined with."
            )
        return active.ticket
    if not pid:
        pid = f"p_{re.sub(r'[^a-z0-9]+', '', name.lower())}_{s.seq + 1}"
        s.new_player(pid, name)
    s.seq += 1
    ticket = f"A{s.seq}"
    s.queue.append(
        Ticket(
            ticket=ticket,
            pid=pid,
            name=name,
            game_type=game_type,
            ref_only=ref_only,
            real=True,
            status="waiting",
            joined_at=now,
            email=email,
            key=new_key(),
        )
    )
    log_feed(
        s, now, "queue", f"{name} joined the queue ({game_type}{', camera table only' if ref_only else ''})"
    )
    life.text_ticket(
        s, now, ticket,
        f"You're on the board at {s.venue['name']} with ticket {ticket}. "
        + ("We'll email you when your table is ready." if email else "Keep this page open: it tells you when your table is ready."),
        notes, f"You're on the board: ticket {ticket}",
    )  # fmt: skip
    life.settle(s, now, notes)
    return ticket


def _account(s: VenueState, action: str, p: dict[str, Any], now: int, extra: dict[str, Any]) -> None:
    """Player accounts (domain/auth.py): the password is hashed here, and a correct one is answered with a token."""
    email = str(p.get("email") or "").strip().lower()
    password = str(p.get("password") or "")
    if not EMAIL.match(email):
        raise _Fail("Enter the email you play with.")
    if not auth.MIN_PASSWORD <= len(password) <= auth.MAX_PASSWORD:
        raise _Fail("Choose a password of at least 6 characters.")
    a = s.accounts.get(email)
    if action == "account_create":
        name = str(p.get("name") or "").strip()[:24]
        if not name:
            raise _Fail("Please enter your name.")
        if a:
            raise _Fail("There's already an account for this email. Log in instead.", 409)
        a = s.accounts[email] = {
            "name": name,
            "email": email,
            "hash": auth.hash_password(password),
            "at": now,
        }
    elif not a or not auth.verify_password(password, a["hash"]):
        raise _Fail("That email and password don't match.", 401)
    assert a is not None
    extra["account"] = {"name": a["name"], "email": a["email"], "token": auth.add_token(a)}


# ------------------------------------------------------------------ shots
def _shot_event(
    s: VenueState, p: dict[str, Any], now: int, notes: list[dict[str, Any]], options: RuleOptions
) -> None:
    t = s.table(str(p.get("table") or "T1"))
    ev = p.get("event")
    if isinstance(ev, str):
        ev = read_json(ev)
        if ev is None:
            raise _Fail("The shot event is not valid JSON.")
    if not t or not ev:
        raise _Fail("Missing table or shot event.")
    camera_shot(s, t, ShotInput.from_event(ev), now, notes, options)


def camera_shot(
    s: VenueState,
    t: TableState,
    ev: ShotInput,
    now: int,
    notes: list[dict[str, Any]],
    options: RuleOptions = DEFAULT_OPTIONS,
) -> Any:
    """Apply a shot to the table's game: the rules decide, the venue records (feed, messages, player stats)."""
    g = t.game
    if g is None:
        raise RuleError(f"The camera is not following a game on {t.name} right now.", 409)
    s.ratings = options.ratings
    push_undo(s, t)
    try:
        res = rules.apply_shot(g, ev, now, options)
    except RuleError:
        pop_undo(s, t)
        raise
    t.game = res.game
    shot = res.shot
    assert shot is not None
    score = shot.measured.get("score")
    if score is not None:
        seat: Seat | None = getattr(t, shot.side)
        player = s.players.get(seat.pid) if seat else None
        if player:
            player.shots += 1
            player.score_sum += int(score)
            player.best = max(player.best, int(score))
            if shot.fouls:
                player.fouls += 1
    life.apply_effects(s, t, res.effects, now, notes)
    return res


# ------------------------------------------------------------------ staff
def _not_live_message(t: TableState) -> str:
    g = t.game
    if not g:
        return f"No game is being played on {t.name}."
    if g.mode != "camera":
        return (
            f"The camera is not following this game on {t.name}"
            if life.is_refereed(t)
            else f"{t.name} has no camera"
        ) + ", so staff can only declare the winner or clear the table."
    if g.status == "review":
        return f"Play on {t.name} is paused for a foul review. Decide the review first."
    return f"The game on {t.name} is over. The players are confirming the result."


def _side_by_name(t: TableState, name: Any) -> str | None:
    n = str(name or "").strip().lower()
    return next(
        (sd for sd in ("champ", "challenger") if getattr(t, sd) and getattr(t, sd).name.lower() == n), None
    )


def _staff(s: VenueState, action: str, p: dict[str, Any], now: int, notes: list[dict[str, Any]]) -> None:
    t = s.table(str(p.get("table") or "T1").upper())
    if not t:
        raise _Fail("Unknown table.")
    g = t.game
    live = bool(g and g.mode == "camera" and g.status == "live")
    if action == "undo":
        if not do_undo(s, t, now):
            raise _Fail(f"Nothing to undo on {t.name}.")
        return
    if action == "start_match":
        _start_match(s, t, p, now, notes)
        return
    if action == "next_match":
        life.settle(s, now, notes)
        if not t.game and not (t.champ and t.challenger):
            raise _Fail(f"Nobody is waiting in the queue for {t.name}.")
        return
    if action == "reset_table":
        push_undo(s, t)
        for seat in (t.champ, t.challenger):
            q = s.find_ticket(seat.ticket) if seat and seat.ticket else None
            if q and q.status in ("called", "playing"):
                q.status = "done"
        t.game, t.champ, t.challenger, t.streak, t.frame_at, t.practice = None, None, None, 0, None, None
        log_feed(s, now, "table", f"Staff cleared {t.name}")
        life.settle(s, now, notes)
        return
    if action == "end_match":
        if not g:
            raise _Fail(f"No game being played on {t.name}.")
        winner = _side_by_name(t, p.get("winner"))
        if not winner:
            names = " or ".join(x.name for x in (t.champ, t.challenger) if x)
            raise _Fail(f"Pick the winner: {names}.")
        push_undo(s, t)
        life.finish_game(s, t, winner, now, notes, "ended by staff")
        life.settle(s, now, notes)
        return
    if not live:
        raise _Fail(_not_live_message(t))
    assert g is not None
    push_undo(s, t)
    try:
        if action == "switch_turn":
            res = rules.staff_switch_turn(g, now)
        elif action == "foul":
            res = rules.staff_foul(g, now)
        else:
            res = rules.staff_set_group(g, str(p.get("player") or ""), str(p.get("group") or ""), now)
    except RuleError as e:
        pop_undo(s, t)
        raise _Fail(e.message, e.code) from e
    t.game = res.game
    life.apply_effects(s, t, res.effects, now, notes)


def _start_match(
    s: VenueState, t: TableState, p: dict[str, Any], now: int, notes: list[dict[str, Any]]
) -> None:
    names = [x.strip() for x in str(p.get("players") or "").split(",") if x.strip()]
    if len(names) != 2 or names[0].lower() == names[1].lower():
        raise _Fail("A match needs two different player names.")
    g = t.game
    if g and g.status != "confirm" and str(p.get("force")) != "1":
        raise _Fail(f"A game is being played on {t.name}. Replace it?", 409)
    push_undo(s, t)
    n = re.sub(r"[^0-9]", "", str(p.get("gameType") or p.get("game_type") or "8"))
    t.game_type = f"{n}-ball" if n in ("8", "9", "10") else "8-ball"
    for seat in (t.champ, t.challenger):
        q = s.find_ticket(seat.ticket) if seat and seat.ticket else None
        if q and q.status in ("called", "playing"):
            q.status = "done"

    def seat_for(name: str, side: str) -> Seat:
        pid = life.find_pid(s, name, True)
        assert pid
        q = next((x for x in s.queue if x.pid == pid and x.status in ("waiting", "called")), None)
        if q:
            q.status, q.table, q.seat = "playing", t.id, side
        return Seat(
            pid=pid,
            name=s.players[pid].name,
            ticket=q.ticket if q else None,
            real=bool(q),
            staff=not q,
            present=True,
        )

    t.game, t.streak, t.frame_at, t.practice = None, 0, None, None
    t.challenger = seat_for(names[0], "challenger")
    t.champ = seat_for(names[1], "champ")
    t.breaker = "challenger"  # the first name breaks
    log_feed(s, now, "table", f"Staff started {names[0]} vs {names[1]} ({t.game_type}) on {t.name}")
    life.start_game(s, t, now)
