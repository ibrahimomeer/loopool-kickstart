"""The venue as data: players, tables with their seats and game, the queue, results, the feed and the bar profile.

This is the old engine's state object `S`, as typed Python. It is plain data that converts to and from JSON, so the
database layer can keep it (db/store.py) and the actions (actions.py) can be pure functions over it. A table holds
a `Game` from the rules engine while one is being played.

Times are epoch milliseconds, as everywhere in the UI contract.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

from ..queue.strategies import default_settings
from ..ratings.system import Glicko2System, RatingSystem
from .rules.types import Game

HISTORY_KEEP = 20
FEED_KEEP = 40
OUTBOX_KEEP = 40
UNDO_DEPTH = 8
TICKET_STATUSES = ("waiting", "called", "playing", "done", "left", "missed")
ACTIVE_STATUSES = ("waiting", "called", "playing")


@dataclass
class Player:
    pid: str
    name: str
    # The rating system's three numbers (Glicko-2: rating, deviation, volatility) and when the last rated game was. A new
    # player is made with `VenueState.new_player`, which asks the rating system for its starting values.
    rating: float = 1500.0
    rd: float = 350.0
    vol: float = 0.06
    rated_at: int | None = None
    w: int = 0
    l: int = 0  # noqa: E741
    shots: int = 0  # shots with a score
    score_sum: int = 0
    fouls: int = 0
    best: int = 0


@dataclass
class Seat:
    """One of the two places at a table. `real`: the player has a ticket (a phone); `staff`: put there by staff."""

    pid: str
    name: str
    ticket: str | None = None
    real: bool = False
    present: bool = False
    staff: bool = False
    called_at: int | None = None


@dataclass
class Ticket:
    """A place in the queue (and later the player's handle on their own game)."""

    ticket: str
    pid: str
    name: str
    game_type: str
    ref_only: bool = False
    real: bool = True
    status: str = "waiting"
    joined_at: int = 0
    email: str = ""
    key: str = ""  # per-ticket secret for the links in emails
    table: str | None = None
    called_at: int | None = None
    seat: str | None = None
    result: dict[str, Any] | None = None


@dataclass
class TableState:
    id: str
    name: str
    ref: bool = False  # a camera table: rated games, camera-only players
    game_type: str = "8-ball"
    champ: Seat | None = None
    challenger: Seat | None = None
    streak: int = 0
    game: Game | None = None
    game_rated: bool = False
    last_game: dict[str, Any] | None = None
    frame_at: int | None = None  # when the latest camera snapshot was taken
    practice: dict[str, Any] | None = None  # the last shot taken with no game on
    breaker: str | None = None  # who breaks the next game ("challenger" unless staff started it)
    camera_on: bool = (
        False  # a camera source is running for this table (set by the pipeline, not saved as state)
    )


@dataclass
class VenueState:
    players: dict[str, Player] = field(default_factory=dict)
    tables: list[TableState] = field(default_factory=list)
    queue: list[Ticket] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)  # newest first
    feed: list[dict[str, Any]] = field(default_factory=list)  # oldest first
    outbox: list[dict[str, Any]] = field(default_factory=list)
    venue: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    directory: list[dict[str, Any]] = field(default_factory=list)
    accounts: dict[str, dict[str, Any]] = field(default_factory=dict)
    seq: int = 101
    event_seq: int = 100
    finished: int = 0
    undo: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # table id -> snapshots, newest last
    base: str = ""  # the public URL, for the links in messages
    settings: dict[str, Any] = field(
        default_factory=default_settings
    )  # the venue's choices (the queue strategy)
    durations: dict[str, list[float]] = field(
        default_factory=dict
    )  # minutes the last games of each type took

    def __post_init__(self) -> None:
        # Not data (never saved, never in a snapshot's dict): how ratings work. `handle` sets it from the options.
        self.ratings: RatingSystem = Glicko2System()

    def new_player(self, pid: str, name: str) -> Player:
        p = Player(pid=pid, name=name, **self.ratings.start_fields())
        self.players[pid] = p
        return p

    def table(self, table_id: str) -> TableState | None:
        return next((t for t in self.tables if t.id == table_id), None)

    def find_ticket(self, ticket: str | None) -> Ticket | None:
        return next((q for q in self.queue if q.ticket == ticket), None) if ticket else None

    # ---- storage
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VenueState:
        d = copy.deepcopy(d)
        d["players"] = {k: Player(**v) for k, v in d.get("players", {}).items()}
        d["queue"] = [Ticket(**q) for q in d.get("queue", [])]
        d["tables"] = [_table_from_dict(t) for t in d.get("tables", [])]
        return cls(**d)

    def snapshot(self) -> VenueState:
        return copy.deepcopy(self)


def _table_from_dict(t: dict[str, Any]) -> TableState:
    t = dict(t)
    for side in ("champ", "challenger"):
        t[side] = Seat(**t[side]) if t.get(side) else None
    t["game"] = Game.from_dict(t["game"]) if t.get("game") else None
    return TableState(**t)


def new_venue_state(table_count: int = 4, camera_tables: tuple[str, ...] = ("T1",)) -> VenueState:
    """An empty venue: the bar profile defaults and `table_count` tables, the first (Table 1) a camera table. No
    pretend players, no pretend games: those were demo fakery in the old engine."""
    from .venue import venue_profile

    tables = [
        TableState(
            id=f"T{i}",
            name=f"Table {i}",
            ref=f"T{i}" in camera_tables,
            game_type="8-ball" if i % 2 == 1 else "9-ball",
        )
        for i in range(1, table_count + 1)
    ]
    return VenueState(tables=tables, venue=venue_profile({}, table_count))


def log_feed(s: VenueState, now: int, kind: str, text: str, ref: dict[str, Any] | None = None) -> None:
    """A line in the activity feed (the newest 40 are kept)."""
    s.feed.append({"at": now, "kind": kind, "text": text, **(ref or {})})
    if len(s.feed) > FEED_KEEP:
        del s.feed[: len(s.feed) - FEED_KEEP]
