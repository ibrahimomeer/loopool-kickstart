"""The database tables (SQLModel on SQLite).

The venue is small (a handful of tables, dozens of players and tickets) and every request needs a consistent view of
all of it, so the store (store.py) loads it whole into a `VenueState`, lets the actions change it, and writes back only
the rows that changed, in one transaction. The tables hold the stable pieces as columns that can be queried
(who, what rating, which ticket) and the rest as JSON (a table's seats and game, a ticket's result).

Shots are kept for good, with the full ShotRecord the camera pipeline measured, so ratings, shot statistics and
replays can be rebuilt from them.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel

SCHEMA_VERSION = 2  # 2: players have rd, vol and rated_at (Glicko-2); older databases get the columns added


class Meta(SQLModel, table=True):
    """Single values: the schema version, the ticket counter, the bar profile, events, accounts' list is its own table."""

    key: str = Field(primary_key=True)
    value: Any = Field(default=None, sa_column=Column(JSON))


class PlayerRow(SQLModel, table=True):
    __tablename__ = "players"
    pid: str = Field(primary_key=True)
    name: str = Field(index=True)
    rating: float = 1500.0
    rd: float = 350.0
    vol: float = 0.06
    rated_at: int | None = None
    w: int = 0
    l: int = 0  # noqa: E741
    shots: int = 0
    score_sum: int = 0
    fouls: int = 0
    best: int = 0


class TableRow(SQLModel, table=True):
    __tablename__ = "tables"
    id: str = Field(primary_key=True)
    name: str
    ref: bool = False
    game_type: str = "8-ball"
    streak: int = 0
    game_rated: bool = False
    frame_at: int | None = None
    breaker: str | None = None
    champ: Any = Field(default=None, sa_column=Column(JSON))
    challenger: Any = Field(default=None, sa_column=Column(JSON))
    last_game: Any = Field(default=None, sa_column=Column(JSON))
    practice: Any = Field(default=None, sa_column=Column(JSON))
    game: Any = Field(default=None, sa_column=Column(JSON))  # the rules engine's Game, as JSON


class TicketRow(SQLModel, table=True):
    __tablename__ = "tickets"
    ticket: str = Field(primary_key=True)
    pid: str = Field(index=True)
    name: str
    status: str = Field(index=True)
    game_type: str = "8-ball"
    ref_only: bool = False
    real: bool = True
    joined_at: int = 0
    email: str = ""
    key: str = ""
    table: str | None = None
    called_at: int | None = None
    seat: str | None = None
    result: Any = Field(default=None, sa_column=Column(JSON))
    position: int = 0  # order in the queue


class AccountRow(SQLModel, table=True):
    __tablename__ = "accounts"
    email: str = Field(primary_key=True)
    data: Any = Field(default=None, sa_column=Column(JSON))


class ListRow(SQLModel, table=True):
    """The short ordered lists the UI shows: results, the activity feed and the player messages."""

    __tablename__ = "lists"
    id: int | None = Field(default=None, primary_key=True)
    kind: str = Field(index=True)  # history | feed | outbox
    position: int = 0
    data: Any = Field(default=None, sa_column=Column(JSON))


class UndoRow(SQLModel, table=True):
    __tablename__ = "undo_snapshots"
    id: int | None = Field(default=None, primary_key=True)
    table_id: str = Field(index=True)
    position: int = 0
    data: Any = Field(default=None, sa_column=Column(JSON))


class ShotRow(SQLModel, table=True):
    """Every shot the camera measured, with the full ShotRecord."""

    __tablename__ = "shots"
    id: int | None = Field(default=None, primary_key=True)
    table_id: str = Field(index=True)
    game_id: str | None = Field(default=None, index=True)
    shot_no: int | None = None
    at: int = 0
    record: Any = Field(default=None, sa_column=Column(JSON))
    score: int | None = None
