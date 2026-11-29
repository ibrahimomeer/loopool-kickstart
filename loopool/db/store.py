"""The database store: the whole venue in, the changed rows out, one transaction per request.

    with store.transaction() as venue:      # a VenueState, loaded inside the transaction
        outcome = handle(venue, "join", params, now)
    # on a clean exit the changed rows are written and committed; if the block raises, nothing is.

A lock makes the transactions one-at-a-time in this process (the plan is one process per venue), which removes the old
engine's "two requests overwrite each other" race: a request always sees the state the previous one left. SQLite runs
in WAL mode so readers (the frame and replay routes) never block the writer.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, delete, select

from ..domain.state import TableState, Ticket, VenueState, new_venue_state
from .models import (
    SCHEMA_VERSION,
    AccountRow,
    ListRow,
    Meta,
    PlayerRow,
    ShotRow,
    TableRow,
    TicketRow,
    UndoRow,
)

LISTS = ("history", "feed", "outbox")
META_KEYS = ("seq", "event_seq", "finished", "venue", "events", "directory", "base", "settings", "durations")
TABLE_FIELDS = [f.name for f in fields(TableState) if f.name != "camera_on"]
TICKET_FIELDS = [f.name for f in fields(Ticket)]


def _dump(v: Any) -> str:
    return json.dumps(v, sort_keys=True, default=str)


class Store:
    def __init__(
        self,
        url: str = "sqlite:///data/loopool.db",
        *,
        table_count: int = 4,
        camera_tables: tuple[str, ...] = ("T1",),
    ):
        self.url = url
        self._table_count, self._camera_tables = table_count, camera_tables
        kwargs: dict[str, Any] = {}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if url in ("sqlite://", "sqlite:///:memory:"):
                kwargs["poolclass"] = StaticPool  # one in-memory database shared by every connection
            else:
                Path(url.split("///", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            event.listen(self.engine, "connect", _sqlite_pragmas)
        SQLModel.metadata.create_all(self.engine)
        if url.startswith("sqlite"):
            add_missing_columns(self.engine)  # a database made by an older version gains the columns it lacks
        self.lock = threading.RLock()
        with self.lock, Session(self.engine) as session:
            version = session.get(Meta, "schema_version")
            if version is None:
                self._write_all(session, new_venue_state(table_count, camera_tables), {})
            if version is None or version.value != SCHEMA_VERSION:
                session.merge(Meta(key="schema_version", value=SCHEMA_VERSION))
                session.commit()

    # ------------------------------------------------------------------ the transaction
    @contextmanager
    def transaction(self) -> Iterator[VenueState]:
        with self.lock, Session(self.engine) as session:
            state, cache = self._load(session)
            yield state
            self._write_all(session, state, cache)
            session.commit()

    def read(self) -> VenueState:
        """The venue as it is now (a copy: changes to it are not saved)."""
        with self.lock, Session(self.engine) as session:
            return self._load(session)[0]

    # ------------------------------------------------------------------ shots
    def record_shot(
        self,
        table_id: str,
        game_id: str | None,
        shot_no: int | None,
        at: int,
        record: dict[str, Any],
        score: int | None = None,
    ) -> int:
        with self.lock, Session(self.engine) as session:
            row = ShotRow(
                table_id=table_id, game_id=game_id, shot_no=shot_no, at=at, record=record, score=score
            )
            session.add(row)
            session.commit()
            assert row.id is not None
            return row.id

    def add_words(self, row_id: int, **words: str) -> None:
        """Keep the language model's words for a shot (`tip`, `say`) beside its record. Words only: nothing else changes."""
        with self.lock, Session(self.engine) as session:
            row = session.get(ShotRow, row_id)
            if row is None:
                return
            record = dict(row.record or {})
            record["words"] = {**record.get("words", {}), **words}
            row.record = record  # a new object, so the JSON column is seen to have changed
            session.add(row)
            session.commit()

    def shots(self, table_id: str | None = None, game_id: str | None = None) -> list[dict[str, Any]]:
        with self.lock, Session(self.engine) as session:
            q = select(ShotRow).order_by(ShotRow.id)  # type: ignore[arg-type]
            if table_id:
                q = q.where(ShotRow.table_id == table_id)
            if game_id:
                q = q.where(ShotRow.game_id == game_id)
            return [
                {
                    "id": r.id,
                    "table_id": r.table_id,
                    "game_id": r.game_id,
                    "shot_no": r.shot_no,
                    "at": r.at,
                    "score": r.score,
                    "record": r.record,
                }
                for r in session.exec(q)
            ]

    # ------------------------------------------------------------------ load
    def _load(self, session: Session) -> tuple[VenueState, dict[tuple[str, str], str]]:
        cache: dict[tuple[str, str], str] = {}
        d: dict[str, Any] = {}
        meta = {m.key: m.value for m in session.exec(select(Meta))}
        for k in META_KEYS:
            if k in meta:
                d[k] = meta[k]
                cache[("meta", k)] = _dump(meta[k])
        players = {}
        for r in session.exec(select(PlayerRow)):
            row = {k: getattr(r, k) for k in PlayerRow.model_fields}
            players[r.pid] = row
            cache[("players", r.pid)] = _dump(row)
        d["players"] = players
        tables = []
        for r in session.exec(select(TableRow).order_by(TableRow.id)):  # type: ignore[arg-type]
            row = {k: getattr(r, k) for k in TABLE_FIELDS}
            tables.append(row)
            cache[("tables", r.id)] = _dump(row)
        d["tables"] = sorted(tables, key=lambda t: _natural(t["id"]))
        queue = []
        for r in session.exec(select(TicketRow).order_by(TicketRow.position)):  # type: ignore[arg-type]
            row = {k: getattr(r, k) for k in TICKET_FIELDS}
            queue.append(row)
            cache[("tickets", r.ticket)] = _dump({**row, "position": r.position})
        d["queue"] = queue
        d["accounts"] = {}
        for a in session.exec(select(AccountRow)):
            d["accounts"][a.email] = a.data
            cache[("accounts", a.email)] = _dump(a.data)
        for kind in LISTS:
            rows = session.exec(select(ListRow).where(ListRow.kind == kind).order_by(ListRow.position)).all()  # type: ignore[arg-type]
            d[kind] = [r.data for r in rows]
            cache[("list", kind)] = _dump(d[kind])
        undo: dict[str, list[Any]] = {}
        for r in session.exec(select(UndoRow).order_by(UndoRow.table_id, UndoRow.position)):  # type: ignore[arg-type]
            undo.setdefault(r.table_id, []).append(r.data)
        d["undo"] = undo
        cache[("undo", "all")] = _dump(undo)
        return VenueState.from_dict(d), cache

    # ------------------------------------------------------------------ save (only what changed)
    def _write_all(self, session: Session, state: VenueState, cache: dict[tuple[str, str], str]) -> None:
        d = state.to_dict()
        for k in META_KEYS:
            if cache.get(("meta", k)) != _dump(d[k]):
                session.merge(Meta(key=k, value=d[k]))
        for pid, row in d["players"].items():
            if cache.get(("players", pid)) != _dump(row):
                session.merge(PlayerRow(**row))
        for t in d["tables"]:
            row = {k: t[k] for k in TABLE_FIELDS}
            if cache.get(("tables", t["id"])) != _dump(row):
                session.merge(TableRow(**row))
        for i, q in enumerate(d["queue"]):
            row = {k: q[k] for k in TICKET_FIELDS}
            if cache.get(("tickets", q["ticket"])) != _dump({**row, "position": i}):
                session.merge(TicketRow(**row, position=i))
        for email, data in d["accounts"].items():
            if cache.get(("accounts", email)) != _dump(data):
                session.merge(AccountRow(email=email, data=data))
        for kind in LISTS:
            if cache.get(("list", kind)) != _dump(d[kind]):
                session.exec(delete(ListRow).where(ListRow.kind == kind))  # type: ignore[arg-type]
                for i, item in enumerate(d[kind]):
                    session.add(ListRow(kind=kind, position=i, data=item))
        if cache.get(("undo", "all")) != _dump(d["undo"]):
            session.exec(delete(UndoRow))  # type: ignore[arg-type]
            for tid, snaps in d["undo"].items():
                for i, snap in enumerate(snaps):
                    session.add(UndoRow(table_id=tid, position=i, data=snap))


def add_missing_columns(engine: Engine) -> list[str]:
    """Add to each existing SQLite table the columns the models have and it lacks (new, with their default). The only
    migration there is: it never changes or removes a column, so an older database opens in a newer version. Returns
    what it added, as "table.column"."""
    added: list[str] = []
    with engine.begin() as conn:
        for table in SQLModel.metadata.sorted_tables:
            have = {row[1] for row in conn.exec_driver_sql(f'PRAGMA table_info("{table.name}")')}
            if not have:
                continue
            for col in table.columns:
                if col.name in have:
                    continue
                ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col.type.compile(engine.dialect)}'
                default = getattr(col.default, "arg", None) if col.default is not None else None
                if isinstance(default, bool):
                    default = int(default)
                if isinstance(default, int | float):
                    ddl += f" DEFAULT {default}"
                elif isinstance(default, str):
                    ddl += " DEFAULT '" + default.replace("'", "''") + "'"
                if not col.nullable and "DEFAULT" not in ddl:
                    raise RuntimeError(f"cannot add {table.name}.{col.name}: not null and no default")
                conn.exec_driver_sql(ddl)
                added.append(f"{table.name}.{col.name}")
    return added


def _natural(table_id: str) -> tuple[str, int]:
    head = table_id.rstrip("0123456789")
    tail = table_id[len(head) :]
    return head, int(tail) if tail else 0


def _sqlite_pragmas(dbapi_connection: Any, _record: Any) -> None:
    cur = dbapi_connection.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA synchronous=NORMAL")
    cur.execute("PRAGMA foreign_keys=ON")
    cur.close()
