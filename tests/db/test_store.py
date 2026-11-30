"""The database store: the venue survives a restart, a request is all-or-nothing, only changed rows are written, and
requests take turns."""

from __future__ import annotations

import re
import threading

import pytest
from sqlalchemy import event

from loopool.db.store import Store
from loopool.domain.actions import handle

NOW = 1_700_000_000_000


def play_a_bit(store: Store) -> None:
    with store.transaction() as v:
        handle(v, "join", {"name": "Ann", "gameType": "8-ball", "refOnly": "true"}, NOW)
        handle(v, "join", {"name": "Bob", "gameType": "8-ball", "refOnly": "true"}, NOW + 1)
        handle(v, "checkin", {"ticket": "A102"}, NOW + 2)
        handle(v, "checkin", {"ticket": "A103"}, NOW + 3)
        handle(v, "shot", {"table": "T1", "event": '{"potted": [], "firstContact": 1}'}, NOW + 4)
        handle(
            v,
            "account_create",
            {"email": "a@example.com", "password": "abcdef0123456789", "name": "Ann"},
            NOW + 5,
        )
        handle(v, "venue_save", {"profile": '{"name": "Rack Room"}'}, NOW + 6)


def test_a_new_database_starts_with_an_empty_venue_and_four_tables():
    v = Store("sqlite://").read()
    assert [t.id for t in v.tables] == ["T1", "T2", "T3", "T4"] and v.tables[0].ref and not v.tables[1].ref
    assert v.players == {} and v.queue == [] and v.venue["name"] == "Loopool"


def test_the_venue_survives_a_restart(tmp_path):
    url = f"sqlite:///{tmp_path}/venue.db"
    first = Store(url)
    play_a_bit(first)
    before = first.read().to_dict()
    first.engine.dispose()
    again = Store(url)  # a new process opening the same file
    after = again.read().to_dict()
    assert after == before
    assert after["tables"][0]["game"]["shots"][0]["no"] == 1 and after["venue"]["name"] == "Rack Room"
    assert after["accounts"]["a@example.com"]["name"] == "Ann" and [q["name"] for q in after["queue"]] == [
        "Ann",
        "Bob",
    ]


def test_a_request_that_fails_part_way_saves_nothing(tmp_path):
    store = Store(f"sqlite:///{tmp_path}/v.db")
    with pytest.raises(RuntimeError), store.transaction() as v:
        handle(v, "join", {"name": "Ann", "gameType": "8-ball"}, NOW)
        raise RuntimeError("boom")
    assert store.read().queue == []


def test_only_the_rows_that_changed_are_written():
    store = Store("sqlite://")
    play_a_bit(store)
    writes: list[tuple[str, str]] = []

    def spy(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        m = re.match(r"\s*(INSERT INTO|UPDATE|DELETE FROM)\s+(\w+)", statement, re.IGNORECASE)
        if m:
            writes.append((m.group(1).split()[0].upper(), m.group(2)))

    event.listen(store.engine, "before_cursor_execute", spy)
    with store.transaction() as v:
        handle(v, "state", {}, NOW + 99)  # a request that changes nothing
    assert writes == []
    with store.transaction() as v:
        v.players["p_ann_102"].rating += 5  # one player's rating changes
    assert writes == [("UPDATE", "players")]


def test_requests_take_turns_and_no_update_is_lost():
    store = Store("sqlite://")

    def join(i: int) -> None:
        with store.transaction() as v:
            handle(v, "join", {"name": f"Player{i}", "gameType": "9-ball"}, NOW + i)

    threads = [threading.Thread(target=join, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    v = store.read()
    assert (
        len(v.players) == 20 and len({q.ticket for q in v.queue}) == 20
    )  # every join counted, no ticket twice


def test_shots_are_kept_with_their_full_record():
    store = Store("sqlite://")
    sid = store.record_shot("T1", "g1", 3, NOW, {"potted": [{"identity": 4}]}, score=80)
    store.record_shot("T2", "g9", 1, NOW + 1, {"potted": []})
    assert sid == 1
    rows = store.shots(table_id="T1")
    assert [(r["game_id"], r["shot_no"], r["score"], r["record"]) for r in rows] == [
        ("g1", 3, 80, {"potted": [{"identity": 4}]})
    ]
    assert len(store.shots()) == 2 and store.shots(game_id="g9")[0]["table_id"] == "T2"


def test_undo_snapshots_are_stored_and_come_back():
    store = Store("sqlite://")
    with store.transaction() as v:
        handle(v, "start_match", {"table": "T1", "players": "Lee, Sam"}, NOW)
        handle(v, "shot", {"table": "T1", "event": '{"potted": [], "firstContact": 1}'}, NOW + 1)
    assert store.read().tables[0].game.shots and len(store.read().undo["T1"]) == 2
    with store.transaction() as v:
        out = handle(v, "undo", {"table": "T1"}, NOW + 2)
        assert out.ok
    v = store.read()
    assert v.tables[0].game.shots == [] and len(v.undo["T1"]) == 1


# ------------------------------------------------------------------ ratings (Phase 7)
def test_glicko_ratings_survive_a_restart_to_the_last_bit(tmp_path):
    url = f"sqlite:///{tmp_path}/venue.db"
    store = Store(url)
    with store.transaction() as v:
        handle(v, "start_match", {"table": "T1", "players": "Lee, Sam"}, NOW)
        handle(v, "end_match", {"table": "T1", "winner": "Lee"}, NOW + 1000)
        before = {p.name: (p.rating, p.rd, p.vol, p.rated_at, p.w, p.l) for p in v.players.values()}
    store.engine.dispose()
    again = Store(url).read()
    after = {p.name: (p.rating, p.rd, p.vol, p.rated_at, p.w, p.l) for p in again.players.values()}
    assert after == before and after["Lee"][0] > 1600 and isinstance(after["Lee"][0], float)
    assert after["Lee"][3] == NOW + 1000


def test_a_database_made_before_glicko_2_gains_the_columns_and_keeps_its_players(tmp_path):
    url = f"sqlite:///{tmp_path}/old.db"
    store = Store(url)
    with store.transaction() as v:
        handle(v, "start_match", {"table": "T3", "players": "Kim, Pat"}, NOW)
    store.engine.dispose()
    # make it look like a version-1 database: no rd / vol / rated_at, an Elo-era rating, schema version 1
    import sqlite3

    db = sqlite3.connect(tmp_path / "old.db")
    for col in ("rd", "vol", "rated_at"):
        db.execute(f"ALTER TABLE players DROP COLUMN {col}")
    db.execute("UPDATE players SET rating = 1234 WHERE name = 'Kim'")
    db.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    db.commit()
    assert "rd" not in [r[1] for r in db.execute("PRAGMA table_info(players)")]
    db.close()

    reopened = Store(url)
    kim = next(p for p in reopened.read().players.values() if p.name == "Kim")
    assert (kim.rating, kim.rd, kim.vol, kim.rated_at) == (
        1234,
        350.0,
        0.06,
        None,
    )  # kept, with new-player uncertainty
    with reopened.transaction() as v:  # and it can be rated and saved
        handle(v, "start_match", {"table": "T1", "players": "Kim, Lee"}, NOW + 5000)
        handle(v, "end_match", {"table": "T1", "winner": "Kim"}, NOW + 6000)
    assert next(p for p in reopened.read().players.values() if p.name == "Kim").rating > 1234
    from sqlmodel import Session

    from loopool.db.models import Meta

    with Session(reopened.engine) as session:
        assert session.get(Meta, "schema_version").value == 2


def test_adding_missing_columns_is_idempotent_and_touches_nothing_else(tmp_path):
    from loopool.db.store import add_missing_columns

    store = Store(f"sqlite:///{tmp_path}/v.db")
    assert add_missing_columns(store.engine) == []


# ------------------------------------------------------------------ the queue setting and measured games (Phase 8)
def test_the_queue_setting_and_the_game_lengths_survive_a_restart(tmp_path):
    url = f"sqlite:///{tmp_path}/venue.db"
    store = Store(url)
    with store.transaction() as v:
        handle(v, "queue_save", {"strategy": "round_robin", "maxWaitMin": "25"}, NOW)
        handle(v, "start_match", {"table": "T1", "players": "Lee, Sam"}, NOW + 1000)
        handle(v, "end_match", {"table": "T1", "winner": "Lee"}, NOW + 1000 + 17 * 60_000)
    store.engine.dispose()
    again = Store(url).read()
    assert again.settings == {"queue": {"strategy": "round_robin", "maxWaitMin": 25}}
    assert again.durations == {"8-ball": [17.0]}


def test_a_new_database_and_an_older_one_without_the_setting_both_start_skill_matched(tmp_path):
    assert Store("sqlite://").read().settings == {"queue": {"strategy": "skill_matched", "maxWaitMin": 15}}
    url = f"sqlite:///{tmp_path}/old.db"
    store = Store(url)
    store.engine.dispose()
    import sqlite3

    db = sqlite3.connect(tmp_path / "old.db")
    db.execute("DELETE FROM meta WHERE key IN ('settings', 'durations')")  # a database from before Phase 8
    db.commit()
    db.close()
    old = Store(url).read()
    assert old.settings["queue"]["strategy"] == "skill_matched" and old.durations == {}
