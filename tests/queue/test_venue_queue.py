"""The queue strategies in the venue: who is called, who stays, what a missed check-in does, and the waiting times."""

from __future__ import annotations

import pytest

from loopool.domain.actions import handle
from loopool.domain.public_state import public_state
from loopool.domain.state import new_venue_state

NOW = 1_700_000_000_000
MIN = 60_000
SEC = 1000


def venue(strategy="skill_matched", wait=15):
    """A venue with ONE 8-ball table (T1, the camera table); the other three play 9-ball."""
    s = new_venue_state()
    s.settings = {"queue": {"strategy": strategy, "maxWaitMin": wait}}
    s.table("T3").game_type = "9-ball"
    return s


def ok(s, action, params, at):
    out = handle(s, action, params, at)
    assert out.ok, out.response.get("error")
    return out


def player(s, name):
    return next(p for p in s.players.values() if p.name == name)


def join(s, name, rating, at, **kw):
    out = ok(s, "join", {"name": name, "gameType": kw.pop("game", "8-ball"), **kw}, at)
    player(s, name).rating = rating
    return out.response["me"]["ticket"]


def busy_table(s, at=NOW):
    """Staff start a game on T1 so that everyone who joins has to wait."""
    ok(s, "start_match", {"table": "T1", "players": "Xavier, Yara"}, at)
    assert s.table("T1").game


def end_game(s, winner, at):
    ok(s, "end_match", {"table": "T1", "winner": winner}, at)


def at_table(s, table="T1"):
    t = s.table(table)
    return sorted(x.name for x in (t.champ, t.challenger) if x)


def called(s):
    return sorted(q.name for q in s.queue if q.status == "called")


def waiting(s):
    return [q.name for q in s.queue if q.status == "waiting"]


# ------------------------------------------------------------------ skill matched
def test_when_the_table_frees_the_two_waiting_players_with_the_closest_ratings_are_called():
    s = venue()
    busy_table(s)
    for i, (name, r) in enumerate([("Ann", 1500), ("Bob", 1900), ("Cy", 1530), ("Di", 1100), ("Ed", 1880)]):
        join(s, name, r, NOW + (i + 1) * MIN)
    assert waiting(s) == ["Ann", "Bob", "Cy", "Di", "Ed"]
    end_game(s, "Xavier", NOW + 10 * MIN)
    assert at_table(s) == ["Bob", "Ed"] and called(s) == ["Bob", "Ed"]  # 1900 and 1880: 20 apart
    assert waiting(s) == ["Ann", "Cy", "Di"]


def test_the_oldest_waiting_player_goes_first_whatever_their_rating_once_they_hit_the_limit():
    s = venue(wait=15)
    busy_table(s)
    join(s, "Ann", 1000, NOW + 1 * MIN)  # joined first, far below everyone
    for i, (name, r) in enumerate([("Bob", 1800), ("Cy", 1801), ("Di", 1500)]):
        join(s, name, r, NOW + (2 + i) * MIN)
    end_game(s, "Xavier", NOW + 16 * MIN - 1)  # Ann has waited 14:59 ...
    assert at_table(s) == ["Bob", "Cy"]
    s2 = venue(wait=15)
    busy_table(s2)
    join(s2, "Ann", 1000, NOW + 1 * MIN)
    for i, (name, r) in enumerate([("Bob", 1800), ("Cy", 1801), ("Di", 1500)]):
        join(s2, name, r, NOW + (2 + i) * MIN)
    end_game(s2, "Xavier", NOW + 16 * MIN)  # ... and here exactly 15:00
    assert at_table(s2) == ["Ann", "Di"]  # Ann, with the closest rating to hers (1500)


def test_the_wait_limit_is_the_venues_setting():
    s = venue(wait=5)
    busy_table(s)
    join(s, "Ann", 1000, NOW + 1 * MIN)
    for i, (name, r) in enumerate([("Bob", 1800), ("Cy", 1801)]):
        join(s, name, r, NOW + (2 + i) * MIN)
    end_game(s, "Xavier", NOW + 7 * MIN)  # Ann has waited 6 minutes: over the 5 minute limit
    assert "Ann" in at_table(s)


def test_an_odd_player_out_waits_for_the_next_game_and_is_not_forgotten():
    s = venue()
    busy_table(s)
    for i, (name, r) in enumerate([("Ann", 1500), ("Bob", 1700), ("Cy", 1510)]):
        join(s, name, r, NOW + (i + 1) * MIN)
    end_game(s, "Xavier", NOW + 5 * MIN)
    assert at_table(s) == ["Ann", "Cy"] and waiting(s) == ["Bob"]
    for name in ("Ann", "Cy"):
        ok(s, "checkin", {"ticket": next(q.ticket for q in s.queue if q.name == name)}, NOW + 6 * MIN)
    assert s.table("T1").game  # the game started
    end_game(s, "Ann", NOW + 30 * MIN)
    assert at_table(s) == ["Bob"]  # Bob is called alone, to wait for an opponent


def test_a_lone_player_at_the_table_gets_the_closest_rated_opponent_of_those_waiting():
    s = venue()
    busy_table(s)
    join(s, "Ann", 1900, NOW + 1 * MIN)
    for i, (name, r) in enumerate([("Di", 1200), ("Bob", 1500), ("Cy", 1850)]):  # Di joined before Bob
        join(s, name, r, NOW + (2 + i) * MIN)
    end_game(s, "Xavier", NOW + 5 * MIN)
    assert at_table(s) == ["Ann", "Cy"]  # 1900 and 1850: the closest pair
    ann = next(q.ticket for q in s.queue if q.name == "Ann")
    cy = next(q.ticket for q in s.queue if q.name == "Cy")
    ok(s, "checkin", {"ticket": ann}, NOW + 6 * MIN)
    # Cy does not turn up. The seat goes to whoever waiting is closest to Ann (Bob, 1500), not to whoever joined first (Di)
    ok(s, "state", {}, NOW + 6 * MIN + 181 * SEC)
    assert next(q for q in s.queue if q.ticket == cy).status == "missed"
    assert at_table(s) == ["Ann", "Bob"] and waiting(s) == ["Di"]


def test_both_leave_when_a_game_ends_and_nobody_is_called_if_nobody_waits():
    s = venue()
    busy_table(s)
    end_game(s, "Xavier", NOW + 10 * MIN)
    t = s.table("T1")
    assert not t.champ and not t.challenger and not t.game and t.streak == 0


def test_ref_only_players_are_only_called_to_the_camera_table():
    s = venue()
    s.table("T3").game_type = "8-ball"  # a second 8-ball table, with no camera
    ok(s, "start_match", {"table": "T1", "players": "Xavier, Yara"}, NOW)
    ok(s, "start_match", {"table": "T3", "players": "Zed, Wes"}, NOW)
    join(s, "Ann", 1500, NOW + MIN, refOnly="true")
    join(s, "Bob", 1500, NOW + 2 * MIN)
    join(s, "Cy", 1500, NOW + 3 * MIN)
    ok(s, "end_match", {"table": "T3", "winner": "Zed"}, NOW + 5 * MIN)
    assert at_table(s, "T3") == ["Bob", "Cy"]  # Ann (camera only) is left waiting although she joined first
    assert waiting(s) == ["Ann"]
    end_game(s, "Xavier", NOW + 6 * MIN)
    assert at_table(s, "T1") == ["Ann"]


def test_the_game_types_are_kept_apart():
    s = venue()
    busy_table(s)
    join(s, "Ann", 1500, NOW + MIN, game="9-ball")  # goes straight to a free 9-ball table
    assert at_table(s, "T2") == ["Ann"] and at_table(s, "T1") == ["Xavier", "Yara"]
    join(s, "Bob", 1500, NOW + 2 * MIN)
    join(s, "Cy", 1500, NOW + 3 * MIN)
    end_game(s, "Xavier", NOW + 5 * MIN)
    assert at_table(s, "T1") == ["Bob", "Cy"]


# ------------------------------------------------------------------ round robin
def test_round_robin_calls_the_next_two_names_and_both_players_leave_after_each_game():
    s = venue("round_robin")
    busy_table(s)
    for i, (name, r) in enumerate([("Ann", 1900), ("Bob", 1100), ("Cy", 1500), ("Di", 1510)]):
        join(s, name, r, NOW + (i + 1) * MIN)
    end_game(s, "Xavier", NOW + 5 * MIN)
    assert at_table(s) == ["Ann", "Bob"]  # in the order they joined, ratings or not
    for name in ("Ann", "Bob"):
        ok(s, "checkin", {"ticket": next(q.ticket for q in s.queue if q.name == name)}, NOW + 6 * MIN)
    end_game(s, "Ann", NOW + 30 * MIN)  # the winner goes too
    assert at_table(s) == ["Cy", "Di"]
    assert {q.name: q.status for q in s.queue if q.name in ("Ann", "Bob")} == {"Ann": "done", "Bob": "done"}


# ------------------------------------------------------------------ winner stays on (the old behaviour)
def check_in_everyone_called(s, at):
    for q in [x for x in s.queue if x.status == "called"]:
        ok(s, "checkin", {"ticket": q.ticket}, at)


def test_winner_stays_keeps_the_table_and_the_next_name_in_line_is_the_challenger():
    s = venue("winner_stays")
    busy_table(s)
    for i, (name, r) in enumerate([("Ann", 1900), ("Bob", 1100), ("Cy", 1500)]):
        join(s, name, r, NOW + (i + 1) * MIN)
    end_game(
        s, "Xavier", NOW + 5 * MIN
    )  # Xavier (staff game) wins and stays; Ann, first in line, is his challenger
    t = s.table("T1")
    assert at_table(s) == ["Ann", "Xavier"] and t.champ.name == "Xavier" and t.streak == 1
    check_in_everyone_called(s, NOW + 6 * MIN)
    end_game(
        s, "Ann", NOW + 30 * MIN
    )  # the challenger wins: Ann now holds the table and Bob (not the best match) is next
    assert at_table(s) == ["Ann", "Bob"] and t.champ.name == "Ann" and t.streak == 1
    assert {q.name: q.status for q in s.queue if q.name in ("Ann", "Bob")} == {
        "Ann": "playing",
        "Bob": "called",
    }


def test_winner_stays_hands_the_table_over_after_three_wins_in_a_row():
    s = venue("winner_stays")
    busy_table(s)
    for i, name in enumerate(["Ann", "Bob", "Cy", "Di", "Ed", "Flo"]):
        join(s, name, 1500, NOW + (i + 1) * MIN)
    at = NOW + 10 * MIN
    streaks = []
    for _ in range(3):  # Xavier wins the staff game and then two more against the next names in line
        at += 20 * MIN
        end_game(s, "Xavier", at)
        streaks.append(s.table("T1").streak)
        if s.table("T1").champ:
            check_in_everyone_called(s, at + MIN)
    assert streaks == [1, 2, 0]  # on the third the table is handed over (the streak starts again)
    assert s.table("T1").champ.name != "Xavier" and "Xavier" not in at_table(s)
    assert at_table(s) == ["Cy", "Di"]  # the next two names, not the ones Xavier already beat
    assert next(q for q in s.queue if q.name == "Ann").status == "done"


# ------------------------------------------------------------------ the setting
def test_the_default_for_a_new_venue_is_skill_matched_with_15_minutes():
    pub = public_state(new_venue_state(), NOW)["queueRules"]
    assert (pub["strategy"], pub["maxWaitMin"], pub["keepsWinner"]) == ("skill_matched", 15, False)
    assert [c["id"] for c in pub["choices"]] == ["skill_matched", "winner_stays", "round_robin"]
    assert "matched by skill" in pub["rules"] and "15 minutes" in pub["rules"]


def test_the_bar_app_can_change_the_strategy_and_it_applies_straight_away():
    s = venue("winner_stays")
    busy_table(s)
    for i, (name, r) in enumerate([("Ann", 1500), ("Bob", 1900), ("Cy", 1510)]):
        join(s, name, r, NOW + (i + 1) * MIN)
    out = ok(s, "queue_save", {"strategy": "skill_matched", "maxWaitMin": "20"}, NOW + 4 * MIN)
    assert (
        out.response["queueRules"]["strategy"] == "skill_matched"
        and out.response["queueRules"]["maxWaitMin"] == 20
    )
    assert s.feed[-1]["text"] == "The queue now runs as: Skill matched"
    end_game(s, "Xavier", NOW + 5 * MIN)
    assert at_table(s) == ["Ann", "Cy"]  # matched by skill, not in the order of joining


@pytest.mark.parametrize(
    ("params", "message"),
    [({"strategy": "fifo"}, "winner stays on, round robin or skill matched"), ({}, "winner stays on, round robin or skill matched"),
     ({"strategy": "skill_matched", "maxWaitMin": "0"}, "between 1 and 120"), ({"strategy": "skill_matched", "maxWaitMin": "soon"}, "whole number")],
)  # fmt: skip
def test_a_bad_setting_is_refused_with_a_reason_and_changes_nothing(params, message):
    s = venue()
    before = dict(s.settings)
    out = handle(s, "queue_save", params, NOW)
    assert not out.ok and message in out.response["error"] and s.settings == before


def test_switching_to_round_robin_keeps_the_limit_for_later():
    s = venue()
    ok(s, "queue_save", {"strategy": "skill_matched", "maxWaitMin": "30"}, NOW)
    ok(s, "queue_save", {"strategy": "round_robin"}, NOW + 1)
    assert s.settings["queue"] == {"strategy": "round_robin", "maxWaitMin": 30}


def test_the_staff_pin_guards_the_setting():
    from loopool.domain.actions import BAR_ACTIONS

    assert "queue_save" in BAR_ACTIONS


# ------------------------------------------------------------------ waiting times
def waits(s, at):
    return [(q["name"], q["eta"]["min"] if q["eta"] else None) for q in public_state(s, at)["queue"]]


def test_with_winner_stays_each_waiting_player_takes_a_whole_game_of_the_table_as_before():
    s = venue("winner_stays")
    busy_table(s)  # started at NOW; an 8-ball game is guessed at 14 minutes
    for i, name in enumerate(["Ann", "Bob", "Cy"]):
        join(s, name, 1500, NOW + (i + 1) * MIN)
    assert waits(s, NOW + 5 * MIN) == [("Ann", 9), ("Bob", 23), ("Cy", 37)]


def test_with_both_leaving_two_waiting_players_share_each_game():
    for strategy in ("skill_matched", "round_robin"):
        s = venue(strategy)
        busy_table(s)
        for i, name in enumerate(["Ann", "Bob", "Cy", "Di", "Ed"]):
            join(s, name, 1500, NOW + (i + 1) * MIN)
        assert waits(s, NOW + 5 * MIN) == [("Ann", 9), ("Bob", 9), ("Cy", 23), ("Di", 23), ("Ed", 37)], (
            strategy
        )


def test_a_waiting_time_uses_how_long_games_here_really_take():
    s = venue("round_robin")
    busy_table(s)
    join(s, "Ann", 1500, NOW + MIN)
    s.durations = {"8-ball": [30.0] * 20}  # (3 * 14 + 600) / 23 = 27.9 minutes
    assert waits(s, NOW + 5 * MIN) == [("Ann", 23)]  # 27.9 - 5 = 22.9


def test_nobody_has_a_waiting_time_for_a_table_that_cannot_take_them():
    s = venue()
    for t in s.tables:
        t.game_type = "9-ball"
    join(s, "Ann", 1500, NOW, game="8-ball")
    assert waits(s, NOW) == [("Ann", None)]


# ------------------------------------------------------------------ the next match
def test_the_board_names_who_is_up_next_for_a_table_in_play():
    s = venue()
    busy_table(s)
    for i, (name, r) in enumerate([("Ann", 1500), ("Bob", 1900), ("Cy", 1510)]):
        join(s, name, r, NOW + (i + 1) * MIN)
    t1 = next(t for t in public_state(s, NOW + 5 * MIN)["tables"] if t["id"] == "T1")
    assert t1["nextUp"] == ["Ann", "Cy"]
    s.settings = {"queue": {"strategy": "winner_stays", "maxWaitMin": 15}}
    assert next(t for t in public_state(s, NOW + 5 * MIN)["tables"] if t["id"] == "T1")["nextUp"] == ["Ann"]


def test_nobody_is_named_up_next_for_two_tables():
    s = venue()
    s.table("T3").game_type = "8-ball"
    ok(s, "start_match", {"table": "T1", "players": "Xavier, Yara"}, NOW)
    ok(s, "start_match", {"table": "T3", "players": "Zed, Wes"}, NOW + MIN)
    for i, name in enumerate(["Ann", "Bob", "Cy", "Di", "Ed"]):
        join(s, name, 1500 + i, NOW + (2 + i) * MIN)
    tables = {t["id"]: t["nextUp"] for t in public_state(s, NOW + 10 * MIN)["tables"]}
    assert len(tables["T1"]) == 2 and len(tables["T3"]) == 2
    assert not set(tables["T1"]) & set(tables["T3"])  # the table whose game began first chooses first
    assert tables["T2"] == tables["T4"] == []


def test_an_idle_venue_has_nobody_up_next():
    assert all(t["nextUp"] == [] for t in public_state(new_venue_state(), NOW)["tables"])


# ------------------------------------------------------------------ results and measured games
def test_the_winner_of_a_game_where_both_leave_gets_a_finished_ticket_and_a_message_to_play_again():
    s = venue("round_robin")
    ta = join(s, "Ann", 1500, NOW, refOnly="true")
    tb = join(s, "Bob", 1500, NOW + 1)
    ok(s, "checkin", {"ticket": ta}, NOW + 2)
    ok(s, "checkin", {"ticket": tb}, NOW + 3)
    end_game(s, "Ann", NOW + 20 * MIN)
    wq = next(q for q in s.queue if q.name == "Ann")
    assert (
        wq.status == "done"
        and wq.result["won"]
        and wq.result["stayOn"] is False
        and "retired" not in wq.result
    )
    text = [o["text"] for o in s.outbox if o["ticket"] == wq.ticket][-1]
    assert "Put your name back on the board to play again" in text and "Winner stays on" not in text


def test_finished_games_are_timed_but_a_staff_blunder_that_lasted_seconds_is_not():
    s = venue()
    ok(s, "start_match", {"table": "T1", "players": "Xavier, Yara"}, NOW)
    end_game(s, "Xavier", NOW + 10 * SEC)  # ended at once by mistake
    assert s.durations == {}
    ok(s, "start_match", {"table": "T1", "players": "Xavier, Yara"}, NOW + MIN)
    end_game(s, "Xavier", NOW + MIN + 17 * MIN)
    assert s.durations == {"8-ball": [17.0]}


def test_undoing_a_finished_game_takes_its_length_back_out():
    s = venue()
    ok(s, "start_match", {"table": "T1", "players": "Xavier, Yara"}, NOW)
    end_game(s, "Xavier", NOW + 17 * MIN)
    assert s.durations == {"8-ball": [17.0]}
    ok(s, "undo", {"table": "T1"}, NOW + 18 * MIN)
    assert s.durations == {}
