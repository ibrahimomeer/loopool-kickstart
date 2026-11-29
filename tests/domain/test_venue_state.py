"""The venue state beyond what the golden flows pin: what is kept, what is refused, and what a camera shot does to the
players' statistics."""

from __future__ import annotations

import json

import pytest

from loopool.domain.actions import camera_shot, handle
from loopool.domain.rules.types import RuleError, RuleOptions, ShotInput
from loopool.domain.state import VenueState, new_venue_state

NOW = 1_700_000_000_000


def started(players="Lee, Sam", table="T1", game_type="8"):
    s = new_venue_state()
    out = handle(s, "start_match", {"table": table, "players": players, "gameType": game_type}, NOW)
    assert out.ok, out.response
    return s


def test_only_the_last_20_results_are_kept_and_the_leaderboard_shows_the_top_10():
    s = new_venue_state()
    for g in range(25):
        handle(s, "start_match", {"table": "T1", "players": f"P{g}, Q{g}", "force": "1"}, NOW + g * 10)
        handle(s, "end_match", {"table": "T1", "winner": f"P{g}"}, NOW + g * 10 + 5)
    assert len(s.history) == 20 and s.history[0]["winner"] == "P24" and s.finished == 25
    board = handle(s, "state", {}, NOW + 9999).response["leaderboard"]
    assert len(board) == 10 and len(s.players) == 50


def test_the_demo_only_actions_of_the_old_engine_are_refused():
    s = new_venue_state()
    for action in ("advance", "skip", "reset", "shot_ai", "nonsense"):
        out = handle(s, action, {"minutes": 5}, NOW)
        assert (
            not out.ok
            and out.response["error"] == f"Unknown action: {action}"
            and out.response["code"] == 400
        )


def test_an_email_link_with_the_wrong_key_is_refused_and_the_right_one_works():
    s = new_venue_state()
    handle(s, "join", {"name": "Ann", "email": "a@example.com", "gameType": "9-ball"}, NOW)
    key = s.queue[0].key
    assert len(key) >= 6
    bad = handle(s, "checkin", {"ticket": "A102", "k": "wrong"}, NOW + 1)
    assert not bad.ok and bad.response["code"] == 403
    handle(s, "join", {"name": "Bob", "gameType": "9-ball"}, NOW + 2)
    good = handle(s, "checkin", {"ticket": "A102", "k": key}, NOW + 3)
    assert good.ok


def test_a_player_who_gave_an_email_gets_messages_to_send_with_working_links():
    s = new_venue_state()
    s.base = "https://loopool.example"
    out = handle(s, "join", {"name": "Ann", "email": "ann@example.com", "gameType": "9-ball"}, NOW)
    # a table is free, so Ann is called at once: two messages, the second with a check-in button
    assert [n["subject"] for n in out.notify] == [
        "You're on the board: ticket A102",
        "Your table is ready: Table 2",
    ]
    turn = out.notify[1]
    assert turn["email"] == "ann@example.com"
    assert turn["buttons"] == [
        {
            "label": "I'm at the table",
            "url": f"https://loopool.example/pool-act?a=checkin&t=A102&k={s.queue[0].key}",
            "style": "",
        }
    ]
    assert turn["page"] == "https://loopool.example/pool-app#mobile&t=A102"
    # a player with no email gets nothing to send, but still sees the messages in the app
    out = handle(s, "join", {"name": "Bob", "gameType": "9-ball"}, NOW + 1)
    assert out.notify == []
    texts = [t["text"] for t in out.response["me"]["texts"]]
    assert any("on the board" in t for t in texts) and any("turn" in t for t in texts)


def test_a_shot_with_a_score_updates_the_shooters_statistics():
    s = started()
    notes: list = []
    t = s.tables[0]
    ev = ShotInput(potted=[], first_contact=1)
    ev.measured["score"] = 62
    camera_shot(s, t, ev, NOW + 1, notes, RuleOptions())  # Lee breaks
    assert (s.players["p_lee_102"].shots, s.players["p_lee_102"].score_sum, s.players["p_lee_102"].best) == (
        1,
        62,
        62,
    )
    # a shot the camera scored and the rules called a foul counts as a foul for that player
    ev2 = ShotInput(potted=[], first_contact=None)
    ev2.measured["score"] = 5
    camera_shot(s, t, ev2, NOW + 2, notes, RuleOptions())  # Sam hits nothing
    assert s.players["p_sam_103"].fouls == 1 and s.players["p_sam_103"].best == 5


def test_a_shot_when_no_game_is_on_is_refused_and_leaves_no_undo_snapshot():
    s = new_venue_state()
    with pytest.raises(RuleError, match="not following a game on Table 1"):
        camera_shot(s, s.tables[0], ShotInput(first_contact=1), NOW, [])
    assert s.undo == {}


def test_undo_keeps_eight_snapshots_per_table():
    s = started()
    for i in range(10):
        handle(s, "switch_turn", {"table": "T1"}, NOW + i)
    assert len(s.undo["T1"]) == 8


def test_the_whole_venue_converts_to_json_and_back_in_the_middle_of_a_game():
    s = started()
    handle(s, "join", {"name": "Ann", "email": "a@example.com", "gameType": "8-ball"}, NOW + 1)
    handle(s, "shot", {"table": "T1", "event": json.dumps({"potted": [], "firstContact": 1})}, NOW + 2)
    handle(
        s,
        "venue_save",
        {"profile": json.dumps({"name": "Rack Room", "hours": {"mon": {"open": "10:00"}}})},
        NOW + 3,
    )
    back = VenueState.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back == s


def test_games_are_rated_only_on_a_camera_table():
    s = new_venue_state()
    handle(s, "start_match", {"table": "T1", "players": "Lee, Sam"}, NOW)
    handle(s, "start_match", {"table": "T3", "players": "Kim, Pat"}, NOW)  # the same game type, but no camera
    handle(s, "end_match", {"table": "T1", "winner": "Lee"}, NOW + 1)
    handle(s, "end_match", {"table": "T3", "winner": "Kim"}, NOW + 2)
    assert s.players["p_lee_102"].rating > 1500 and s.players["p_sam_103"].rating < 1500
    assert (
        s.players["p_kim_105"].rating == 1500
        and s.players["p_kim_105"].rd == 350
        and s.players["p_kim_105"].w == 0
    )  # an unrated table moves no rating


def test_a_camera_that_is_switched_on_makes_another_table_a_refereed_one():
    s = new_venue_state()
    s.table("T3").camera_on = True
    handle(s, "start_match", {"table": "T3", "players": "Kim, Pat"}, NOW)
    pub = handle(s, "state", {}, NOW + 1).response["tables"][2]
    assert (
        pub["camera"] and pub["camLive"] and pub["game"]["mode"] == "camera" and pub["game"]["rated"] is False
    )
