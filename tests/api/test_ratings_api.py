"""Ratings on the wire: the screens get whole-number ratings plus the provisional mark, the uncertainty and the win
chances; the settings choose the rating system's numbers."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from loopool.api.runtime import Runtime, build_runtime, ratings_from
from loopool.config import Settings
from loopool.db.store import Store
from loopool.main import create_app
from loopool.ratings.system import Glicko2System

from ..camera.test_camera import Clock

PIN = "1111"
HEAD = {"X-Staff-Pin": PIN}


@pytest.fixture
def client(tmp_path):
    rt = Runtime(
        settings=Settings(_env_file=None, staff_pin=PIN, public_base_url="http://t", data_dir=tmp_path),
        store=Store("sqlite://"),
        clock=Clock(),
        frames_dir=tmp_path / "frames",
    )
    with TestClient(create_app(rt)) as c:
        yield c


def act(client, action, **params):
    return client.get("/pool", params={"action": action, **params}, headers=HEAD).json()


def test_a_finished_game_shows_up_as_whole_ratings_with_the_provisional_mark(client):
    act(client, "start_match", table="T1", players="Lee, Sam")
    odds = next(t for t in act(client, "state")["tables"] if t["id"] == "T1")["winProb"]
    assert odds == {"champ": 50, "challenger": 50}  # two players nobody knows anything about
    r = act(client, "end_match", table="T1", winner="Lee")
    board = {p["name"]: p for p in r["leaderboard"]}
    assert (board["Lee"]["rating"], board["Sam"]["rating"]) == (1662, 1338)
    assert all(isinstance(p["rating"], int) for p in r["leaderboard"])
    assert all(p["provisional"] is True and p["rd"] == 290 for p in r["leaderboard"])
    assert r["recent"][0]["delta"] == 162 and r["recent"][0]["lossDelta"] == -162
    # the seats of the next game carry the same facts
    act(client, "start_match", table="T1", players="Lee, Sam", force="1")
    t1 = next(t for t in act(client, "state")["tables"] if t["id"] == "T1")
    seats = {t1[side]["name"]: t1[side] for side in ("champ", "challenger")}
    assert seats["Lee"]["rating"] == 1662 and seats["Lee"]["provisional"] and seats["Sam"]["rating"] == 1338


def test_a_players_own_screen_gets_their_rating_and_uncertainty(client):
    j = client.get("/pool", params={"action": "join", "name": "Ann", "gameType": "8-ball"}).json()
    me = j["me"]
    assert (me["rating"], me["provisional"], me["rd"]) == (1500, True, 350)


def test_a_players_result_after_a_game_says_what_they_gained_in_whole_points(client):
    client.get("/pool", params={"action": "join", "name": "Lee", "gameType": "8-ball", "refOnly": "true"})
    client.get("/pool", params={"action": "join", "name": "Sam", "gameType": "8-ball", "refOnly": "true"})
    client.get("/pool", params={"action": "checkin", "ticket": "A102"})
    client.get("/pool", params={"action": "checkin", "ticket": "A103"})
    r = act(client, "end_match", table="T1", winner="Lee")
    me = client.get("/pool", params={"action": "state", "ticket": "A102"}).json()["me"]
    assert me["result"]["won"] and me["result"]["delta"] == 162 and me["result"]["rating"] == 1662
    assert any("+162 rating, now 1662" in t["text"] for t in me["texts"]), me["texts"]
    assert r["ok"]


def test_the_settings_choose_the_rating_systems_numbers():
    s = Settings(_env_file=None, rating_tau=0.8, rating_provisional_rd=95, rating_period_days=3)
    system = ratings_from(s)
    assert isinstance(system, Glicko2System)
    assert (system.cfg.tau, system.cfg.provisional_rd, system.cfg.period_days) == (0.8, 95, 3)
    assert (system.cfg.start_rating, system.cfg.start_rd, system.cfg.start_vol) == (1500, 350, 0.06)
    rt = build_runtime(s, store=Store("sqlite://"))
    assert rt.options.ratings == system


def test_the_defaults_are_the_published_ones():
    c = ratings_from(Settings(_env_file=None)).cfg
    assert (c.tau, c.start_rating, c.start_rd, c.start_vol, c.provisional_rd) == (0.5, 1500, 350, 0.06, 110)


def test_every_way_of_reading_the_state_uses_the_configured_rating_system(tmp_path):
    """The provisional line is a setting: the polled state, the pushed state and a refused request must all use it."""
    results = {}
    for line in (110, 300):
        s = Settings(_env_file=None, staff_pin=PIN, data_dir=tmp_path, rating_provisional_rd=line)
        rt = build_runtime(s, store=Store("sqlite://"), clock=Clock())
        with TestClient(create_app(rt)) as c:
            c.get(
                "/pool", params={"action": "start_match", "table": "T1", "players": "Lee, Sam"}, headers=HEAD
            )
            via_action = c.get(
                "/pool", params={"action": "end_match", "table": "T1", "winner": "Lee"}, headers=HEAD
            ).json()
            via_state = c.get("/api/state").json()
            via_refusal = c.get(
                "/pool", params={"action": "reset_table", "table": "T1"}
            ).json()  # no PIN: refused
            with c.websocket_connect("/ws") as ws:
                via_socket = ws.receive_json()["state"]
            results[line] = [
                via_action["leaderboard"][0]["provisional"],
                via_state["leaderboard"][0]["provisional"],
                via_refusal["leaderboard"][0]["provisional"],
                via_socket["leaderboard"][0]["provisional"],
            ]
    assert results[110] == [True] * 4  # RD 290 is above 110
    assert results[300] == [False] * 4  # and below 300
