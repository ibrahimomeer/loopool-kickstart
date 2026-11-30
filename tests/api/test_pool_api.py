"""The venue API end to end through FastAPI's test client: `POST /api/pool/{action}` (the form the app uses),
the staff PIN, the email-button page, the camera frame, the app page and the WebSocket push."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from loopool.api.runtime import Runtime
from loopool.config import Settings
from loopool.db.store import Store
from loopool.main import create_app

NOW = 1_700_000_000_000
PIN = "4321"


class Clock:
    def __init__(self):
        self.t = NOW

    def __call__(self) -> int:
        self.t += 1000
        return self.t


def make(pin: str = PIN, tmp_path=None) -> tuple[TestClient, Runtime]:
    settings = Settings(_env_file=None, staff_pin=pin, public_base_url="http://loopool.test")
    rt = Runtime(
        settings=settings,
        store=Store("sqlite://"),
        clock=Clock(),
        frames_dir=(tmp_path / "frames") if tmp_path else None,
    )  # type: ignore[arg-type]
    rt.sent = []  # type: ignore[attr-defined]
    rt.send_messages = rt.sent.extend  # type: ignore[attr-defined,method-assign]
    return TestClient(create_app(rt)), rt


@pytest.fixture
def api(tmp_path):
    client, rt = make(tmp_path=tmp_path)
    with client:
        yield client, rt


def get(client, **params):
    action = params.pop("action")
    return client.post(f"/api/pool/{action}", json=params).json()


STAFF = {"X-Staff-Pin": PIN}


def test_the_state_has_every_field_the_ui_reads(api):
    client, _ = api
    s = get(client, action="state")
    assert s["ok"] is True
    assert {
        "now",
        "venue",
        "rules",
        "tables",
        "queue",
        "leaderboard",
        "recent",
        "feed",
        "events",
        "directory",
        "my",
    } <= set(s)
    assert [t["id"] for t in s["tables"]] == ["T1", "T2", "T3", "T4"] and s["rules"] == {
        "maxWins": 3,
        "checkinSec": 180,
        "startRating": 1500,  # new in Phase 7: the UI says what a new player starts at
    }
    assert (
        s["tables"][0]["camera"] is True
        and s["tables"][1]["camera"] is False
        and s["tables"][0]["status"] == "empty"
    )
    assert client.get("/api/state").json()["tables"] == s["tables"]


def test_a_player_joins_through_the_old_get_endpoint_and_through_json_post(api):
    client, _ = api
    a = get(client, action="join", name="Ann", gameType="8-ball", refOnly="true")
    assert a["ok"] and a["me"]["ticket"] == "A102" and a["tables"][0]["champ"]["name"] == "Ann"
    b = client.post("/api/pool/join", json={"name": "Bob", "gameType": "8-ball", "refOnly": True}).json()
    assert b["ok"] and b["me"]["ticket"] == "A103" and b["tables"][0]["status"] == "checkin"
    assert get(client, action="state", ticket="A102")["me"]["side"] == "champ"
    assert not client.post("/api/pool/join", content="not json").json()[
        "ok"
    ]  # a body that is not JSON is just no parameters


def test_refusals_keep_the_old_shape_with_status_200(api):
    client, _ = api
    r = client.post("/api/pool/join", json={"name": ""})
    assert r.status_code == 200 and r.json()["ok"] is False
    assert r.json()["error"] == "Please enter your name." and r.json()["code"] == 400 and "tables" in r.json()
    assert get(client, action="nonsense")["error"] == "Unknown action: nonsense"


def test_staff_actions_need_the_pin_and_players_do_not(api):
    client, _ = api
    no = client.post("/api/pool/start_match", json={"table": "T1", "players": "Lee, Sam"}).json()
    assert (
        no["ok"] is False
        and no["code"] == 401
        and no["error"] == "Staff PIN required"
        and no["tables"][0]["status"] == "empty"
    )
    bad = client.post(
        "/api/pool/start_match", json={"table": "T1", "players": "Lee, Sam"}, headers={"X-Staff-Pin": "nope"}
    ).json()
    assert bad["code"] == 401
    ok = client.post(
        "/api/pool/start_match", json={"table": "T1", "players": "Lee, Sam"}, headers=STAFF
    ).json()
    assert ok["ok"] and ok["tables"][0]["status"] == "playing"
    # only the header carries the PIN: one in the body is just a parameter that the server ignores (nothing logs it)
    not_via_body = client.post("/api/pool/foul", json={"table": "T1", "pin": PIN}).json()
    assert not_via_body["ok"] is False and not_via_body["code"] == 401
    assert client.post("/api/pool/foul", json={"table": "T1"}, headers=STAFF).json()["ok"]
    assert get(client, action="join", name="Zed", gameType="9-ball")["ok"]  # a player's action needs no PIN


@pytest.mark.parametrize(
    "action",
    ["shot", "staff", "switch_turn", "undo", "venue_save", "event_save", "venue_delete", "reset_table"],
)
def test_every_staff_and_bar_action_is_guarded(api, action):
    client, _ = api
    assert get(client, action=action, table="T1")["code"] == 401


def test_without_a_configured_pin_the_server_is_open(tmp_path):
    client, _ = make(pin="", tmp_path=tmp_path)
    with client:
        r = client.post("/api/pool/start_match", json={"table": "T1", "players": "Lee, Sam"}).json()
        assert r["ok"]


def test_a_game_played_over_the_api(api):
    client, _ = api
    get_ = lambda **p: client.post(f"/api/pool/{p.pop('action')}", json=p, headers=STAFF).json()  # noqa: E731
    get_(action="start_match", table="T1", players="Lee, Sam", gameType="8")
    ev = {
        "potted": [],
        "firstContact": 1,
        "cuePath": [[250, 250], [740, 250]],
        "positions": {"cue": [700, 250]},
    }
    r = get_(action="shot", table="T1", event=json.dumps(ev))
    g = r["tables"][0]["game"]
    assert (
        g["mode"] == "camera"
        and g["turn"] == "champ"
        and g["lastShot"]["cuePath"] == [[250, 250], [740, 250]]
    )
    assert g["shots"][0]["reason"] == "Shot 1 · Lee missed. Sam to shoot" and r["feed"][0]["text"].endswith(
        "Sam to shoot"
    )
    # the JSON form takes the event as an object
    r = client.post(
        "/api/pool/shot", json={"table": "T1", "event": {"potted": [3], "firstContact": 3}}, headers=STAFF
    ).json()
    assert r["ok"] and r["tables"][0]["game"]["groups"] == {"champ": "solids", "challenger": "stripes"}
    assert get_(action="undo", table="T1")["tables"][0]["game"]["shots"][0]["no"] == 1


def test_the_email_button_page_checks_the_player_in_and_refuses_a_wrong_key(api):
    client, rt = api
    get(client, action="join", name="Ann", email="ann@example.com", gameType="8-ball", refOnly="true")
    get(client, action="join", name="Bob", gameType="8-ball", refOnly="true")
    link = next(b["url"] for n in rt.sent for b in n["buttons"] if b["label"] == "I'm at the table")
    assert link.startswith("http://loopool.test/act?a=checkin&t=A102&k=")
    key = link.split("k=")[1]
    page = client.get("/act", params={"a": "checkin", "t": "A102", "k": key})
    assert (
        page.status_code == 200
        and "You&#x27;re checked in at Table 1" in page.text
        and "Open my ticket" in page.text
    )
    assert get(client, action="state", ticket="A102")["me"]["status"] == "called"  # now present at the table
    bad = client.get("/act", params={"a": "checkin", "t": "A103", "k": "wrong"}).text
    assert (
        "That didn&#x27;t go through" in bad
        and "This link doesn&#x27;t match a ticket." in bad
        and "Open my ticket" not in bad
    )
    assert "Done" in client.get("/act", params={"a": "leave", "t": "A102", "k": key}).text
    again = client.get("/act", params={"a": "leave", "t": "A102", "k": key}).text  # leaving twice is harmless
    assert (
        "You left the queue" in again
        and "See the tables and the queue" in again
        and "Open my ticket" not in again
    )


def test_only_the_four_email_actions_work_from_a_link(api):
    client, rt = api
    get(client, action="join", name="Ann", email="ann@example.com", gameType="9-ball")
    key = rt.store.read().queue[0].key
    # a staff action smuggled into a link becomes a plain "state" request: nothing happens
    page = client.get("/act", params={"a": "end_match", "t": "A102", "k": key}).text
    assert "Done" in page and "Thanks" not in page
    assert get(client, action="state")["tables"][1]["status"] in ("waiting", "empty")


def test_the_camera_frame_is_served_when_there_is_one(api):
    client, rt = api
    assert client.get("/api/tables/T1/frame.jpg").status_code == 404
    rt.frames_dir.mkdir(parents=True)
    (rt.frames_dir / "T1.jpg").write_bytes(b"\xff\xd8\xffJPEGDATA")
    for url in ("/api/tables/T1/frame.jpg", "/api/tables/t1/frame.jpg", "/api/tables/T1/frame.jpg?at=123"):
        r = client.get(url)
        assert (
            r.status_code == 200
            and r.headers["content-type"] == "image/jpeg"
            and r.content.endswith(b"JPEGDATA")
        )
    assert client.get("/api/tables/..%2F..%2Fetc%2Fpasswd/frame.jpg").status_code in (400, 404)


def test_the_app_itself_is_served_at_pool_app(api):
    client, _ = api
    r = client.get("/pool-app")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "Loopool" in r.text


def test_cross_origin_pages_may_call_the_api_like_before(api):
    client, _ = api
    r = client.get("/api/state", headers={"Origin": "https://example.org"})
    assert r.headers["access-control-allow-origin"] == "*" and r.headers["cache-control"] == "no-store"


# ------------------------------------------------------------------ the push channel
def test_the_websocket_sends_the_state_now_and_again_after_every_change(api):
    client, rt = api
    with client.websocket_connect("/ws?ticket=A102&player=Ann") as ws:
        first = ws.receive_json()
        assert (
            first["type"] == "state"
            and first["state"]["tables"][0]["status"] == "empty"
            and "me" not in first["state"]
        )
        client.post("/api/pool/join", json={"name": "Ann", "gameType": "8-ball", "refOnly": "true"})
        second = ws.receive_json()
        assert second["state"]["tables"][0]["champ"]["name"] == "Ann"
        assert second["state"]["me"]["ticket"] == "A102"  # the push is built for this viewer's own ticket


def test_camera_events_reach_the_screens_at_once(api):
    client, rt = api
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        rt.hub.publish({"type": "shot", "table": "T1", "shot": {"no": 4}})
        got = [ws.receive_json(), ws.receive_json()]
        assert {m["type"] for m in got} == {"state", "shot"}
        assert next(m for m in got if m["type"] == "shot")["shot"] == {"no": 4}


def test_a_request_that_changes_nothing_does_not_wake_the_screens(api):
    client, rt = api
    v = rt.hub.version
    get(client, action="state")
    assert rt.hub.version == v
    get(client, action="join", name="Ann")
    assert rt.hub.version == v + 1


# ------------------------------------------------------------------ the queue setting over the API (Phase 8)
def test_the_queue_setting_needs_the_staff_pin_and_shows_in_the_state(api):
    client, _ = api
    r = client.post("/api/pool/queue_save", json={"strategy": "round_robin"}).json()
    assert r["ok"] is False and r["code"] == 401  # not a player's action
    assert client.get("/api/state").json()["queueRules"]["strategy"] == "skill_matched"  # and nothing changed
    r = client.post(
        "/api/pool/queue_save", json={"strategy": "round_robin", "maxWaitMin": "20"}, headers=STAFF
    ).json()
    assert r["ok"] and r["queueRules"]["strategy"] == "round_robin" and r["queueRules"]["maxWaitMin"] == 20
    assert client.get("/api/state").json()["queueRules"]["label"] == "Round robin"
    bad = client.post("/api/pool/queue_save", json={"strategy": "fifo"}, headers=STAFF).json()
    assert bad["ok"] is False and "round robin" in bad["error"]
