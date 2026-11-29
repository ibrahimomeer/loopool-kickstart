"""Phase 5b end to end on the demo video: recorded detections -> tracker -> shot segmenter -> rules -> SQLite -> API.

A staff member starts Lee against Sam on Table 1, the table's camera replays the demo recording, and the screens'
own endpoint (`/pool?action=state`) shows the game the camera refereed: Lee breaks, Sam takes stripes with the 13, Lee
takes solids, clears them and pots the 8. The same venue is then reopened from the database file.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from loopool.api.runtime import Runtime
from loopool.camera.feeds import CachedFeed
from loopool.camera.worker import CameraRegistry
from loopool.config import DEMO_VIDEO, TEST_VIDEOS_DIR, Settings
from loopool.db.store import Store
from loopool.main import create_app
from loopool.vision.calibration import Calibration
from loopool.vision.detections import load_detections

pytestmark = pytest.mark.replay
PIN = "2468"
HEAD = {"X-Staff-Pin": PIN}


class Clock:
    def __init__(self):
        self.t = 1_700_000_000_000

    def __call__(self) -> int:
        self.t += 1000
        return self.t


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    detections, cal_path = (
        TEST_VIDEOS_DIR / "demo.detections.json.gz",
        TEST_VIDEOS_DIR / "demo.calibration.json",
    )
    if not (detections.is_file() and cal_path.is_file()):
        pytest.skip("the demo detections or calibration are missing")
    tmp = tmp_path_factory.mktemp("venue")
    url = f"sqlite:///{tmp}/venue.db"
    rt = Runtime(
        settings=Settings(_env_file=None, staff_pin=PIN, public_base_url="http://loopool.test", data_dir=tmp),
        store=Store(url),
        clock=Clock(),
        frames_dir=tmp / "frames",
    )
    rt.cameras = CameraRegistry(rt)
    app = create_app(rt)
    frames, _ = load_detections(detections)
    client = TestClient(app)
    with client:
        r = client.get(
            "/pool",
            params={"action": "start_match", "table": "T1", "players": "Lee, Sam", "gameType": "8"},
            headers=HEAD,
        ).json()
        assert r["ok"] and r["tables"][0]["game"]["mode"] == "camera"
        cam = rt.cameras.start(
            "T1",
            CachedFeed(frames, video=DEMO_VIDEO if DEMO_VIDEO.is_file() else None),
            Calibration.load(cal_path),
        )
        assert cam.join(180), "the camera did not finish"
        assert cam.state == "finished", cam.error
        yield client, rt, url, tmp
    rt.store.engine.dispose()


def state(client):
    return client.get("/pool", params={"action": "state"}).json()


def test_the_camera_played_the_whole_game_for_the_players(played):
    client, rt, _, _ = played
    t = state(client)["tables"][0]
    g = t["game"]
    assert t["status"] == "confirm" and g["winner"] == "challenger" and g["winReason"] == "Lee potted the 8"
    assert g["groups"] == {"champ": "stripes", "challenger": "solids"} and g["onTable"] == [
        9,
        10,
        11,
        12,
        14,
        15,
    ]
    assert [s["shooter"] for s in g["shots"]][:4] == ["Lee", "Sam", "Sam", "Lee"] and len(g["shots"]) == 11
    assert all(s["fouls"] == [] and s["possible"] == [] for s in g["shots"])
    assert g["review"] is None and g["turn"] is None


def test_every_shot_carries_what_the_camera_measured(played):
    client, rt, _, _ = played
    shots = state(client)["tables"][0]["game"]["shots"]
    assert all(
        0 <= s["score"] <= 100 and s["grade"] and "breakdown" in s and s["cueBallOutcome"] for s in shots
    )
    assert shots[1]["potted"] == [13] and shots[1]["firstContact"] == 4  # a combination: the 4 hit, the 13 in
    assert all(isinstance(s.get("trajectories"), dict) and "cue" in s["trajectories"] for s in shots)
    assert any(s.get("spin") for s in shots) and all(
        s["speedCmps"] is None or 40 < s["speedCmps"] < 1200 for s in shots
    )


def test_the_last_shot_has_the_replay_map_the_tv_draws(played):
    client, rt, _, _ = played
    last = state(client)["tables"][0]["game"]["lastShot"]
    assert last["no"] == 11 and last["pockets"] == {"8": 4}
    assert all(0 <= x <= 1000 and 0 <= y <= 500 for x, y in last["cuePath"]) and len(last["cuePath"]) > 5
    assert (
        last["from"] and "8" in last["from"] and "cue" in last["from"]
    )  # where the balls were before the shot
    pos = state(client)["tables"][0]["game"]["positions"]
    assert "8" not in pos and set(pos) == {"cue", "9", "10", "11", "12", "14", "15"}


def test_the_database_holds_every_shot_with_its_full_record(played):
    client, rt, _, _ = played
    rows = rt.store.shots("T1")
    assert [r["shot_no"] for r in rows] == list(range(1, 12)) and len({r["game_id"] for r in rows}) == 1
    assert all(r["record"]["potted"] is not None and r["score"] is not None for r in rows)
    assert [p["identity"] for r in rows for p in r["record"]["potted"]] == [13, 3, 6, 1, 7, 2, 4, 5, 8]


def test_the_screens_were_told_about_every_shot_as_it_happened(played):
    client, rt, _, _ = played
    _, events = rt.hub.events_after(0)
    shots = [e for e in events if e["type"] == "shot"]
    assert len(shots) == 11 and all(e["kind"] == "game" and e["table"] == "T1" for e in shots)
    assert [e["shot"]["no"] for e in shots] == list(range(1, 12))
    assert rt.hub.version >= 11


def test_the_result_flows_into_ratings_history_and_the_leaderboard_when_staff_end_the_match(played):
    client, rt, _, _ = played
    done = client.get(
        "/pool", params={"action": "end_match", "table": "T1", "winner": "Lee"}, headers=HEAD
    ).json()
    assert done["ok"] and done["recent"][0]["winner"] == "Lee" and done["recent"][0]["rated"] is True
    board = {r["name"]: r for r in done["leaderboard"]}
    assert board["Lee"]["rating"] > 1500 > board["Sam"]["rating"]
    assert (
        board["Lee"]["shots"] == 9 and board["Sam"]["shots"] == 2 and board["Lee"]["avgShot"] is not None
    )  # shot stats from the scores
    t1 = done["tables"][0]
    # the venue runs skill matched (the default): the game is over and both players leave the table (winner stays on is
    # the other choice, tested in tests/queue)
    assert "game" not in t1 and t1["champ"] is None and t1["challenger"] is None and t1["status"] == "empty"


def test_the_venue_is_all_there_after_a_restart(played):
    client, rt, url, _ = played
    before = rt.store.read().to_dict()
    again = Store(url).read().to_dict()
    assert again == before
    assert len(again["players"]) == 2 and again["finished"] == before["finished"]


def test_the_camera_snapshot_is_served_after_the_last_shot(played):
    client, rt, _, _ = played
    if not DEMO_VIDEO.is_file():
        pytest.skip("demo.mp4 is not here: no pictures to take snapshots from")
    r = client.get("/pool-frame", params={"table": "T1", "at": "1"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and len(r.content) > 5000
    assert state(client)["tables"][0]["frameAt"] is not None


def test_it_is_quick_enough(played):
    """Detection is cached here, so this measures the tracking, the rules and the database: the camera pipeline must
    keep up with the video (12,202 frames at 60 fps = 203 s) with a lot to spare."""
    client, rt, _, _ = played
    start = time.perf_counter()
    state(client)
    assert time.perf_counter() - start < 0.5  # a state request is cheap even with a full game in the database
