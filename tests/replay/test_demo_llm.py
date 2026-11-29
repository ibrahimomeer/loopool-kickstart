"""Phase 6 on the demo video: the whole game, with no model, a model that is down, and a model that tries to change it.

The camera plays the demo's 11 shots through the rules into the database exactly as in the end-to-end test. The game
must come out the same every time, down to the last field, apart from the words themselves.
"""

from __future__ import annotations

from typing import Any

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

from ..llm.helpers import FakeModel, client, down, give_words
from ..llm.test_no_influence import HOSTILE, strip_words

pytestmark = pytest.mark.replay
PIN = "2468"


class Clock:
    def __init__(self):
        self.t = 1_700_000_000_000

    def __call__(self) -> int:
        self.t += 1000
        return self.t


def play_demo(tmp, llm: str) -> dict[str, Any]:
    detections, cal_path = (
        TEST_VIDEOS_DIR / "demo.detections.json.gz",
        TEST_VIDEOS_DIR / "demo.calibration.json",
    )
    if not (detections.is_file() and cal_path.is_file()):
        pytest.skip("the demo detections or calibration are missing")
    rt = Runtime(
        settings=Settings(_env_file=None, staff_pin=PIN, public_base_url="http://loopool.test", data_dir=tmp),
        store=Store(f"sqlite:///{tmp}/venue.db"),
        clock=Clock(),
        frames_dir=tmp / "frames",
    )
    rt.cameras = CameraRegistry(rt)
    model = FakeModel(HOSTILE)
    words = None
    if llm == "down":
        words = give_words(
            rt, down(clock=lambda: 0.0)
        )  # a frozen clock: the breaker never half-opens mid-run
    elif llm == "hostile":
        words = give_words(rt, client(model))
    frames, _ = load_detections(detections)
    with TestClient(create_app(rt)) as http:
        r = http.get(
            "/pool",
            params={"action": "start_match", "table": "T1", "players": "Lee, Sam", "gameType": "8"},
            headers={"X-Staff-Pin": PIN},
        ).json()
        assert r["ok"]
        cam = rt.cameras.start(
            "T1",
            CachedFeed(frames, video=DEMO_VIDEO if DEMO_VIDEO.is_file() else None),
            Calibration.load(cal_path),
        )
        assert cam.join(180) and cam.state == "finished", cam.error
        if words:
            assert words.drain(30)
        venue = rt.store.read()
        out = {
            "venue": strip_words(venue.to_dict()),
            "shots": [
                strip_words({k: v for k, v in r.items() if k not in ("id", "at")}) for r in rt.store.shots()
            ],
            "raw": venue,
            "requests": len(model.requests),
            "breaker": rt.llm.status() if rt.llm else None,
        }
    rt.store.engine.dispose()
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return {k: play_demo(tmp_path_factory.mktemp(k), k) for k in ("none", "down", "hostile")}


def test_the_demo_game_is_identical_with_the_model_down(runs):
    assert runs["down"]["venue"] == runs["none"]["venue"]
    assert runs["down"]["shots"] == runs["none"]["shots"]
    t = runs["down"]["raw"].table("T1")
    assert len(t.game.shots) == 11 and all(
        "tip" not in s.measured and "ai" not in s.measured for s in t.game.shots
    )
    assert all(f["kind"] != "ai" for f in runs["down"]["raw"].feed)


def test_a_model_that_is_down_is_given_up_on_after_a_few_failures_not_asked_22_times(runs):
    st = runs["down"]["breaker"]
    assert st["breakerOpen"] and 3 <= st["failed"] <= 5 and st["calls"] == st["failed"]


def test_a_model_that_claims_fouls_wins_and_perfect_scores_changes_nothing_on_the_demo(runs):
    assert runs["hostile"]["venue"] == runs["none"]["venue"]
    assert runs["hostile"]["shots"] == runs["none"]["shots"]
    g = runs["hostile"]["raw"].table("T1").game
    assert g.winner == "challenger" and g.win_reason == "Lee potted the 8"
    assert all(s.fouls == [] for s in g.shots) and g.shots[1].potted == [13]


def test_every_shot_of_the_demo_got_its_words_when_the_model_was_up(runs):
    raw = runs["hostile"]["raw"]
    shots = raw.table("T1").game.shots
    assert len(shots) == 11 and runs["hostile"]["requests"] == 22  # a tip and a commentary line for each
    assert all(s.measured.get("tip") and s.measured.get("ai") for s in shots)
    assert sum(1 for f in raw.feed if f["kind"] == "ai") >= 1
