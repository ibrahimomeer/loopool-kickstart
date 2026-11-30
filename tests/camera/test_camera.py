"""The camera path on the billiards simulator: a shot measured by the pipeline lands in the table's game, a practice
shot is scored on its own, the database keeps the record, and the screens hear about it."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from loopool.api.runtime import Runtime
from loopool.camera.apply import apply_shot_record
from loopool.camera.feeds import CachedFeed, Feed, FeedItem
from loopool.camera.worker import CameraRegistry
from loopool.config import Settings
from loopool.db.store import Store
from loopool.vision.detections import FrameDetections
from loopool.vision.shots import ShotPipeline
from loopool.vision.tracker import GatedTracker

from ..billiards import DT, TABLE, Sim, SimBall, emit
from ..synth import CAL
from ..vision.test_shots_sim import BYSTANDERS, straight_pot_setup, toward

NOW = 1_700_000_000_000


class Clock:
    def __init__(self):
        self.t = NOW

    def __call__(self) -> int:
        self.t += 1000
        return self.t


def runtime(tmp_path) -> Runtime:
    rt = Runtime(
        settings=Settings(_env_file=None, staff_pin="", public_base_url="http://t"),
        store=Store("sqlite://"),
        clock=Clock(),
        frames_dir=tmp_path / "frames",
    )
    rt.sent = []  # type: ignore[attr-defined]
    rt.send_messages = rt.sent.extend  # type: ignore[method-assign,attr-defined]
    return rt


def straight_pot_frames(seconds: float = 12.0) -> list[FrameDetections]:
    """Detections of the simulated game: the cue ball pots the 1 in the top-right pocket at 4 s."""
    _, obj, cue = straight_pot_setup()
    sim = Sim(
        [SimBall(0, *cue), SimBall(1, *obj), *[SimBall(b.ident, b.x, b.y) for b in BYSTANDERS]], friction=40.0
    )
    rng = np.random.default_rng(5)
    out = []
    for i, t in enumerate(sim.run(seconds)):
        if abs(t - 4.0) < DT / 2:
            b = next(b for b in sim.balls if b.ident == 0)
            b.vx, b.vy = toward(cue, obj, 260.0)
        out.append(FrameDetections(i, t, emit(sim, rng)))
    return out


def one_record(frames=None):
    pipe = ShotPipeline(GatedTracker(TABLE))
    for f in frames or straight_pot_frames():
        pipe.update(f.t, f.detections)
    pipe.flush()
    assert len(pipe.shots) == 1
    return pipe.shots[0]


def start_game(rt: Runtime, game_type="8") -> None:
    out = rt.perform("start_match", {"table": "T1", "players": "Lee, Sam", "gameType": game_type})
    assert out.ok


def table1(rt: Runtime):
    return rt.store.read().tables[0]


def test_a_camera_shot_is_played_by_the_rules_stored_and_announced(tmp_path):
    rt = runtime(tmp_path)
    start_game(rt)
    record = one_record()
    seen = rt.hub.version
    applied = apply_shot_record(rt, "T1", record, CAL)
    assert (applied.kind, applied.shot_no) == ("game", 1)
    g = table1(rt).game
    assert (
        1 not in g.on_table and g.shots[0].potted == [1] and g.turn == "challenger"
    )  # Lee broke and potted: shoots on
    assert g.shots[0].measured["score"] is not None and g.shots[0].measured["firstContactConfidence"] > 0.8
    rows = rt.store.shots("T1")
    assert (
        len(rows) == 1
        and rows[0]["game_id"] == g.id
        and rows[0]["shot_no"] == 1
        and rows[0]["record"]["start_t"] > 3.9
    )
    assert rows[0]["score"] == g.shots[0].measured["score"]
    assert rt.hub.version == seen + 1 and rt.hub.events_after(0)[1][-1]["kind"] == "game"
    # the player stats follow from the score
    assert rt.store.read().players["p_lee_102"].shots == 1


def test_a_shot_with_no_game_on_is_a_practice_shot_scored_but_not_counted(tmp_path):
    rt = runtime(tmp_path)
    applied = apply_shot_record(rt, "T1", one_record(), CAL)
    assert applied.kind == "practice" and applied.shot_no is None
    p = table1(rt).practice
    assert p["potted"] == [1] and 0 <= p["score"] <= 100 and p["grade"] and p["foul"] is None
    assert rt.store.read().players == {} and len(rt.store.shots("T1")) == 1
    pub = rt.state()["tables"][0]
    assert pub["practice"]["potted"] == [1] and pub["status"] == "empty"


def test_a_shot_while_a_review_waits_is_kept_but_not_played(tmp_path):
    rt = runtime(tmp_path)
    start_game(rt)
    rt.perform(
        "shot", {"table": "T1", "event": '{"potted": [], "firstContact": 1}'}
    )  # Lee breaks, nothing in
    rt.perform("shot", {"table": "T1", "event": '{"potted": [2], "firstContact": 2}'})  # Sam takes solids
    rt.perform(
        "shot",
        {"table": "T1", "event": '{"potted": [], "firstContact": 12, "confidence": {"firstContact": 0.4}}'},
    )
    assert table1(rt).game.status == "review"
    applied = apply_shot_record(rt, "T1", one_record(), CAL)
    assert applied.kind == "ignored" and "review" in applied.note
    assert len(table1(rt).game.shots) == 3 and len(rt.store.shots("T1")) == 1  # not played, but not lost


def test_the_snapshot_after_a_shot_is_saved_and_served(tmp_path):
    rt = runtime(tmp_path)
    start_game(rt)
    image = np.full((540, 960, 3), 90, np.uint8)
    apply_shot_record(rt, "T1", one_record(), CAL, image)
    path = rt.frame_path("T1")
    assert path.is_file() and path.read_bytes()[:2] == b"\xff\xd8"
    assert table1(rt).frame_at is not None and rt.state()["tables"][0]["frameAt"] == table1(rt).frame_at


def test_no_picture_means_no_snapshot_and_no_frame_time(tmp_path):
    rt = runtime(tmp_path)
    start_game(rt)
    apply_shot_record(rt, "T1", one_record(), CAL, None)
    assert not rt.frame_path("T1").exists() and table1(rt).frame_at is None


def test_a_shot_for_an_unknown_table_is_an_error_not_a_silent_loss(tmp_path):
    with pytest.raises(ValueError, match="unknown table"):
        apply_shot_record(runtime(tmp_path), "T9", one_record(), CAL)


# ------------------------------------------------------------------ the worker
class GatedFeed(Feed):
    """A feed that waits for the test before it ends, so that 'running' can be observed."""

    def __init__(self, frames):
        self.inner, self.gate, self.closed = CachedFeed(frames), threading.Event(), False

    def __iter__(self):
        yield from self.inner
        self.gate.wait(10)

    def close(self):
        self.closed = True


def test_a_running_camera_makes_its_table_refereed_and_live(tmp_path):
    rt = runtime(tmp_path)
    rt.cameras = CameraRegistry(rt)
    feed = GatedFeed(straight_pot_frames(6.0)[:50])
    assert rt.state()["tables"][2]["camLive"] is False
    cam = rt.cameras.start("T3", feed, CAL)
    try:
        assert rt.running_cameras() == {"T3"}
        t3 = rt.state()["tables"][2]
        assert t3["camLive"] and t3["camera"] and rt.cameras.status("T3")["state"] == "running"
        with pytest.raises(RuntimeError, match="already running"):
            rt.cameras.start("T3", GatedFeed([]), CAL)
        # a game started now on this table is a camera game
        rt.perform("start_match", {"table": "T3", "players": "Kim, Pat"})
        assert table_of(rt, "T3").game.mode == "camera"
    finally:
        feed.gate.set()
        cam.join(5)
    assert cam.state == "finished" and feed.closed and rt.running_cameras() == set()
    assert rt.state()["tables"][2]["camLive"] is False


def table_of(rt: Runtime, tid: str):
    return rt.store.read().table(tid)


def test_the_worker_plays_a_whole_simulated_shot_into_the_game(tmp_path):
    rt = runtime(tmp_path)
    rt.cameras = CameraRegistry(rt)
    start_game(rt)
    cam = rt.cameras.start("T1", CachedFeed(straight_pot_frames()), CAL)
    assert cam.join(60) and cam.state == "finished" and cam.error is None
    g = table1(rt).game
    assert [s.potted for s in g.shots] == [[1]] and cam.shots == 1 and cam.status()["videoTime"] > 11
    assert [e["kind"] for e in rt.hub.events_after(0)[1]] == ["game"]


def test_a_failing_camera_reports_it_and_does_not_take_the_server_down(tmp_path):
    rt = runtime(tmp_path)
    rt.cameras = CameraRegistry(rt)

    class Broken(Feed):
        def __iter__(self):
            yield FeedItem(0.0, [], lambda: None)
            raise OSError("the camera cable fell out")

    cam = rt.cameras.start("T1", Broken(), CAL)
    assert cam.join(10) and cam.state == "failed" and "cable" in cam.status()["error"]
    assert rt.running_cameras() == set() and rt.cameras.status("T1")["state"] == "failed"


def test_a_camera_can_be_stopped_while_it_is_running(tmp_path):
    rt = runtime(tmp_path)
    rt.cameras = CameraRegistry(rt)

    class Endless(Feed):
        def __iter__(self):
            for i in range(10**6):
                yield FeedItem(i * DT, [], lambda: None)

    cam = rt.cameras.start("T1", Endless(), CAL, speed=1.0)  # paced at video speed, so it would run for ever
    assert rt.cameras.stop("T1") is True
    assert cam.join(5) and cam.state == "stopped" and rt.running_cameras() == set()
    assert rt.cameras.stop("T1") is False  # already stopped
    assert rt.cameras.stop("T2") is False and rt.cameras.status("T2")["state"] == "off"
