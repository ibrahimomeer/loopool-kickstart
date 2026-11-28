"""Phase 2 replay checks on the demo video: the detector against hand-verified frames (test_videos/demo.balls.json)."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from loopool.config import TEST_VIDEOS_DIR
from loopool.vision.calibration import Calibration
from loopool.vision.detector import ClassicalDetector
from loopool.vision.evaluate import evaluate, summarise
from loopool.vision.source import read_frame_at

pytestmark = pytest.mark.replay


@pytest.fixture(scope="module")
def cal() -> Calibration:
    p = TEST_VIDEOS_DIR / "demo.calibration.json"
    if not p.is_file():
        pytest.skip("demo.calibration.json is missing")
    return Calibration.load(p)


@pytest.fixture(scope="module")
def truth() -> dict:
    p = TEST_VIDEOS_DIR / "demo.balls.json"
    if not p.is_file():
        pytest.skip("demo.balls.json is missing")
    return json.loads(p.read_text())


@pytest.fixture(scope="module")
def scores(cal, truth):
    from loopool.config import DEMO_VIDEO

    if not DEMO_VIDEO.is_file():
        pytest.skip("demo video is missing")
    return evaluate(ClassicalDetector(), DEMO_VIDEO, cal, truth)


def test_every_verified_ball_is_found_and_nothing_else(scores):
    for s in scores:
        assert (s.fn, s.fp) == (0, 0), f"t={s.t}s: {s.fn} balls missed, {s.fp} phantom detections"


def test_positions_are_tight(scores):
    assert summarise(scores)["max_error_cm"] < 0.5


def test_most_solid_stripe_cue_eight_calls_are_right(scores):
    """Independent check: kinds at t=90 were verified by eye. One known miss: a stripe against the rail, mostly
    showing its white cap, reads as the cue ball. Phase 3 fuses calls over time to fix that."""
    s = summarise(scores)
    assert s["kind_checked"] >= 14 and s["kind_accuracy"] >= 12 / 14


def test_the_racked_balls_are_resolved_into_fifteen_plus_the_cue(demo_video, cal):
    dets = ClassicalDetector().detect(read_frame_at(demo_video, 0).image, cal)
    assert sum(d.source == "rack" for d in dets) == 15
    assert len(dets) == 16
    assert sum(d.label.kind == "cue" for d in dets) >= 1
    assert sum(d.label.kind == "eight" for d in dets) == 1
    racked = np.array([[d.x_cm, d.y_cm] for d in dets if d.source == "rack"])
    assert (
        20 < racked[:, 0].min() and racked[:, 0].max() < 55
    )  # on the left of the table where the rack stands


def test_the_players_arm_is_an_occluder_and_not_a_ball(demo_video, cal):
    dets = ClassicalDetector().detect(read_frame_at(demo_video, 150).image, cal)
    assert [d.kind for d in dets].count("occluder") == 1
    assert [d.kind for d in dets].count("ball") == 10


def test_balls_that_did_not_move_are_in_the_same_place_every_time(demo_video, cal):
    """Balls at rest between t=90 and t=150 must be reported at the same spot (sub-millimetre jitter, no drift)."""
    det = ClassicalDetector()
    a = {(round(d.x_cm), round(d.y_cm)): d for d in det.detect(read_frame_at(demo_video, 90).image, cal)}
    b = det.detect(read_frame_at(demo_video, 150).image, cal)
    same = 0
    for d in b:
        near = [o for o in a.values() if np.hypot(o.x_cm - d.x_cm, o.y_cm - d.y_cm) < 1.0]
        if d.kind == "ball" and near:
            same += 1
            assert np.hypot(near[0].x_cm - d.x_cm, near[0].y_cm - d.y_cm) < 0.15
    assert same >= 7


def test_the_8_ball_resting_at_the_side_pocket_is_seen_in_every_frame(demo_video, cal, truth):
    for fr in truth["frames"][1:]:
        dets = ClassicalDetector().detect(read_frame_at(demo_video, fr["t"]).image, cal)
        eights = [d for d in dets if d.label and d.label.kind == "eight"]
        assert len(eights) == 1 and abs(eights[0].x_cm - 98.6) < 0.5 and abs(eights[0].y_cm - 93.5) < 0.6


def test_detection_is_fast_enough_for_real_time_replay(demo_video, cal):
    img = read_frame_at(demo_video, 90).image
    det = ClassicalDetector()
    det.detect(img, cal)  # warm up
    t0 = time.perf_counter()
    for _ in range(10):
        det.detect(img, cal)
    per_frame = (time.perf_counter() - t0) / 10
    assert per_frame < 0.15, f"{per_frame * 1000:.0f} ms per frame"


def test_the_downloaded_model_weights_pass_the_safety_scan_if_present():
    from loopool.config import REPO_ROOT
    from loopool.vision.weights import scan_weights

    p = REPO_ROOT / "models" / "binssin-poolball" / "model.pt"
    if not p.is_file():
        pytest.skip("weights not downloaded")
    r = scan_weights(p)
    assert r.ok, r.denied + r.unknown + r.problems
    assert r.sha256 == "7f3079fdf942b7f2df062a70a63c0e74d34b8fa8b200d06236cdc684ac144b6e"
