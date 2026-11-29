"""Phase 4 replay checks: the whole shot pipeline over every frame of the demo video (12,202 frames).

Runs on `test_videos/demo.detections.json.gz` (no pixels needed) and `test_videos/demo.events.json`.

What is independent of the pipeline and what is not: the BALL COUNTS before and after every shot come from the
detector's quiet moments (the same derivation as the Phase 3 yardstick) and are checked here without the events file.
The ball NUMBERS, pockets and first-contact balls in `demo.events.json` are a draft derived from the pipeline's own
output and spot-checked against the video frames, so they guard against regressions rather than prove correctness
until the file has been confirmed by a person (its `status` field says so).
"""

from __future__ import annotations

import json
import math
import time

import pytest

from loopool.config import TEST_VIDEOS_DIR
from loopool.vision.calibration import Calibration
from loopool.vision.detections import load_detections
from loopool.vision.evaluate_shots import load_events, run_shots, score_shots
from loopool.vision.evaluate_tracking import quiet_stretches

pytestmark = pytest.mark.replay


@pytest.fixture(scope="module")
def cal() -> Calibration:
    p = TEST_VIDEOS_DIR / "demo.calibration.json"
    if not p.is_file():
        pytest.skip("demo.calibration.json is missing")
    return Calibration.load(p)


@pytest.fixture(scope="module")
def frames():
    p = TEST_VIDEOS_DIR / "demo.detections.json.gz"
    if not p.is_file():
        pytest.skip("demo.detections.json.gz is missing")
    return load_detections(p)[0]


@pytest.fixture(scope="module")
def truth() -> dict:
    p = TEST_VIDEOS_DIR / "demo.events.json"
    if not p.is_file():
        pytest.skip("demo.events.json is missing")
    return load_events(p)


@pytest.fixture(scope="module")
def run(cal, frames):
    t0 = time.perf_counter()
    pipe = run_shots(frames, cal)
    return pipe, (time.perf_counter() - t0) / len(frames) * 1000


@pytest.fixture(scope="module")
def shots(run):
    return run[0].shots


def test_every_real_shot_is_found_and_nothing_else_is(shots, truth):
    sc = score_shots(shots, truth)
    assert (sc.found_shots, sc.matched) == (11, 11), sc.to_dict()
    assert sc.missed == [] and sc.extra == []
    assert max(sc.start_error_s) < 0.2  # the stroke is timed to within a few frames


def test_the_nine_potted_balls_come_in_the_right_order_with_the_right_pockets(shots, truth):
    sc = score_shots(shots, truth)
    assert sc.potted_ok == sc.potted_total == 11 and sc.pockets_ok == sc.pockets_total == 9, sc.mismatches
    potted = [p.identity for s in shots for p in s.potted]
    assert potted == [13, 3, 6, 1, 7, 2, 4, 5, 8]
    assert all(
        p.seen_exit for s in shots for p in s.potted
    )  # each one has a pocket exit seen, not just a count drop
    assert not any(s.scratch for s in shots)


def test_the_first_ball_hit_matches_the_draft_events(shots, truth):
    sc = score_shots(shots, truth)
    assert sc.first_contact_ok == sc.first_contact_total == 10, sc.mismatches


def test_the_ball_counts_before_and_after_every_shot_are_the_detectors_own_counts(shots, frames):
    """Independent of the events file and of the shot logic: the count the detector saw at the last quiet stretch
    before the stroke, and at the first quiet stretch that begins after it. (The stick or an arm can keep the
    tracker busy long after the balls have stopped, so the shot's own end time is not used.)"""
    stretches = quiet_stretches(frames)
    assert len(shots) == 11
    for s in shots:
        prev = [
            q for q in stretches if q.start <= s.start_t
        ]  # (a stretch can run on a moment past the stroke)
        nxt = [q for q in stretches if q.start >= s.start_t + 0.3]
        assert nxt, f"shot at {s.start_t}: no quiet stretch after it"
        assert s.balls_after == nxt[0].count, f"shot at {s.start_t}: after"
        if prev:  # the break is the first thing in the video: there was no quiet stretch before it (16 racked balls)
            assert s.balls_before == prev[-1].count, f"shot at {s.start_t}: before"
    assert shots[0].balls_before == 16


def test_a_ghost_around_the_stick_is_neither_a_shot_nor_a_pot(shots):
    starts = [s.start_t for s in shots]
    assert not any(3.0 < t < 5.0 for t in starts)  # the stick tip dashing off at 3.55 s
    miss = next(
        s for s in shots if 62.0 < s.start_t < 63.5
    )  # the miss: the tracker reports a pocket exit at 64.9 s
    assert miss.potted == [] and miss.balls_before == miss.balls_after == 15
    assert any("no ball to belong to" in n for n in miss.notes)


def test_a_ball_whose_label_flickers_is_not_counted_as_potted(shots):
    """The maroon stripe on the right rail is read as another ball in one view; it is still there."""
    s = next(s for s in shots if 144 < s.start_t < 146)
    assert [p.identity for p in s.potted] == [7]
    assert any(rb.identity == 15 for rb in s.after)  # and the 15 is carried over, not lost


def test_the_break_hits_the_head_ball_and_pots_nothing(shots):
    s = shots[0]
    assert s.start_t == pytest.approx(10.9, abs=0.2) and s.potted == [] and s.balls_before == 16
    assert s.first_contact is not None and s.first_contact.identity == 6
    assert s.first_contact.confidence <= 0.5  # the cue ball was blurred: the contact is a good guess, said so
    assert 300 < s.cue_launch_speed < 900  # a break is fast: about 4.8 m/s by distance over time


def test_a_cue_path_that_cannot_be_trusted_says_so_and_gives_no_spin(shots):
    for s in shots:
        if not s.cue_path_complete:
            assert s.spin.label == "unknown" and s.confidence <= 0.7
    bad = {round(s.start_t) for s in shots if not s.cue_path_complete}
    assert {82, 109, 187} <= bad  # the three strokes that lost the blurred cue ball


def test_every_complete_cue_path_ends_where_the_cue_ball_came_to_rest(shots):
    for s in shots:
        if s.cue_path_complete and s.cue_end is not None and s.cue_path:
            _, x, y = s.cue_path[-1]
            assert math.hypot(x - s.cue_end[0], y - s.cue_end[1]) < 15.0, f"shot at {s.start_t}"


def test_speeds_are_physical(shots):
    for s in shots:
        if s.cue_launch_speed is not None:
            assert 40 < s.cue_launch_speed < 1200
    hard = next(s for s in shots if 82 < s.start_t < 83)
    assert hard.cue_launch_speed > 300  # the across-the-table shot that the tracker's own velocity put at 168


def test_every_record_is_json_and_maps_to_the_old_event_form(shots, cal):
    for s in shots:
        text = json.dumps(s.to_dict())
        assert "NaN" not in text and "Infinity" not in text
        ev = s.to_event_form(cal.table)
        assert ev["potted"] == [p.identity for p in s.potted if p.identity]
        # on the canvas, give or take a pocket's mouth (a ball going in is a few cm past the cushion line)
        assert all(-40 <= x <= 1040 and -40 <= y <= 540 for x, y in ev["cuePath"])
        assert all(0 <= x <= 1000 and 0 <= y <= 500 for x, y in ev["positions"].values())


def test_the_pipeline_is_deterministic(cal, frames):
    a = run_shots(frames[:3500], cal)
    b = run_shots(frames[:3500], cal)
    assert [s.to_dict() for s in a.shots] == [s.to_dict() for s in b.shots]
    assert len(a.shots) >= 1


def test_the_shot_logic_adds_little_to_the_tracker(run):
    assert run[1] < 6.0  # ms per frame, tracker included; a frame is 16.7 ms at 60 fps


def test_the_demo_plays_through_the_rules_engine_as_a_whole_game(shots, cal):
    """The 11 shots, fed to the rules engine as they come: Lee breaks, Sam takes the stripes with the 13, Lee takes
    the solids when the 3 goes in, and Lee clears them and pots the 8. The balls the rules think are on the table
    agree, after every shot, with the detector's own count (the cue ball is not counted)."""
    from loopool.domain.rules.adapters import shot_input_from_record
    from loopool.domain.rules.engine import GameSession, new_game

    session = GameSession(new_game("8-ball", "Sam", "Lee", game_id="demo", now=0, table_name="Table 1"))
    for rec in shots:
        res = session.shot(shot_input_from_record(rec, cal.table), int(rec.start_t * 1000))
        assert res.shot.fouls == [] and res.shot.possible == [], f"shot at {rec.start_t}: {res.shot.reason}"
        assert len(session.game.on_table) == rec.balls_after - 1, f"shot at {rec.start_t}"
    g = session.game
    assert g.status == "confirm" and g.winner == "challenger" and g.win_reason == "Lee potted the 8"
    assert g.groups == {"champ": "stripes", "challenger": "solids"}
    assert [s.shooter for s in g.shots] == [
        "Lee",
        "Sam",
        "Sam",
        "Lee",
        "Lee",
        "Lee",
        "Lee",
        "Lee",
        "Lee",
        "Lee",
        "Lee",
    ]
    assert g.on_table == [9, 10, 11, 12, 14, 15]  # the 8 went in last; six stripes are still on the table
    scores = [s.measured["score"] for s in g.shots]
    assert all(0 <= x <= 100 for x in scores) and all(s.measured["grade"] for s in g.shots)
    assert all(s.measured["missQuality"] == "potted" for s in g.shots if s.potted)
