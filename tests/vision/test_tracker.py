from __future__ import annotations

import math

import numpy as np
import pytest

from loopool.vision.tracker import ByteTrackTracker, GatedTracker

from ..billiards import DT, TABLE, Sim, SimBall, emit

ARM_OVER_BALL = [[48.0, 38.0], [74.0, 38.0], [74.0, 62.0], [48.0, 62.0]]


def rng():
    return np.random.default_rng(11)


def drive(sim, tracker, seconds, *, r=None, launches=(), **kw):
    """Step the simulation and the tracker together; returns the tracker output per frame.

    `launches` is [(time, ident, vx, vy)]: balls start at rest, as in a real game, and are hit at those times."""
    r = r or rng()
    out, pending = [], sorted(launches)
    t0 = sim.t
    for t in sim.run(seconds):
        while pending and t - t0 >= pending[0][0]:
            _, ident, vx, vy = pending.pop(0)
            ball = next(b for b in sim.balls if b.ident == ident)
            ball.vx, ball.vy = vx, vy
        out.append(tracker.update(t, emit(sim, r, **kw)))
    return out


def by_ident(frame):
    return {b.identity: b for b in frame if b.identity is not None}


def test_balls_appear_as_confirmed_tracks_after_a_few_frames():
    sim = Sim([SimBall(1, 40, 20), SimBall(2, 100, 60), SimBall(0, 150, 40)])
    tr = GatedTracker(TABLE)
    frames = drive(sim, tr, 0.5)
    assert len(frames[0]) == 0 and len(frames[1]) == 0  # not yet confirmed
    assert len(frames[5]) == 3 and all(b.status == "confirmed" for b in frames[5])
    assert len({b.track_id for f in frames for b in f}) == 3


def test_a_rolling_ball_keeps_one_id_a_good_velocity_and_comes_to_rest():
    sim = Sim([SimBall(3, 20, 48)], friction=40.0)
    tr = GatedTracker(TABLE)
    frames = drive(sim, tr, 8.0, launches=[(0.5, 3, 250.0, 0.0)])
    ids = {b.track_id for f in frames for b in f}
    assert len(ids) == 1
    # mid-roll (half a second after the hit) the velocity estimate is close to the true one
    mid = frames[60][0]
    true_v = 250 - 40 * 0.5
    assert mid.vx == pytest.approx(true_v, abs=20) and abs(mid.vy) < 10
    # at the end it is at rest, reports zero speed, and sits where the ball stopped
    last = frames[-1][0]
    ball = sim.balls[0]
    assert last.at_rest and last.speed == 0.0
    assert math.hypot(last.x - ball.x, last.y - ball.y) < 0.3


def test_resting_balls_keep_their_ids_and_dont_jitter_while_others_play():
    sim = Sim([SimBall(1, 30, 20), SimBall(2, 120, 70), SimBall(0, 60, 48, vx=300), SimBall(3, 100, 48)])
    tr = GatedTracker(TABLE)
    frames = drive(sim, tr, 3.0)
    first = {b.identity: b.track_id for b in frames[40] if b.identity is not None}
    last = {b.identity: b.track_id for b in frames[-1] if b.identity is not None}
    for ident in (1, 2):  # the two bystanders
        assert first[ident] == last[ident]
    still = [b for b in frames[-1] if b.identity in (1, 2)]
    assert all(b.at_rest and b.speed == 0.0 for b in still)


def test_a_collision_keeps_both_balls_and_their_identities():
    """The cue ball strikes the 3 head on: the cue stops, the 3 goes."""
    sim = Sim([SimBall(0, 50, 48), SimBall(3, 100, 48)], friction=20.0)
    tr = GatedTracker(TABLE)
    frames = drive(sim, tr, 2.0, launches=[(0.5, 0, 300.0, 0.0)])
    assert len({b.track_id for f in frames for b in f}) == 2
    end = by_ident(frames[-1])
    assert set(end) == {0, 3}
    ball3 = next(b for b in sim.balls if b.ident == 3)
    # a fast ball is a smeared detection and the filter trails it by a few milliseconds: a couple of cm at most
    assert math.hypot(end[3].x - ball3.x, end[3].y - ball3.y) < 2.5


def test_a_resting_ball_that_is_struck_is_followed_not_dropped():
    """It moves further in one frame than a resting ball's tight gate: the wide re-acquisition pass must catch it."""
    sim = Sim([SimBall(0, 30, 48), SimBall(2, 55, 48), SimBall(1, 150, 20)], friction=10.0)
    tr = GatedTracker(TABLE)
    frames = drive(sim, tr, 2.0, launches=[(0.5, 0, 500.0, 0.0)])
    ids = {b.track_id for f in frames for b in f}
    assert len(ids) == 3, f"expected 3 tracks, got {len(ids)}"
    assert not tr.ended
    # and the struck ball stays MEASURED through its fast first moments (the wide pass), not coasting on a guess
    cue_id = next(b.track_id for b in frames[40] if b.identity == 0)
    first_frames = [
        next(b for b in f if b.track_id == cue_id) for f in frames[31:36]
    ]  # frames just after the hit
    assert all(b.measured for b in first_frames), [(b.status, b.measured) for b in first_frames]


def test_a_cushion_bounce_does_not_break_the_track():
    sim = Sim([SimBall(1, 160, 40)], friction=15.0)
    tr = GatedTracker(TABLE)
    frames = drive(sim, tr, 3.5, launches=[(0.5, 1, 300.0, -40.0)])
    assert len({b.track_id for f in frames for b in f}) == 1


def test_a_short_dropout_of_a_rolling_ball_is_bridged():
    sim = Sim([SimBall(2, 20, 30)], friction=10.0)
    tr = GatedTracker(TABLE)
    gone = lambda b, t: 1.0 <= t < 1.25  # noqa: E731  a quarter second of nothing (an arm swept by)
    frames = drive(sim, tr, 2.5, hidden=gone, launches=[(0.5, 2, 200.0, 30.0)])
    assert len({b.track_id for f in frames for b in f}) == 1
    assert any(b.status == "coasting" for f in frames for b in f)
    # and it is back on the true position afterwards
    ball = sim.balls[0]
    assert math.hypot(frames[-1][0].x - ball.x, frames[-1][0].y - ball.y) < 0.5


def test_a_ball_under_an_arm_is_held_for_a_long_time_and_found_again():
    sim = Sim([SimBall(5, 60, 50), SimBall(1, 20, 20)])
    tr = GatedTracker(TABLE)
    frames = drive(sim, tr, 1.0)
    pre = {b.identity: b.track_id for b in frames[-1]}
    frames = drive(sim, tr, 12.0, arm=ARM_OVER_BALL)  # twelve seconds, longer than any coast limit
    held = [b for b in frames[-1] if b.status == "occluded"]
    assert len(held) == 1 and held[0].track_id == pre[5]
    frames = drive(sim, tr, 1.0)
    assert {b.track_id for b in frames[-1]} == set(pre.values())
    assert not tr.ended


def test_without_an_arm_a_vanished_resting_ball_is_dropped_after_a_while():
    sim = Sim([SimBall(5, 60, 50), SimBall(1, 20, 20)])
    tr = GatedTracker(TABLE)
    drive(sim, tr, 1.0)
    gone = lambda b, t: b.ident == 5  # noqa: E731
    drive(sim, tr, 6.0, hidden=gone)
    assert [e.reason for e in tr.ended] in (["timeout"], ["ghost"])  # dropped either way, and never a pot


def test_a_ball_that_rolls_into_a_pocket_ends_as_a_pocket_exit_with_its_index():
    sim = Sim([SimBall(4, 96.5, 40), SimBall(1, 30, 70)], friction=5.0)
    tr = GatedTracker(TABLE)
    drive(
        sim, tr, 2.5, launches=[(1.5, 4, 0.0, -120.0)]
    )  # at rest for 1.5 s, then rolled into the top-middle pocket
    assert sim.balls[0].potted_in == 1
    pots = [e for e in tr.ended if e.reason == "pocket"]
    assert len(pots) == 1 and pots[0].pocket == 1
    assert pots[0].history.shape[1] == 5 and len(pots[0].history) > 10  # (t, x, y, vx, vy) rows
    assert tr.balls_on_table == 1  # one ball left on the table, and the tracker knows it


def test_a_ball_that_vanishes_mid_table_is_not_a_pot():
    sim = Sim([SimBall(4, 40, 48, vx=100), SimBall(1, 30, 70)], friction=5.0)
    tr = GatedTracker(TABLE)
    gone = lambda b, t: b.ident == 4 and t > 0.8  # noqa: E731
    drive(sim, tr, 4.0, hidden=gone)
    assert all(e.reason != "pocket" for e in tr.ended)


def test_a_one_frame_flicker_never_becomes_a_ball():
    sim = Sim([SimBall(1, 40, 20)])
    tr = GatedTracker(TABLE)
    r = rng()
    seen = set()
    for i, t in enumerate(sim.run(1.0)):
        d = emit(sim, r)
        if i == 20:
            d += emit(Sim([SimBall(6, 120, 70)]), r)  # one frame only
        seen |= {b.track_id for b in tr.update(t, d)}
    assert len(seen) == 1


def test_weak_detections_do_not_start_tracks():
    """Smears and splits are usually a known ball seen badly; only a confident detection may start a track."""
    from loopool.vision.detector import Detection

    tr = GatedTracker(TABLE)
    for i in range(20):
        d = [Detection(0, 0, 25, 50, 40, 0.55, "ball", 1, None, "split")]
        assert tr.update(i * DT, d) == []


def test_a_stray_detection_during_play_does_not_become_a_ball():
    """Three real balls; for a third of a second, while one is rolling, a confident detection appears in a fourth
    place. Balls cannot appear, so no fourth track. (A detection that stays for good while everything is still
    IS a ball: at a quiet moment the detector's count is taken as the truth.)"""
    sim = Sim([SimBall(1, 30, 20), SimBall(2, 100, 60), SimBall(3, 150, 40)], friction=10.0)
    tr = GatedTracker(TABLE, max_balls=3)
    r = rng()
    out = []
    for i, t in enumerate(sim.run(2.0)):
        if i == 30:
            sim.balls[0].vx = 150.0  # ball 1 rolls
        d = emit(sim, r)
        if 60 <= i < 80:
            d += emit(Sim([SimBall(6, 80, 80)]), r)
        out.append(tr.update(t, d))
    assert len({b.track_id for f in out for b in f}) == 3


def test_ball_in_hand_lets_a_new_cue_ball_appear():
    sim = Sim([SimBall(1, 30, 20), SimBall(2, 100, 60)])
    tr = GatedTracker(TABLE)
    drive(sim, tr, 1.0)
    assert tr.balls_on_table == 2  # the detector's count at the quiet moment
    sim.balls.append(SimBall(0, 70, 48))  # the cue ball is placed on the table
    frames = drive(sim, tr, 1.0)
    assert 0 in by_ident(frames[-1])


def test_identities_are_read_from_the_labels():
    sim = Sim([SimBall(0, 30, 20), SimBall(8, 60, 60), SimBall(9, 100, 30), SimBall(2, 140, 70)])
    tr = GatedTracker(TABLE)
    frames = drive(sim, tr, 1.5)
    assert {b.identity for b in frames[-1]} == {0, 8, 9, 2}


def test_filtered_position_is_closer_to_the_truth_than_the_noisy_detections():
    sim = Sim([SimBall(2, 20, 30, vx=180, vy=20)], friction=15.0)
    tr = GatedTracker(TABLE)
    r = np.random.default_rng(3)
    raw_err, kf_err = [], []
    for t in sim.run(2.5):
        dets = emit(sim, r, noise=0.4)
        out = tr.update(t, dets)
        if out and t > 0.5:
            ball = sim.balls[0]
            raw_err.append(math.hypot(dets[0].x_cm - ball.x, dets[0].y_cm - ball.y))
            kf_err.append(math.hypot(out[0].x - ball.x, out[0].y - ball.y))
    assert np.mean(kf_err) < np.mean(raw_err)


def test_a_coasting_prediction_never_leaves_the_table():
    sim = Sim([SimBall(2, 150, 40, vx=300, vy=60)], friction=5.0)
    tr = GatedTracker(TABLE)
    gone = lambda b, t: t > 0.3  # noqa: E731
    frames = drive(sim, tr, 0.9, hidden=gone)
    for f in frames:
        for b in f:
            assert -1 <= b.x <= TABLE.length + 1 and -1 <= b.y <= TABLE.width + 1


def test_bytetrack_baseline_follows_a_slow_ball():
    pytest.importorskip("trackers")
    sim = Sim([SimBall(1, 40, 20, vx=15.0), SimBall(2, 100, 60)])
    bt = ByteTrackTracker(TABLE)
    frames = drive(sim, bt, 1.0)
    assert len({b.track_id for f in frames for b in f}) == 2
