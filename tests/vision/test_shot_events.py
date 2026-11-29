"""The physics events one by one, on hand-built trajectories with known answers (no tracker, no simulator)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from loopool.vision.geometry import TableSpec
from loopool.vision.shot_events import (
    CueSample,
    cushion_hits,
    first_contact,
    follow_cue,
    match_rest,
    resolve_pots,
    spin_estimate,
)
from loopool.vision.shotrecord import FirstContact, RestBall
from loopool.vision.tracker import EndedTrack, TrackedBall

TABLE = TableSpec.from_preset("7ft")
R = TABLE.ball_radius
DT = 1 / 60


def ball(tid, x, y, vx=0.0, vy=0.0, *, rest=None, measured=True, ident=None, conf=0.9, status="confirmed"):
    speed = math.hypot(vx, vy)
    at_rest = (speed < 1e-9) if rest is None else rest
    return TrackedBall(
        tid,
        x,
        y,
        vx,
        vy,
        speed,
        at_rest,
        status,
        measured,
        ident,
        conf if ident is not None else 0.0,
        None,
        0.2,
    )


def rb(ident, x, y, tid, conf=0.9):
    return RestBall(ident, x, y, tid, conf)


def ended(tid, t, pocket, ident=None, path=None, seen=None):
    """A pocket exit; `path` is the list of (x, y) the track went through."""
    path = path or [(0.0, 0.0)]
    hist = np.array([(t - 1.5 + 0.05 * i, x, y, 0.0, 0.0) for i, (x, y) in enumerate(path)])
    return EndedTrack(
        tid, t, "pocket", path[-1], 100.0, pocket, ident, hist, seen if seen is not None else t - 0.17
    )


def frames_of(fn, t0, t1):
    """[(t, [TrackedBall...])] from fn(t) -> list of balls."""
    n = round((t1 - t0) / DT)
    return [(t0 + i * DT, fn(t0 + i * DT)) for i in range(n + 1)]


def cue_samples_of(fr, tid=1):
    out = []
    for t, bl in fr:
        b = next(x for x in bl if x.track_id == tid)
        out.append(CueSample(t, b.x, b.y, b.vx, b.vy, b.speed, True, tid))
    return out


# ------------------------------------------------------------------ pots: who vanished, where, when
def test_a_ball_with_a_pocket_exit_on_its_own_track_is_potted_there():
    before = [rb(0, 50, 48, 1), rb(7, 150, 30, 2), rb(3, 40, 20, 3)]
    after = [rb(0, 140, 40, 1), rb(3, 40, 20, 3)]
    pots, rows, notes = resolve_pots(before, after, [ended(2, 5.0, 2, 7, [(150, 30), (190, 2)])], cue_index=0)
    assert [(p.identity, p.pocket, p.seen_exit) for p in pots] == [(7, 2, True)]
    assert pots[0].t == pytest.approx(4.83)  # the last frame it was seen, not when the track was closed
    assert rows == [1] and notes == []


def test_two_balls_potted_in_one_shot_each_get_their_own_pocket_and_time_order():
    before = [rb(0, 50, 48, 1), rb(7, 150, 30, 2), rb(3, 40, 20, 3), rb(4, 100, 80, 4)]
    after = [rb(0, 90, 50, 1), rb(3, 40, 20, 3)]
    exits = [ended(4, 6.0, 4, 4, [(100, 80), (96, 96)]), ended(2, 5.0, 2, 7, [(150, 30), (190, 2)])]
    pots, _, _ = resolve_pots(before, after, exits, cue_index=0)
    assert [(p.identity, p.pocket) for p in pots] == [(7, 2), (4, 4)]  # sorted by when they went in


def test_a_vanished_ball_with_a_firm_number_but_no_exit_is_a_pot_with_no_pocket():
    before = [rb(0, 50, 48, 1), rb(3, 40, 20, 3, conf=0.9)]
    after = [rb(0, 90, 50, 1)]
    pots, _, _ = resolve_pots(before, after, [], cue_index=0)
    assert [(p.identity, p.pocket, p.seen_exit, p.t) for p in pots] == [(3, None, False, None)]
    assert pots[0].confidence < 0.7  # less sure than one with an exit


def test_a_ghost_that_vanishes_with_no_exit_and_no_number_is_not_a_pot():
    before = [
        rb(0, 50, 48, 1),
        rb(3, 40, 20, 3),
        rb(None, 63, 46, 9, conf=0.0),
    ]  # the 9 is a ghost by the stick
    after = [rb(0, 90, 50, 1), rb(3, 40, 20, 3)]
    pots, rows, notes = resolve_pots(before, after, [], cue_index=0)
    assert pots == [] and rows == []
    assert any("not counted as a pot" in n for n in notes)


def test_a_ghost_with_a_faint_number_is_not_a_pot_either():
    before = [rb(0, 50, 48, 1), rb(10, 4, 23, 35, conf=0.05)]
    after = [rb(0, 90, 50, 1)]
    pots, _, _ = resolve_pots(before, after, [], cue_index=0)
    assert pots == []


def test_a_label_that_flickered_on_a_ball_that_did_not_move_is_not_a_pot():
    """The 8 sits still but one view reads it as the cue ball. A nameless ghost beside it vanishes. The ghost is what
    left, not the 8: a ball that has not moved is the same ball whatever its label now says."""
    before = [rb(0, 50, 48, 1), rb(8, 150.0, 30.0, 2, conf=0.9), rb(None, 145.0, 33.0, 3, conf=0.0)]
    after = [rb(0, 90.0, 50.0, 1), rb(0, 150.0, 30.0, 2)]  # the 8 now reads as another cue ball
    pots, rows, _ = resolve_pots(before, after, [], cue_index=0)
    assert pots == [] and rows == []


def test_a_ball_that_moved_is_matched_by_its_number_not_by_the_nearest_ball():
    before = [rb(1, 50, 48, 1), rb(2, 60, 48, 2), rb(0, 20, 48, 3)]
    after = [rb(2, 150, 20, 2), rb(1, 61, 49, 1), rb(0, 20, 48, 3)]  # the 1 and the 2 traded places
    m = match_rest(before, after)
    assert [j for j, _ in m] == [1, 0, 2]


def test_the_cue_track_that_rides_on_into_the_object_balls_pocket_is_paired_with_that_ball():
    """At a stop shot the cue ball's track carries on as the ball it hit and runs into the pocket. The cue ball itself
    (stopped, read as the cue ball again) is still on the table. The exit belongs to the 5, whose spot it passed."""
    before = [rb(0, 13, 22, 12), rb(5, 150, 5, 26), rb(9, 44, 38, 5)]
    after = [rb(0, 131, 5, 26), rb(9, 44, 38, 5)]  # the cue ball ended where it hit, on a NEW track
    ride = ended(12, 188.24, 2, 0, [(13, 22), (54, 17), (99, 11), (139, 6), (178, 3.5), (192, 1)])
    pots, rows, _ = resolve_pots(before, after, [ride], cue_index=0)
    assert [(p.identity, p.pocket) for p in pots] == [(5, 2)]
    assert 0 not in [before[i].identity for i in rows]


def test_the_cue_ball_vanishing_without_a_pocket_exit_is_not_a_scratch():
    before = [rb(0, 50, 48, 1), rb(3, 40, 20, 3)]
    after = [rb(3, 40, 20, 3)]
    pots, rows, notes = resolve_pots(before, after, [], cue_index=0)
    assert pots == [] and rows == []
    assert any("cue ball" in n for n in notes)


def test_the_cue_ball_with_a_pocket_exit_is_a_scratch():
    before = [rb(0, 150, 50, 1), rb(3, 40, 20, 3)]
    after = [rb(3, 40, 20, 3)]
    pots, rows, _ = resolve_pots(before, after, [ended(1, 4.0, 5, 0, [(150, 50), (192, 96)])], cue_index=0)
    assert [(p.identity, p.pocket) for p in pots] == [(0, 5)] and rows == [0]


def test_a_pocket_exit_with_no_ball_to_belong_to_is_ignored_and_noted():
    """The cue stick's ghost ran into a pocket: the count did not change, so nobody was potted."""
    before = [rb(0, 50, 48, 1), rb(3, 40, 20, 3)]
    after = [rb(0, 90, 50, 1), rb(3, 40, 20, 3)]
    pots, _, notes = resolve_pots(
        before, after, [ended(23, 64.88, 3, None, [(30, 70), (2, 94)])], cue_index=0
    )
    assert pots == []
    assert any("no ball to belong to" in n for n in notes)


def test_an_unnamed_ball_with_a_pocket_exit_on_its_own_track_is_a_pot_with_no_number():
    before = [rb(0, 50, 48, 1), rb(None, 150, 30, 2, conf=0.0)]
    after = [rb(0, 90, 50, 1)]
    pots, _, _ = resolve_pots(before, after, [ended(2, 5.0, 2, None, [(150, 30), (190, 2)])], cue_index=0)
    assert [(p.identity, p.pocket) for p in pots] == [(None, 2)]


# ------------------------------------------------------------------ cushions
def moving_ball(tid, path, measured=True):
    """frames of one ball whose position is path(t); velocity from a numerical derivative."""

    def fn(t):
        x, y = path(t)
        x2, y2 = path(t + 1e-3)
        return [ball(tid, x, y, (x2 - x) / 1e-3, (y2 - y) / 1e-3, rest=False, measured=measured)]

    return fn


def bounce_off_top(speed=100.0, x=60.0):
    """Comes up to the top cushion at `speed`, bounces at t=1.0 with 80% of the speed, and goes away again."""
    y_c = R  # centre height when touching

    def path(t):
        if t < 1.0:
            return x, y_c + speed * (1.0 - t)
        return x + 20 * (t - 1.0), y_c + 0.8 * speed * (t - 1.0)

    return path


def test_a_ball_bouncing_off_the_top_cushion_is_one_cushion_hit_with_its_speed():
    hits = cushion_hits(frames_of(moving_ball(1, bounce_off_top()), 0.5, 1.5), TABLE, {1})
    assert [(h.rail, h.ball) for h in hits] == [("top", "cue")]
    assert hits[0].t == pytest.approx(1.0, abs=0.03)
    assert hits[0].speed_in == pytest.approx(100.0, rel=0.3)


def test_a_ball_rolling_along_a_cushion_does_not_hit_it():
    path = lambda t: (20 + 100 * t, R + 0.2)  # noqa: E731  skims the top cushion
    assert cushion_hits(frames_of(moving_ball(1, path), 0.0, 1.0), TABLE, {1}) == []


def test_a_ball_resting_against_a_cushion_does_not_hit_it():
    path = lambda t: (60 + 0.2 * math.sin(40 * t), R + 0.1)  # noqa: E731  jitter by a couple of mm
    fr = frames_of(lambda t: [ball(1, *path(t), 0.0, 0.0, rest=True)], 0.0, 1.0)
    assert cushion_hits(fr, TABLE, {1}) == []


def test_a_bounce_inside_a_pocket_mouth_is_not_a_cushion_hit():
    hits = cushion_hits(
        frames_of(moving_ball(1, bounce_off_top(x=96.5)), 0.5, 1.5), TABLE, {1}
    )  # the top-middle pocket
    assert hits == []


def test_a_bounce_that_was_only_the_trackers_own_coasting_prediction_is_not_evidence():
    fr = frames_of(moving_ball(1, bounce_off_top(), measured=False), 0.5, 1.5)
    assert cushion_hits(fr, TABLE, {1}) == []


def test_after_the_first_contact_nobody_can_say_which_ball_bounced():
    fr = frames_of(moving_ball(1, bounce_off_top()), 0.5, 1.5)
    # the ball bounces at t=1.0. If the first contact comes later (a kick shot) it is the cue ball alone that bounced;
    # if the contact came first, the track may have swapped to another ball in the collision
    assert cushion_hits(fr, TABLE, {1}, contact_t=1.4)[0].ball == "cue"
    assert cushion_hits(fr, TABLE, {1}, contact_t=0.8)[0].ball == "ball"
    assert (
        cushion_hits(fr, TABLE, {1}, contact_t=None)[0].ball == "cue"
    )  # never any contact: it is the cue ball


def test_the_same_bounce_seen_on_two_tracks_is_one_hit():
    a, b = moving_ball(1, bounce_off_top()), moving_ball(2, bounce_off_top())
    fr = frames_of(lambda t: a(t) + b(t), 0.5, 1.5)
    assert len(cushion_hits(fr, TABLE, {1})) == 1


# ------------------------------------------------------------------ first contact
def cue_rolls(x0, y0, vx, vy, t_hit, tid=1):
    """The cue ball rolls from (x0, y0) at (vx, vy) and stops dead at t_hit (a stun shot)."""

    def fn(t):
        if t < t_hit:
            return [ball(tid, x0 + vx * t, y0 + vy * t, vx, vy, rest=False)]
        return [ball(tid, x0 + vx * t_hit, y0 + vy * t_hit)]

    return fn


def struck(tid, x, y, t_hit, vx, vy):
    def fn(t):
        if t < t_hit:
            return [ball(tid, x, y)]
        return [ball(tid, x + vx * (t - t_hit), y + vy * (t - t_hit), vx, vy, rest=False)]

    return fn


def combine(*fns):
    return lambda t: [b for f in fns for b in f(t)]


def contact_frames(*fns, t1=2.0):
    return frames_of(combine(*fns), 0.0, t1)


def test_the_ball_that_is_struck_first_is_the_first_contact():
    before = [rb(0, 50, 48, 1), rb(4, 100, 48, 2), rb(5, 100, 80, 3)]
    # the cue ball (200 cm/s) reaches the 4 after 0.22 s and stops; the 4 leaves at 200 cm/s
    t_hit = (100 - 2 * R - 50) / 200.0
    fr = contact_frames(
        cue_rolls(50, 48, 200, 0, t_hit), struck(2, 100, 48, t_hit, 200, 0), lambda t: [ball(3, 100, 80)]
    )
    cue = cue_samples_of(fr)
    fc = first_contact(fr, before, 0, cue, TABLE, start_t=0.0)
    assert fc is not None and fc.identity == 4
    assert fc.t == pytest.approx(t_hit, abs=0.05) and fc.confidence > 0.8


def test_a_ball_nudged_by_a_hand_is_not_the_first_contact():
    before = [rb(0, 50, 48, 1), rb(4, 100, 48, 2), rb(5, 100, 80, 3)]
    t_hit = (100 - 2 * R - 50) / 200.0
    fr = contact_frames(
        cue_rolls(50, 48, 200, 0, t_hit),
        struck(2, 100, 48, t_hit, 200, 0),
        struck(
            3, 100, 80, t_hit - 0.1, 0, 30
        ),  # the 5 creeps off at 30 cm/s a little earlier: a brush, not a hit
    )
    fc = first_contact(fr, before, 0, cue_samples_of(fr), TABLE, 0.0)
    assert fc.identity == 4


def test_on_a_break_the_ball_the_cue_ball_was_heading_for_is_the_first_contact():
    """Eight balls leave in the same frame; the head ball (nearest the cue ball's line) is the one it touched."""
    spots = [
        (120.0, 48.0),
        (125.2, 45.1),
        (125.2, 50.9),
        (130.4, 42.2),
        (130.4, 48.0),
        (130.4, 53.8),
    ]  # a triangle
    rack = [rb(i + 1, x, y, 10 + i) for i, (x, y) in enumerate(spots)]
    head = rack[0]
    before = [rb(0, 30, 48, 1), *rack]
    t_hit = (head.x - 2 * R - 30) / 600.0
    fns = [cue_rolls(30, 48, 600, 0, t_hit)] + [struck(r.track_id, r.x, r.y, t_hit, 300, 0) for r in rack]
    fr = contact_frames(*fns, t1=1.0)
    fc = first_contact(fr, before, 0, cue_samples_of(fr), TABLE, 0.0)
    assert fc.identity == head.identity


def test_a_ghost_beside_the_cue_ball_does_not_beat_the_ball_that_was_really_hit():
    before = [rb(0, 50, 48, 1), rb(None, 63, 47, 9, conf=0.0), rb(4, 100, 48, 2)]
    t_hit = (100 - 2 * R - 50) / 200.0
    fr = contact_frames(
        cue_rolls(50, 48, 200, 0, t_hit), struck(2, 100, 48, t_hit, 200, 0), struck(9, 63, 47, 0.02, 150, 0)
    )
    fc = first_contact(fr, before, 0, cue_samples_of(fr), TABLE, 0.0)
    assert fc.identity == 4


def test_no_ball_moving_means_no_first_contact():
    before = [rb(0, 50, 48, 1), rb(4, 100, 48, 2)]
    fr = contact_frames(cue_rolls(50, 48, 100, 0, 5.0), lambda t: [ball(2, 100, 48)])
    assert first_contact(fr, before, 0, cue_samples_of(fr), TABLE, 0.0) is None


def test_a_ball_hidden_under_an_arm_is_still_at_its_spot_not_departed():
    before = [rb(0, 50, 48, 1), rb(4, 100, 48, 2)]
    hidden = lambda t: [ball(2, 100, 48, status="occluded", measured=False)]  # noqa: E731
    fr = contact_frames(cue_rolls(50, 48, 100, 0, 5.0), hidden)
    assert first_contact(fr, before, 0, cue_samples_of(fr), TABLE, 0.0) is None


# ------------------------------------------------------------------ following the cue ball
def test_a_new_track_near_where_the_cue_ball_should_be_takes_over_when_the_old_one_is_lost():
    # the cue ball (track 1) is lost at t=0.5 at 300 cm/s; a NEW track 7 appears 3 cm further along its line
    def fn(t):
        if t < 0.5:
            return [ball(1, 50 + 300 * t, 48, 300, 0, rest=False)]
        return [ball(7, 50 + 300 * t, 48, 300, 0, rest=False)]

    fr = frames_of(fn, 0.0, 0.8)
    cue = follow_cue(fr, 1, seen_before={1})
    assert all(s is not None for s in cue)
    assert cue[-1].track_id == 7 and cue[-1].x == pytest.approx(50 + 300 * 0.8, abs=0.5)


def test_a_ball_that_was_already_on_the_table_never_takes_the_cue_ball_over():
    # the cue ball's detection is lost at 0.4 s; the 4 (track 2, on the table before) is struck right there and moves
    def fn(t):
        out = []
        if t < 0.4:
            out.append(ball(1, 50 + 300 * t, 48, 300, 0, rest=False))
        out.append(
            ball(2, 100 + (300 * (t - 0.4) if t > 0.4 else 0), 48, 300 if t > 0.4 else 0, 0, rest=t <= 0.4)
        )
        return out

    fr = frames_of(fn, 0.0, 0.7)
    cue = follow_cue(fr, 1, seen_before={1, 2})
    assert all(s is None or s.track_id == 1 for s in cue)


# ------------------------------------------------------------------ spin
def straight_hit(after_cue_vx, t_hit=1.0, v_in=200.0):
    """A head-on hit on a ball at (100, 48): the object ball leaves at v_in, the cue ball at `after_cue_vx`."""
    x_contact = 100 - 2 * R

    def cue(t):
        if t < t_hit:
            return [ball(1, x_contact - v_in * (t_hit - t), 48, v_in, 0, rest=False)]
        vx = after_cue_vx
        return [ball(1, x_contact + vx * (t - t_hit), 48, vx, 0, rest=abs(vx) < 1e-9)]

    return frames_of(combine(cue, struck(2, 100, 48, t_hit, v_in, 0)), 0.0, 2.0), FirstContact(
        t_hit, 4, 100, 48, 1.0, 0.9
    )


@pytest.mark.parametrize(("after_vx", "label"), [(0.0, "stun"), (70.0, "follow"), (-70.0, "draw")])
def test_the_cue_balls_path_after_a_straight_hit_gives_its_spin(after_vx, label):
    fr, fc = straight_hit(after_vx)
    est = spin_estimate(cue_samples_of(fr), fr, fc, struck_track=2)
    assert est.label == label
    assert est.note == "estimate" and est.side is None
    assert 0.0 < est.confidence <= 0.6  # never more than a moderate confidence: it is coarse


def test_a_cut_shot_with_no_spin_leaves_along_the_tangent_line_and_reads_as_stun():
    """The object ball goes off at 30 degrees; with no spin the cue ball leaves at 90 degrees to that."""
    th = math.radians(30)
    n, tang = (math.cos(th), math.sin(th)), (math.sin(th), -math.cos(th))
    v_in, t_hit = 200.0, 1.0
    contact = (100 - 2 * R * n[0], 48 - 2 * R * n[1])  # cue ball centre when it touches the ball at (100, 48)
    approach = (v_in, 0.0)
    v_obj = v_in * math.cos(th)
    v_cue = v_in * math.sin(th)

    def cue(t):
        if t < t_hit:
            return [ball(1, contact[0] - approach[0] * (t_hit - t), contact[1], v_in, 0, rest=False)]
        return [
            ball(
                1,
                contact[0] + tang[0] * v_cue * (t - t_hit),
                contact[1] + tang[1] * v_cue * (t - t_hit),
                tang[0] * v_cue,
                tang[1] * v_cue,
                rest=False,
            )
        ]

    fr = frames_of(combine(cue, struck(2, 100, 48, t_hit, v_obj * n[0], v_obj * n[1])), 0.0, 2.0)
    est = spin_estimate(cue_samples_of(fr), fr, FirstContact(t_hit, 4, 100, 48, 1.0, 0.9), struck_track=2)
    assert est.label == "stun" and abs(est.deflection_deg) < 8


def test_spin_is_unknown_when_there_is_nothing_to_read_it_from():
    fr, fc = straight_hit(0.0)
    cue = cue_samples_of(fr)
    assert spin_estimate(cue, fr, None, 2).label == "unknown"  # no contact
    assert spin_estimate(cue, fr, fc, None).label == "unknown"  # no struck ball
    barely, fc2 = straight_hit(0.0, v_in=15.0)  # too gentle: the struck ball hardly moves
    assert spin_estimate(cue_samples_of(barely), barely, fc2, 2).label == "unknown"
