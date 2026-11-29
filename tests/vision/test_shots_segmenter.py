"""The shot state machine on hand-made frames: what starts a shot, what does not, when it ends, and what the record
says when there was no quiet moment to read the table from."""

from __future__ import annotations

import pytest

from loopool.vision.geometry import TableSpec
from loopool.vision.shotrecord import ShotRecord
from loopool.vision.shots import ShotSegmenter

from .test_shot_events import R, ball, ended

TABLE = TableSpec.from_preset("7ft")
DT = 1 / 60
T_STROKE = 2.0  # the cue ball is struck here
T_HIT = T_STROKE + (100 - 2 * R - 50) / 200.0  # and reaches the 4 here
T_STOP = T_HIT + 0.5  # the 4 has rolled 50 cm and everything is still again


def table_at(t, *, cue_identity=0, ghost=None):
    """Cue ball (track 1) at (50, 48), the 4 (track 2) at (100, 48), the 5 (track 3) at (150, 20). The cue ball is
    struck at T_STROKE at 200 cm/s, stops dead on the 4, which rolls on at 100 cm/s for half a second."""
    out = []
    if t < T_STROKE:
        out.append(ball(1, 50, 48, ident=cue_identity))
    elif t < T_HIT:
        out.append(ball(1, 50 + 200 * (t - T_STROKE), 48, 200, 0, rest=False, ident=cue_identity))
    else:
        out.append(ball(1, 50 + 200 * (T_HIT - T_STROKE), 48, ident=cue_identity))
    if t < T_HIT:
        out.append(ball(2, 100, 48, ident=4))
    elif t < T_STOP:
        out.append(ball(2, 100 + 100 * (t - T_HIT), 48, 100, 0, rest=False, ident=4))
    else:
        out.append(ball(2, 100 + 100 * (T_STOP - T_HIT), 48, ident=4))
    out.append(ball(3, 150, 20, ident=5))
    if ghost:
        out += ghost(t)
    return out


def still_table(t, extra=None):
    """Nothing is ever struck: the cue ball, the 4 and the 5 sit still (plus whatever `extra(t)` adds)."""
    return [ball(1, 50, 48, ident=0), ball(2, 100, 48, ident=4), ball(3, 150, 20, ident=5)] + (
        extra(t) if extra else []
    )


class Stage:
    """Feeds a ShotSegmenter and keeps the tracker-style persistent reference snapshot."""

    def __init__(self, table_fn=table_at, quiet=lambda t: t < T_STROKE - 0.2 or t > T_STOP + 1.2, **seg_kw):
        self.seg, self.fn, self.quiet = ShotSegmenter(TABLE, **seg_kw), table_fn, quiet
        self.ref = None
        self.shots: list[ShotRecord] = []

    def run(self, t0, t1, exits=()):
        """`exits` are pocket exits, handed over on the first frame at or after their end time."""
        waiting = sorted(exits, key=lambda e: e.end_t)
        for i in range(round((t1 - t0) / DT) + 1):
            t = t0 + i * DT
            balls = self.fn(t)
            if self.quiet(t):
                self.ref = (t, balls)
            now = [e for e in waiting if e.end_t <= t]
            waiting = [e for e in waiting if e.end_t > t]
            self.shots += self.seg.update(t, balls, now, self.ref)
        return self


def test_the_cue_ball_leaving_its_spot_fast_starts_a_shot_and_stillness_ends_it():
    st = Stage().run(0, 8)
    assert len(st.shots) == 1
    s = st.shots[0]
    assert s.start_t == pytest.approx(T_STROKE, abs=0.1)
    assert s.end_t == pytest.approx(T_STOP, abs=0.1)
    assert s.settled_t == pytest.approx(
        T_STOP + 1.5, abs=0.2
    )  # still for the settle time, a quiet moment after
    assert s.first_contact is not None and s.first_contact.identity == 4
    assert s.balls_before == s.balls_after == 3 and not s.potted and not s.scratch
    assert s.cue_end == pytest.approx((50 + 200 * (T_HIT - T_STROKE), 48), abs=0.5)


def test_no_shot_is_reported_while_it_is_still_going_on():
    st = Stage().run(0, T_STOP - 0.2)
    assert st.shots == [] and st.seg.in_shot and st.seg.shot_start == pytest.approx(T_STROKE, abs=0.1)


def test_a_ghost_that_darts_off_while_the_cue_ball_stays_put_is_not_a_stroke():
    def ghost(t):  # born at the cue stick's tip, at rest for a second, then dashes away at 150 cm/s
        if t < 0.3:
            return []
        if t < 2.0:
            return [ball(9, 63, 47)]
        if t < 2.6:
            return [ball(9, 63 + 150 * (t - 2.0), 47, 150, 0, rest=False)]
        return [ball(9, 153, 47)]

    st = Stage(table_fn=lambda t: still_table(t, ghost), quiet=lambda t: False).run(0, 6)
    assert st.shots == [] and not st.seg.in_shot


def test_a_ball_brushed_by_a_hand_is_not_a_stroke():
    def brushed(t):
        if t < 1.0:
            return [ball(1, 50, 48, ident=0), ball(2, 100, 48, ident=4)]
        if t < 1.6:  # the 4 creeps along at 35 cm/s for 0.6 s: a brush
            return [ball(1, 50, 48, ident=0), ball(2, 100 + 35 * (t - 1.0), 48, 35, 0, rest=False, ident=4)]
        return [ball(1, 50, 48, ident=0), ball(2, 121, 48, ident=4)]

    st = Stage(table_fn=brushed, quiet=lambda t: False).run(0, 5)
    assert st.shots == []


def test_when_no_cue_ball_is_recognised_the_first_ball_to_move_is_taken_for_it():
    st = Stage(table_fn=lambda t: table_at(t, cue_identity=None)).run(0, 8)
    assert len(st.shots) == 1
    s = st.shots[0]
    assert sum(rb.identity == 0 for rb in s.before) == 1  # the record has exactly one cue ball in it
    assert any("no ball was recognised as the cue ball" in n for n in s.notes)


def test_a_recognised_cue_ball_that_stays_at_rest_blocks_a_stroke_by_any_other_ball():
    def other_moves(t):
        if t < 2.0:
            return still_table(t)
        return [
            ball(1, 50, 48, ident=0),
            ball(2, 100 + 200 * (t - 2.0), 48, 200, 0, rest=False, ident=4),
            ball(3, 150, 20, ident=5),
        ]

    st = Stage(table_fn=other_moves, quiet=lambda t: t < 1.8).run(0, 3.0)
    assert st.shots == [] and not st.seg.in_shot


def test_without_a_quiet_moment_after_the_shot_it_gives_up_waiting_and_says_so():
    st = Stage(quiet=lambda t: t < T_STROKE - 0.2).run(0, 12)  # the table never goes quiet again
    assert len(st.shots) == 1
    s = st.shots[0]
    assert s.settled_t == pytest.approx(T_STOP + 1.5 + 4.0, abs=0.3)
    assert any("no quiet moment after the shot" in n for n in s.notes)
    assert s.balls_after == 3  # the tracked balls at the end


def test_a_shot_still_going_when_the_recording_ends_is_finished_with_a_note():
    st = Stage().run(0, T_HIT + 0.1)
    assert st.shots == [] and st.seg.in_shot
    done = st.seg.flush()
    assert len(done) == 1 and any("recording ended" in n for n in done[0].notes)
    assert not st.seg.in_shot and st.seg.flush() == []


def test_a_shot_that_never_settles_is_cut_off_after_the_maximum():
    def forever(t):
        if t < 1.0:
            return [ball(1, 50, 48, ident=0)]
        return [ball(1, 50 + 90 * (t - 1.0), 48, 90, 0, rest=False, ident=0)]

    st = Stage(table_fn=forever, quiet=lambda t: t < 1.0, max_shot_s=5.0).run(0, 9)
    assert len(st.shots) == 1 and any("never settled" in n for n in st.shots[0].notes)


def test_a_pocket_exit_during_the_shot_reaches_the_record():
    def potting(t):
        out = table_at(t)
        return [
            b for b in out if not (b.track_id == 2 and t >= T_HIT + 0.2)
        ]  # the 4 vanishes 0.2 s after the hit

    exit_t = T_HIT + 0.35
    pocket_exit = ended(2, exit_t, 2, 4, [(100, 48), (140, 20), (192, 1)], seen=exit_t - 0.15)
    st = Stage(table_fn=potting, quiet=lambda t: t < T_STROKE - 0.2 or t > T_STOP + 1.0).run(
        0, 8, exits=[pocket_exit]
    )
    s = st.shots[0]
    assert [(p.identity, p.pocket) for p in s.potted] == [(4, 2)]
    assert s.balls_before == 3 and s.balls_after == 2


def test_a_second_shot_with_no_quiet_moment_between_them_starts_from_what_the_first_left():
    """The arm hovers, so the table is never quiet; the table before shot 2 is the table shot 1 left behind."""
    t2 = T_STOP + 6.0
    cx = 50 + 200 * (T_HIT - T_STROKE)  # where the first shot left the cue ball

    def two_strokes(t):
        out = table_at(t)
        if t >= t2:  # the second stroke: the cue ball sets off for the 5 at 200 cm/s for 0.3 s, then stops
            dt = min(t - t2, 0.3)
            moving = t - t2 < 0.3
            out[0] = ball(
                1,
                cx + 178 * dt,
                48 - 90 * dt,
                178 if moving else 0,
                -90 if moving else 0,
                rest=not moving,
                ident=0,
            )
        return out

    st = Stage(table_fn=two_strokes, quiet=lambda t: t < T_STROKE - 0.2).run(0, T_STOP + 13)
    assert len(st.shots) == 2
    assert any("no quiet moment since the last shot" in n for n in st.shots[1].notes)
    assert st.shots[1].start_t == pytest.approx(t2, abs=0.15)
    # the table it started from is what shot 1 left: the 4 is where it rolled to, not where it began
    four = next(rb for rb in st.shots[1].before if rb.identity == 4)
    assert (four.x, four.y) == pytest.approx((150.0, 48.0), abs=0.5)


def test_a_pocket_exit_from_a_track_that_was_only_just_born_is_not_trusted():
    """A track younger than a second is as likely the stick or an arm as a ball: its pocket exit is ignored. (The 4
    still vanished and its number is firm, so it is a pot, but with no pocket.)"""
    exit_t = T_HIT + 0.35
    fresh = ended(2, exit_t, 2, 4, [(100, 48), (140, 20), (192, 1)], seen=exit_t - 0.15)
    fresh.history[:, 0] += 1.2  # the track began only 0.3 s before it ended
    st = Stage(
        table_fn=lambda t: [b for b in table_at(t) if not (b.track_id == 2 and t >= T_HIT + 0.2)],
        quiet=lambda t: t < T_STROKE - 0.2 or t > T_STOP + 1.0,
    ).run(0, 8, exits=[fresh])
    s = st.shots[0]
    assert [(p.identity, p.pocket, p.seen_exit) for p in s.potted] == [(4, None, False)]
