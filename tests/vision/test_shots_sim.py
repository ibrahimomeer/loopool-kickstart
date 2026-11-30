"""Shot logic end to end on the billiards simulator: exact ground truth, then the tracker and the shot segmenter
on the detections a camera would produce. Each scenario is a real kind of shot."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from loopool.vision.detector import Detection
from loopool.vision.shots import ShotPipeline
from loopool.vision.tracker import GatedTracker

from ..billiards import TABLE, Sim, SimBall, emit

R = TABLE.ball_radius


def play(
    balls, launches, seconds=12.0, *, aims=(), friction=40.0, restitution=0.8, seed=5, extra=None, **emit_kw
):
    """Run a scripted game: balls at rest, struck at the given (time, ident, vx, vy). `aims` are (time, ident,
    target_ident, speed): at that time the ball is sent straight at the target wherever both are by then.
    Returns (pipeline, sim)."""
    sim = Sim(balls, friction=friction, cushion_restitution=restitution)
    pipe = ShotPipeline(GatedTracker(TABLE))
    rng = np.random.default_rng(seed)
    pending = sorted(
        [(t, i, vx, vy) for t, i, vx, vy in launches] + [(t, i, "aim", (tg, sp)) for t, i, tg, sp in aims],
        key=lambda x: x[0],
    )
    for t in sim.run(seconds):
        while pending and t >= pending[0][0]:
            _, ident, vx, vy = pending.pop(0)
            b = next(b for b in sim.balls if b.ident == ident)
            if vx == "aim":
                target = next(o for o in sim.balls if o.ident == vy[0])
                b.vx, b.vy = toward((b.x, b.y), (target.x, target.y), vy[1])
            else:
                b.vx, b.vy = vx, vy
        dets = emit(sim, rng, **emit_kw)
        if extra:
            dets += extra(t)
        pipe.update(t, dets)
    pipe.flush()
    return pipe, sim


def toward(src, dst, speed):
    d = math.hypot(dst[0] - src[0], dst[1] - src[1])
    return speed * (dst[0] - src[0]) / d, speed * (dst[1] - src[1]) / d


def behind(target, aim_at, distance):
    """A point `distance` cm behind `target`, on the line from `aim_at` through `target`."""
    d = math.hypot(target[0] - aim_at[0], target[1] - aim_at[1])
    ux, uy = (target[0] - aim_at[0]) / d, (target[1] - aim_at[1]) / d
    return target[0] + ux * distance, target[1] + uy * distance


# a scattering of bystanders that nothing touches
BYSTANDERS = [SimBall(2, 40, 20), SimBall(3, 70, 80), SimBall(4, 120, 85), SimBall(5, 30, 60)]


def straight_pot_setup():
    pocket = (TABLE.length, 0.0)  # top-right
    obj = (140.0, 30.0)
    cue = behind(obj, pocket, 26.0)
    return pocket, obj, cue


def test_a_straight_pot_is_found_with_ball_pocket_first_contact_and_speed():
    pocket, obj, cue = straight_pot_setup()
    balls = [SimBall(0, *cue), SimBall(1, *obj), *BYSTANDERS]
    pipe, sim = play(balls, [(4.0, 0, *toward(cue, obj, 260.0))])
    assert len(pipe.shots) == 1
    s = pipe.shots[0]
    assert s.start_t == pytest.approx(4.0, abs=0.3)
    assert [p.identity for p in s.potted] == [1]
    assert s.potted[0].pocket == 2 and s.potted[0].seen_exit
    assert s.potted[0].t == pytest.approx(next(b.potted_at for b in sim.balls if b.ident == 1), abs=0.15)
    assert not s.scratch and not s.no_contact
    assert s.first_contact is not None and s.first_contact.identity == 1
    assert s.first_contact.confidence > 0.8
    assert s.balls_before == 6 and s.balls_after == 5
    assert s.cue_launch_speed == pytest.approx(260, rel=0.25)
    # the cue ball stopped near where it hit (a stun shot): the record says where
    assert s.cue_end is not None and math.hypot(s.cue_end[0] - obj[0], s.cue_end[1] - obj[1]) < 12


def test_a_scratch_is_found_when_the_cue_ball_goes_in_a_pocket():
    cue = (150.0, 50.0)
    pocket = (TABLE.length, TABLE.width)  # bottom-right
    balls = [SimBall(0, *cue), *BYSTANDERS]
    pipe, _ = play(balls, [(4.0, 0, *toward(cue, pocket, 230.0))])
    assert len(pipe.shots) == 1
    s = pipe.shots[0]
    assert s.scratch and s.no_contact and s.first_contact is None
    assert s.cue_end is None
    assert s.potted and s.potted[0].identity == 0 and s.potted[0].pocket == 5
    assert s.balls_after == s.balls_before - 1
    assert s.no_rail is None  # without a first contact the no-rail rule does not apply


def test_a_soft_hit_that_reaches_no_cushion_and_pots_nothing_is_a_no_rail_shot():
    cue, obj = (50.0, 48.0), (80.0, 48.0)
    balls = [SimBall(0, *cue), SimBall(1, *obj), *BYSTANDERS[:2]]
    pipe, sim = play(balls, [(4.0, 0, 95.0, 0.0)], seconds=10)
    assert len(pipe.shots) == 1
    s = pipe.shots[0]
    assert s.first_contact is not None and s.first_contact.identity == 1
    assert not s.potted and not s.scratch
    assert s.cushions == []
    assert s.no_rail is True
    # sanity on the simulation itself: nothing really touched a cushion
    assert all(R + 1 < b.x < TABLE.length - R - 1 and R + 1 < b.y < TABLE.width - R - 1 for b in sim.balls)


def test_a_hit_that_sends_a_ball_to_a_cushion_is_not_a_no_rail_shot():
    cue, obj = (60.0, 48.0), (100.0, 48.0)
    balls = [SimBall(0, *cue), SimBall(1, *obj), *BYSTANDERS[:2]]
    pipe, _ = play(balls, [(4.0, 0, 330.0, 0.0)], seconds=10)
    s = pipe.shots[0]
    assert s.no_rail is False
    assert any(c.rail == "right" for c in s.cushions)
    # after the first contact nobody can say which ball bounced (a stop shot lets the cue's track ride on with
    # the struck ball), so those hits are labelled plainly "ball"
    assert all(c.ball == "ball" for c in s.cushions if c.t > s.first_contact.t)


def test_a_kick_shot_records_the_cue_balls_cushion_before_the_first_contact():
    """The cue ball goes to the top cushion first and bounces down to the object ball (mirror-image aim, perfectly
    elastic cushions so that the geometry is exact)."""
    cue, obj = (30.0, 80.0), (110.0, 80.0)
    mirror = (obj[0], 2 * R - obj[1])  # the object ball reflected in the top cushion
    balls = [SimBall(0, *cue), SimBall(1, *obj), SimBall(2, 150, 30)]
    pipe, _ = play(balls, [(4.0, 0, *toward(cue, mirror, 300.0))], seconds=10, restitution=1.0)
    s = pipe.shots[0]
    assert s.first_contact is not None and s.first_contact.identity == 1
    cue_rails = [c for c in s.cushions if c.ball == "cue"]
    assert cue_rails and cue_rails[0].rail == "top"
    assert cue_rails[0].t < s.first_contact.t
    assert cue_rails[0].x == pytest.approx(70.0, abs=6.0)  # where the mirror image says it bounces
    assert s.cue_path_complete


def test_a_bank_shot_records_the_cushion_the_ball_bounced_off_before_it_went_in():
    """The 1 is banked off the top cushion into the bottom-right pocket (perfectly elastic cushions, mirror aim)."""
    obj = (120.0, 70.0)
    mouth = (TABLE.length - 4.0, TABLE.width - 3.5)  # a point inside the bottom-right pocket's capture circle
    mirror = (mouth[0], 2 * R - mouth[1])  # reflected in the top cushion
    cue = behind(obj, mirror, 25.0)
    balls = [SimBall(0, *cue), SimBall(1, *obj), SimBall(2, 40, 30), SimBall(3, 60, 80)]
    pipe, _ = play(balls, [(4.0, 0, *toward(cue, obj, 300.0))], seconds=11, restitution=1.0)
    s = pipe.shots[0]
    assert s.first_contact.identity == 1
    assert [(p.identity, p.pocket) for p in s.potted] == [(1, 5)]
    top = [c for c in s.cushions if c.rail == "top"]
    assert top and top[0].t < s.potted[0].t
    assert s.no_rail is False


def test_a_thin_cut_is_still_the_first_contact_and_the_cue_ball_carries_on():
    obj = (100.0, 48.0)
    offset = 2 * R * math.sin(math.radians(70))  # a 70 degree cut: the ball is just clipped
    cue = (50.0, 48.0 - offset)
    balls = [SimBall(0, *cue), SimBall(1, *obj), SimBall(2, 40, 85), SimBall(3, 150, 15)]
    pipe, _ = play(balls, [(4.0, 0, 250.0, 0.0)], seconds=11)
    s = pipe.shots[0]
    assert s.first_contact is not None and s.first_contact.identity == 1
    assert not s.potted and not s.scratch
    assert (
        max(x for _, x, _ in s.cue_path) > obj[0] + 30
    )  # the cue ball kept going well past the ball it clipped


def test_a_combination_names_the_ball_hit_first_and_the_ball_potted():
    pocket = (TABLE.length, TABLE.width)  # bottom-right
    ball_b = (150.0, 70.0)  # the one that goes in
    ball_a = behind(ball_b, pocket, 12.0)  # touching-ish, in line with the pocket
    cue = behind(ball_a, ball_b, 30.0)
    balls = [
        SimBall(0, *cue),
        SimBall(5, *ball_a),
        SimBall(6, *ball_b),
        SimBall(2, 40, 20),
        SimBall(3, 60, 80),
    ]
    pipe, _ = play(balls, [(4.0, 0, *toward(cue, ball_a, 300.0))])
    assert len(pipe.shots) == 1
    s = pipe.shots[0]
    assert s.first_contact is not None and s.first_contact.identity == 5
    assert [p.identity for p in s.potted] == [6] and s.potted[0].pocket == 5


def test_a_stroke_that_hits_nothing_is_a_no_contact_shot():
    cue = (60.0, 48.0)
    balls = [SimBall(0, *cue), SimBall(1, 150, 15), SimBall(2, 150, 85)]
    pipe, _ = play(balls, [(4.0, 0, 200.0, 0.0)], seconds=10)
    s = pipe.shots[0]
    assert s.no_contact and s.first_contact is None and not s.potted
    assert s.no_rail is None
    assert any(c.rail == "right" for c in s.cushions)  # the cue ball ran into the far cushion


def test_two_shots_in_a_row_each_get_their_own_record_and_the_table_carries_over():
    pocket, obj, cue = straight_pot_setup()
    balls = [SimBall(0, *cue), SimBall(1, *obj), SimBall(9, 40, 80), SimBall(2, 100, 20), SimBall(3, 100, 60)]
    pipe, _ = play(balls, [(4.0, 0, *toward(cue, obj, 260.0))], aims=[(14.0, 0, 9, 170.0)], seconds=22.0)
    assert len(pipe.shots) == 2
    first, second = pipe.shots
    assert [p.identity for p in first.potted] == [1]
    assert first.balls_before == 5 and first.balls_after == 4
    # the second shot starts from the table the first one left: the 1 is gone, nothing else changed
    assert second.balls_before == 4 and second.balls_after == 4
    assert 1 not in {rb.identity for rb in second.before}
    assert second.first_contact is not None and second.first_contact.identity == 9
    assert not second.potted
    assert second.start_t > first.settled_t


def ghost_beside_cue(cue, t_from, t_to):
    """A fake sharp 'ball' next to the cue ball, as the stick tip makes while the player aims, gone at the stroke."""
    gx, gy = cue[0] + 13.0, cue[1] - 2.0

    def extra(t):
        if t_from <= t < t_to:
            return [Detection(0, 0, 25, gx, gy, 0.9, "ball", 1, None, "blob")]
        return []

    return extra


def test_a_ghost_beside_the_cue_ball_is_neither_a_pot_nor_a_shot():
    pocket, obj, cue = straight_pot_setup()
    balls = [SimBall(0, *cue), SimBall(1, *obj), *BYSTANDERS]
    pipe, _ = play(balls, [(5.0, 0, *toward(cue, obj, 260.0))], extra=ghost_beside_cue(cue, 1.5, 4.9))
    assert len(pipe.shots) == 1, "the ghost must not start a shot of its own"
    s = pipe.shots[0]
    assert [p.identity for p in s.potted] == [1], f"only the real pot: {s.potted}"
    assert s.first_contact.identity == 1


def test_a_hand_nudging_a_ball_is_not_a_shot():
    balls = [SimBall(0, 60, 48), SimBall(1, 120, 48), *BYSTANDERS[:2]]
    pipe, _ = play(balls, [(4.0, 1, 35.0, 0.0)], seconds=9)  # 35 cm/s: a brush, not a stroke
    assert pipe.shots == []


def test_a_pot_is_still_found_when_an_arm_hides_the_ball_on_its_way_to_the_pocket():
    pocket, obj, cue = straight_pot_setup()
    balls = [SimBall(0, *cue), SimBall(1, *obj), *BYSTANDERS]
    pipe, _ = play(
        balls, [(4.0, 0, *toward(cue, obj, 260.0))], hidden=lambda b, t: b.ident == 1 and 4.15 < t < 4.25
    )
    s = pipe.shots[0]
    assert [p.identity for p in s.potted] == [1]


def test_a_shot_record_is_plain_json_and_maps_to_the_old_event_form():
    pocket, obj, cue = straight_pot_setup()
    balls = [SimBall(0, *cue), SimBall(1, *obj), *BYSTANDERS]
    pipe, _ = play(balls, [(4.0, 0, *toward(cue, obj, 260.0))])
    s = pipe.shots[0]
    text = json.dumps(s.to_dict())  # no NaN, no numpy, no objects
    assert "NaN" not in text
    ev = s.to_event_form(TABLE)
    assert ev["potted"] == [1] and ev["firstContact"] == 1 and ev["cueBallPotted"] is False
    assert ev["pockets"] == {"1": 2}
    assert set(ev["positions"]) == {"cue", "2", "3", "4", "5"}
    ux, uy = ev["positions"]["2"]
    assert (ux, uy) == pytest.approx(TABLE.to_ui(40, 20), abs=2.0)  # UI units are 1000 x 500
    assert ev["cuePath"] and all(0 <= x <= 1000 and 0 <= y <= 500 for x, y in ev["cuePath"])


def test_the_pipeline_is_deterministic():
    pocket, obj, cue = straight_pot_setup()
    balls = lambda: [SimBall(0, *cue), SimBall(1, *obj), *[SimBall(b.ident, b.x, b.y) for b in BYSTANDERS]]  # noqa: E731
    a, _ = play(balls(), [(4.0, 0, *toward(cue, obj, 260.0))])
    b, _ = play(balls(), [(4.0, 0, *toward(cue, obj, 260.0))])
    assert json.dumps(a.shots[0].to_dict()) == json.dumps(b.shots[0].to_dict())
