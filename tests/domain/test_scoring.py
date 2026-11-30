"""The shot score: the old arithmetic exactly, and the three judgements measured from geometry on hand-built shots
(7 ft table: 193 x 96.5 cm, pockets at the corners and the middle of the long sides)."""

from __future__ import annotations

import pytest

from loopool.domain.rules.engine import GameSession, apply_shot, cast_vote, new_game
from loopool.domain.rules.types import RuleOptions, ShotInput
from loopool.domain.scoring import (
    ScoreContext,
    ShotGeometry,
    cap_for_foul,
    compute_score,
    grade_of,
    measure_cue_ball_outcome,
    measure_difficulty,
    measure_miss_quality,
    next_targets,
    score_shot,
)
from loopool.vision.geometry import TableSpec

TABLE = TableSpec.from_preset("7ft")
R = TABLE.ball_radius
TR, TM, BM = 2, 1, 4  # pocket indices: top-right, top-middle, bottom-middle


def geo(**kw) -> ShotGeometry:
    base = dict(
        table=TABLE, cue_start=(140.0, 46.0), cue_end=(150.0, 30.0),
        before=[(0, 140.0, 46.0), (4, 170.0, 20.0)], after=[(0, 150.0, 30.0)],
        target=(4, 170.0, 20.0), contact_t=1.0, potted=[(4, TR, 1.4)], cushions=[], target_path=None, confidence=0.9,
    )  # fmt: skip
    base.update(kw)
    return ShotGeometry(**base)


# ------------------------------------------------------------------ the arithmetic (unchanged from the old scoreShot)
@pytest.mark.parametrize(
    ("difficulty", "miss", "cue", "potted", "foul", "total", "grade"),
    [
        ("hard", "potted", "good_position", True, False, 100, "Excellent"),  # 55 + 25 + 20
        ("easy", "potted", "good_position", True, False, 80, "Good"),  # 55 + 25 + 0
        ("medium", "potted", "ok_position", True, False, 80, "Good"),  # 55 + 15 + 10
        ("easy", "potted", "bad_position", True, False, 60, "Okay"),
        ("hard", "close", "good_position", False, False, 60, "Okay"),  # 25 + 25 + half of 20
        ("medium", "medium", "ok_position", False, False, 32, "Needs work"),  # 12 + 15 + half of 10
        ("hard", "far", "bad_position", False, False, 15, "Needs work"),  # 0 + 5 + 10
        ("easy", "far", "scratch", False, False, 0, "Needs work"),
        ("hard", "potted", "good_position", True, True, 10, "Needs work"),  # a foul caps it at 10
        ("easy", "far", "scratch", False, True, 0, "Needs work"),
    ],
)
def test_the_score_adds_up_the_way_the_old_one_did(difficulty, miss, cue, potted, foul, total, grade):
    s = compute_score(difficulty, miss, cue, potted, foul, 0.9)
    assert (s.score, s.grade) == (total, grade)
    f = s.fields()
    assert f["breakdown"]["foul"] is foul and f["score"] == total


def test_the_grade_boundaries_are_85_70_and_50():
    assert [grade_of(x) for x in (100, 85, 84, 70, 69, 50, 49, 0)] == [
        "Excellent", "Excellent", "Good", "Good", "Okay", "Okay", "Needs work", "Needs work",
    ]  # fmt: skip


def test_the_score_says_when_it_is_not_sure_of_itself():
    assert compute_score("easy", "potted", "ok_position", True, False, 0.59).fields()["needsReview"] is True
    assert compute_score("easy", "potted", "ok_position", True, False, 0.6).fields()["needsReview"] is False
    assert compute_score("easy", "potted", "ok_position", True, False, 1.7).confidence == 1.0  # clamped


# ------------------------------------------------------------------ difficulty
def test_a_short_straight_pot_is_easy():
    # ball 30 cm from the top-right pocket, cue ball right behind it on the same line
    assert measure_difficulty(geo()) == "easy"


def test_a_pot_from_more_than_half_the_table_away_is_hard():
    far = geo(target=(4, 30.0, 48.0), before=[(0, 10.0, 48.0), (4, 30.0, 48.0)], cue_start=(10.0, 48.0))
    assert measure_difficulty(far) == "hard"  # 170 cm to the top-right pocket, which is the one it went in


def test_a_thin_cut_is_hard():
    # the ball is 50 cm from the top-left pocket (not far), but the cue ball comes from straight below it:
    # a 53 degree cut into the pocket
    cut = geo(
        target=(4, 40.0, 30.0), cue_start=(40.0, 80.0), before=[(0, 40.0, 80.0), (4, 40.0, 30.0)],
        potted=[(4, 0, 1.4)],
    )  # fmt: skip
    assert measure_difficulty(cut) == "hard"
    straighter = geo(
        target=(4, 40.0, 30.0), cue_start=(70.0, 55.0), before=[(0, 70.0, 55.0), (4, 40.0, 30.0)],
        potted=[(4, 0, 1.4)],
    )  # fmt: skip
    assert measure_difficulty(straighter) == "medium"  # the same ball from nearly in line: no longer hard


def test_a_kick_or_a_bank_is_hard_and_a_cushion_after_the_pot_does_not_count():
    assert (
        measure_difficulty(geo(cushions=[(0.5, "top", "cue")])) == "hard"
    )  # the cue ball hit a cushion first: a kick
    assert (
        measure_difficulty(geo(cushions=[(1.2, "top", "ball")])) == "hard"
    )  # between the contact and the pot: a bank
    assert measure_difficulty(geo(cushions=[(2.5, "top", "ball")])) == "easy"  # after the pot: irrelevant


def test_a_cue_ball_that_must_pass_close_to_another_ball_is_hard():
    blocked = geo(before=[(0, 140.0, 46.0), (4, 170.0, 20.0), (9, 155.0, 33.0)])  # the 9 sits on the line
    assert measure_difficulty(blocked) == "hard"
    behind_the_cue = geo(
        before=[(0, 140.0, 46.0), (4, 170.0, 20.0), (9, 130.0, 55.0)]
    )  # behind it: not in the way
    assert measure_difficulty(behind_the_cue) == "easy"


def test_a_combination_is_hard_and_nothing_hit_is_easy():
    assert measure_difficulty(geo(combination=True)) == "hard"
    assert measure_difficulty(geo(target=None, potted=[])) == "easy"


def test_everything_in_between_is_medium():
    # 45 cm to the pocket (over a quarter of the table), straight
    mid = geo(
        target=(4, 125.0, 50.0),
        cue_start=(95.0, 50.0),
        before=[(0, 95.0, 50.0), (4, 125.0, 50.0)],
        potted=[(4, 5, 1.4)],
    )
    assert measure_difficulty(mid) == "medium"


# ------------------------------------------------------------------ how close a miss was
def missed(path=None, end=(100.0, 40.0), **kw):
    return geo(
        potted=[], after=[(0, 150.0, 30.0), (4, *end)], target=(4, 100.0, 48.0), target_path=path, **kw
    )


def test_a_potted_target_is_potted():
    assert measure_miss_quality(geo()) == "potted"


def test_a_miss_is_close_medium_or_far_by_how_near_the_ball_came_to_its_pocket():
    heading_for_tm = [
        (1.0, 100.0, 48.0),
        (1.3, 98.0, 20.0),
        (1.6, 97.0, 10.0),
    ]  # the top-middle pocket is at (96.5, 0)
    assert measure_miss_quality(missed(heading_for_tm, end=(97.0, 10.0))) == "close"  # 10 cm short
    assert (
        measure_miss_quality(missed([(1.0, 100.0, 48.0), (1.3, 99.0, 30.0)], end=(98.0, 30.0))) == "medium"
    )  # 30 cm
    assert (
        measure_miss_quality(missed([(1.0, 100.0, 48.0), (1.2, 100.0, 46.0)], end=(100.0, 46.0))) == "far"
    )  # barely moved
    assert measure_miss_quality(geo(target=None, potted=[])) == "far"


# ------------------------------------------------------------------ where the cue ball stopped
def cue_at(x, y, nxt, others=()):
    """The cue ball at (x, y), a ball `nxt` (number, x, y) it could play next, plus other balls."""
    return geo(cue_end=(x, y), after=[(0, x, y), nxt, *others])


NEXT = ScoreContext(next_targets=(5,))


def test_a_cue_ball_close_to_a_ball_with_a_clear_straight_pot_is_good_position():
    # the 5 sits 25 cm from the top-right pocket; the cue ball is behind it on the line
    assert measure_cue_ball_outcome(cue_at(140.0, 46.0, (5, 170.0, 20.0)), NEXT) == "good_position"


def test_a_cue_ball_pressed_against_a_cushion_is_bad_position():
    assert measure_cue_ball_outcome(cue_at(80.0, R + 0.5, (5, 120.0, 60.0)), NEXT) == "bad_position"


def test_a_cue_ball_snookered_behind_another_ball_or_far_from_everything_is_bad_position():
    blocked = cue_at(60.0, 48.0, (5, 100.0, 48.0), others=[(9, 80.0, 48.0)])  # the 9 is in the way
    assert measure_cue_ball_outcome(blocked, NEXT) == "bad_position"
    far = cue_at(10.0, 20.0, (5, 185.0, 80.0))  # 200+ cm away
    assert measure_cue_ball_outcome(far, NEXT) == "bad_position"


def test_a_cue_ball_in_between_is_ok_position():
    # a clear ball 60 cm away: more than a quarter of the table (not good), less than half (not bad)
    assert measure_cue_ball_outcome(cue_at(40.0, 48.0, (5, 100.0, 48.0)), NEXT) == "ok_position"


def test_a_scratch_is_a_scratch_and_a_missing_cue_ball_with_no_scratch_is_just_ok():
    assert measure_cue_ball_outcome(geo(cue_end=None), ScoreContext((5,), scratch=True)) == "scratch"
    assert measure_cue_ball_outcome(geo(cue_end=None), NEXT) == "ok_position"


def test_there_being_nothing_left_to_play_is_ok_position():
    assert measure_cue_ball_outcome(cue_at(100.0, 48.0, (5, 100.0, 20.0)), ScoreContext(())) == "ok_position"


# ------------------------------------------------------------------ which balls could be played next
def test_the_next_balls_follow_the_game_type_and_the_groups():
    g = new_game("8-ball", "Sam", "Lee", game_id="g", now=0)
    assert set(next_targets(g, "champ")) == set(range(1, 16)) - {8}  # an open table: anything but the 8
    g.groups = {"champ": "solids", "challenger": "stripes"}
    g.on_table = [3, 9, 8, 12]
    assert next_targets(g, "champ") == (3,) and next_targets(g, "challenger") == (9, 12)
    g.on_table = [8, 12]
    assert next_targets(g, "champ") == (8,)  # the group is cleared: the 8
    nine = new_game("9-ball", "Sam", "Lee", game_id="g", now=0)
    nine.on_table = [4, 6, 9]
    assert next_targets(nine, "champ") == (4,)


# ------------------------------------------------------------------ in the engine
def scored_shot(foul=False, **kw):
    g = new_game("8-ball", "Sam", "Lee", game_id="g", now=0)
    g.break_pending = False
    g.turn = "champ"
    g.groups = {"champ": "solids", "challenger": "stripes"}
    g.on_table = [4, 5, 9, 8]
    ev = ShotInput(potted=[4], first_contact=4 if not foul else 9, cue_ball_potted=foul, geometry=geo(), **kw)
    return apply_shot(g, ev, 1, RuleOptions())


def test_the_engine_puts_the_score_on_the_shot_and_a_foul_caps_it():
    clean = scored_shot().shot.to_public()
    assert (
        clean["score"]
        == clean["breakdown"]["pot"] + clean["breakdown"]["cue_ball"] + clean["breakdown"]["difficulty_bonus"]
    )
    assert clean["breakdown"]["foul"] is False and clean["grade"] in (
        "Excellent",
        "Good",
        "Okay",
        "Needs work",
    )
    fouled = scored_shot(foul=True).shot.to_public()
    assert fouled["breakdown"]["foul"] is True and fouled["score"] <= 10


def test_a_possible_foul_that_is_upheld_caps_the_score_afterwards_and_one_that_is_cleared_does_not():
    g = new_game("8-ball", "Sam", "Lee", game_id="g", now=0)
    g.break_pending = False
    g.turn = "champ"
    g.groups = {"champ": "solids", "challenger": "stripes"}
    g.on_table = [4, 5, 9, 8]
    unsure = ShotInput(potted=[4], first_contact=9, confidence={"firstContact": 0.5}, geometry=geo())
    res = apply_shot(g, unsure, 1, RuleOptions())
    assert res.game.status == "review"
    before = res.shot.measured["score"]
    assert before > 10 and res.shot.measured["breakdown"]["foul"] is False
    upheld = cast_vote(
        cast_vote(res.game, "champ", "accept", "Sam", 2).game, "challenger", "accept", "Lee", 2
    ).game
    assert upheld.shots[-1].measured["score"] == 10 and upheld.shots[-1].measured["breakdown"]["foul"] is True
    cleared = cast_vote(
        cast_vote(res.game, "champ", "dispute", "Sam", 2).game, "challenger", "dispute", "Lee", 2
    ).game
    assert cleared.shots[-1].measured["score"] == before


def test_a_shot_with_no_geometry_gets_no_score_and_capping_it_is_harmless():
    g = new_game("8-ball", "Sam", "Lee", game_id="g", now=0)
    res = GameSession(g).shot(ShotInput(potted=[], first_contact=1), 1)
    assert "score" not in res.shot.to_public()
    cap_for_foul(res.shot)  # nothing to cap
    assert "score" not in res.shot.to_public()


def test_the_scorer_is_deterministic():
    a = score_shot(geo(), ScoreContext((5,)), False)
    assert a == score_shot(geo(), ScoreContext((5,)), False)
