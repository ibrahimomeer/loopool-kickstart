"""ShotRecord as data: JSON, the old UI's event form, the scorer and the debug overlay."""

from __future__ import annotations

import json

import numpy as np
import pytest

from loopool.vision.debug_view import TopDownView, draw_shot_overlay
from loopool.vision.evaluate_shots import describe, score_shots
from loopool.vision.shotrecord import CushionHit, FirstContact, Pot, RestBall, ShotRecord, SpinEstimate

from ..synth import CAL

TABLE = CAL.table


def record(**over) -> ShotRecord:
    base = dict(
        shot_id=1, start_t=10.0, end_t=12.0, settled_t=13.5, cue_track=1, cue_start=(50.0, 48.0), cue_end=(150.0, 48.0),
        cue_path=[(10.0, 50.0, 48.0), (10.5, 100.0, 48.0), (11.0, 150.0, 48.0)], cue_path_complete=True,
        cue_launch_speed=200.0, cue_speed_source="distance/time",
        first_contact=FirstContact(10.4, 4, 100.0, 48.0, 1.0, 0.9), no_contact=False,
        potted=[Pot(4, 2, 11.0, 0.9, True)], scratch=False,
        cushions=[CushionHit(11.2, "right", "ball", None, 190.0, 40.0, 80.0)], no_rail=False, spin=SpinEstimate(),
        before=[RestBall(0, 50.0, 48.0, 1, 0.9), RestBall(4, 100.0, 48.0, 2, 0.9), RestBall(5, 150.0, 20.0, 3, 0.9)],
        after=[RestBall(0, 150.0, 48.0, 1, 0.9), RestBall(5, 150.0, 20.0, 3, 0.9), RestBall(None, 30.0, 30.0, 9, 0.0)],
        balls_before=3, balls_after=3, confidence=0.9, clip=(8.5, 13.5),
    )  # fmt: skip
    base.update(over)
    return ShotRecord(**base)


def test_a_record_is_plain_json_with_rounded_numbers_and_survives_a_round_trip():
    text = json.dumps(record(cue_launch_speed=199.99999).to_dict())
    d = json.loads(text)
    assert d["cue_launch_speed"] == 200.0 and d["first_contact"]["identity"] == 4
    assert d["potted"] == [{"identity": 4, "pocket": 2, "t": 11.0, "confidence": 0.9, "seen_exit": True}]
    assert d["spin"]["label"] == "unknown" and d["spin"]["side"] is None


def test_the_event_form_has_the_old_engines_fields_in_ui_units():
    ev = record().to_event_form(TABLE)
    assert ev["potted"] == [4] and ev["firstContact"] == 4 and ev["cueBallPotted"] is False
    assert ev["pockets"] == {"4": 2} and ev["confidence"] == {"firstContact": 0.9}
    # a ball at the table's centre is at the centre of the UI's 1000 x 500 canvas
    centre = record(after=[RestBall(5, TABLE.length / 2, TABLE.width / 2, 3, 0.9)]).to_event_form(TABLE)
    assert centre["positions"] == {"5": [500.0, 250.0]}
    assert ev["cuePath"][-1] == pytest.approx(list(TABLE.to_ui(150, 48)), abs=0.1)


def test_the_event_form_names_the_cue_ball_cue_and_leaves_out_balls_with_no_number():
    ev = record().to_event_form(TABLE)
    assert set(ev["positions"]) == {"cue", "5"}  # the unnamed ball is not a key the UI could use


def test_an_unknown_first_contact_number_is_unknown_and_no_contact_is_null():
    unknown = record(first_contact=FirstContact(10.4, None, 100.0, 48.0, 1.0, 0.6)).to_event_form(TABLE)
    assert unknown["firstContact"] == "unknown"
    none = record(first_contact=None, no_contact=True).to_event_form(TABLE)
    assert none["firstContact"] is None and none["confidence"] == {"firstContact": 0.0}


def test_a_scratch_sets_cue_ball_potted_and_is_not_listed_among_the_potted_numbers():
    ev = record(potted=[Pot(0, 5, 11.0, 0.9, True), Pot(4, 2, 11.1, 0.9, True)], scratch=True).to_event_form(
        TABLE
    )
    assert ev["cueBallPotted"] is True and ev["potted"] == [4]
    assert ev["pockets"] == {"4": 2}


# ------------------------------------------------------------------ scoring against a ground-truth events file
TRUTH = {"tolerance": {"start_s": 0.5}, "shots": [{"start_s": 10.1, "first_contact": 4, "potted": [4], "pockets": {"4": 2}, "scratch": False, "balls_before": 3, "balls_after": 3}]}  # fmt: skip


def test_a_shot_that_agrees_with_the_truth_scores_fully():
    sc = score_shots([record()], TRUTH)
    assert (sc.matched, sc.potted_ok, sc.pockets_ok, sc.first_contact_ok, sc.scratch_ok, sc.counts_ok) == (
        1,
    ) * 6
    assert sc.missed == sc.extra == sc.mismatches == []


def test_missed_and_extra_shots_are_reported_and_a_wrong_pot_is_a_mismatch():
    sc = score_shots([record(start_t=40.0)], TRUTH)
    assert sc.matched == 0 and sc.missed == [10.1] and sc.extra == [40.0]
    wrong = score_shots(
        [
            record(
                potted=[Pot(5, 4, 11.0, 0.9, True)],
                first_contact=FirstContact(10.4, 5, 150.0, 20.0, 1.0, 0.9),
            )
        ],
        TRUTH,
    )
    assert wrong.potted_ok == 0 and wrong.first_contact_ok == 0 and wrong.pockets_ok == 0
    assert len(wrong.mismatches) == 3


def test_an_unnamed_pot_never_counts_as_the_right_number():
    sc = score_shots([record(potted=[Pot(None, 2, 11.0, 0.5, True)])], TRUTH)
    assert sc.potted_ok == 0


def test_describe_is_one_readable_line():
    line = describe(record())
    assert "hit 4" in line and "4->top-right" in line and "balls 3->3" in line


# ------------------------------------------------------------------ the debug overlay
def test_the_shot_overlay_draws_inside_the_shots_clip_window_and_nowhere_else():
    view = TopDownView(CAL, px_per_cm=6)
    shots = [record().to_dict()]
    base = view.canvas()
    outside = base.copy()
    draw_shot_overlay(view, outside, shots, 3.0)  # long before the shot
    assert np.array_equal(outside, base)
    early, late = base.copy(), base.copy()
    draw_shot_overlay(view, early, shots, 10.2)  # stroke under way: path and banner only
    draw_shot_overlay(view, late, shots, 13.0)  # the whole shot: first contact, cushion, pot
    assert not np.array_equal(early, base) and not np.array_equal(late, early)
    px, py = view.p(TABLE.length, 0)  # the top-right pocket: the pot ring appears only after the pot
    box = (slice(max(0, py - 80), py + 80), slice(max(0, px - 80), px + 80))
    assert not np.array_equal(late[box], early[box])


def test_an_unknown_cue_speed_is_shown_as_a_question_mark_not_as_zero():
    unknown = record(cue_launch_speed=None, cue_speed_source=None)
    assert "cue     ? cm/s" in describe(unknown)
    view = TopDownView(CAL, px_per_cm=6)
    img = view.canvas()
    draw_shot_overlay(view, img, [unknown.to_dict()], 11.0)  # must not choke on a missing speed
    assert not np.array_equal(img, view.canvas())
