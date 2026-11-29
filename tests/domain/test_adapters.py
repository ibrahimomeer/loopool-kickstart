"""From a ShotRecord (what the camera pipeline measured) to the rules engine's input, and through the engine."""

from __future__ import annotations

import json

from loopool.domain.rules.adapters import shot_input_from_record
from loopool.domain.rules.engine import apply_shot, new_game
from loopool.domain.rules.types import RuleOptions
from loopool.vision.geometry import TableSpec
from loopool.vision.shotrecord import FirstContact, Pot, SpinEstimate

from ..vision.test_shotrecord import record

TABLE = TableSpec.from_preset("7ft")


def game_after_break():
    g = new_game("8-ball", "Sam", "Lee", game_id="g", now=0, table_name="Table 1")
    g.break_pending = False
    g.turn = "champ"
    return g


def test_a_record_becomes_the_old_event_plus_the_cameras_confidences_and_measurements():
    ev = shot_input_from_record(record(), TABLE)
    assert ev.potted == [4] and ev.first_contact == 4 and not ev.cue_ball_potted
    assert ev.confidence == {"firstContact": 0.9}
    assert ev.pockets == {"4": 2} and ev.unnamed_potted == 0 and ev.no_rail is False
    assert ev.positions["cue"] == [round(v, 1) for v in TABLE.to_ui(150, 48)]
    m = ev.measured
    assert m["speedCmps"] == 200.0 and m["firstContactConfidence"] == 0.9
    assert m["cushions"] == [{"t": 11.2, "rail": "right", "ball": "ball"}]
    assert "spin" not in m  # an unknown spin is left out, not reported as a reading
    json.dumps(m)  # plain data
    assert ev.geometry.target == (4, 100.0, 48.0)


def test_a_known_spin_reading_is_carried_with_its_confidence():
    ev = shot_input_from_record(record(spin=SpinEstimate("follow", 0.4, 35.0)), TABLE)
    assert ev.measured["spin"] == {"label": "follow", "confidence": 0.4}


def test_a_hit_with_no_readable_number_is_unknown_and_nothing_hit_is_no_contact():
    unknown = shot_input_from_record(
        record(first_contact=FirstContact(10.4, None, 100.0, 48.0, 1.0, 0.6)), TABLE
    )
    assert unknown.first_contact == "unknown" and unknown.confidence["firstContact"] == 0.6
    none = shot_input_from_record(record(first_contact=None, no_contact=True, confidence=0.95), TABLE)
    assert none.first_contact is None and none.confidence["noContact"] == 0.9


def test_a_no_contact_call_is_less_sure_when_the_cue_ball_was_lost():
    seen = shot_input_from_record(record(first_contact=None, no_contact=True, confidence=0.95), TABLE)
    lost = shot_input_from_record(
        record(first_contact=None, no_contact=True, confidence=0.95, cue_path_complete=False), TABLE
    )
    assert (seen.confidence["noContact"], lost.confidence["noContact"]) == (0.9, 0.5)
    assert (
        shot_input_from_record(record(first_contact=None, no_contact=True, confidence=0.3), TABLE).confidence[
            "noContact"
        ]
        == 0.3
    )


def test_a_scratch_carries_the_confidence_of_the_cue_ball_pot():
    ev = shot_input_from_record(record(potted=[Pot(0, 5, 11.0, 0.65, True)], scratch=True), TABLE)
    assert ev.cue_ball_potted and ev.confidence["scratch"] == 0.65 and ev.potted == []


def test_balls_that_went_in_with_no_readable_number_are_counted_apart():
    ev = shot_input_from_record(
        record(potted=[Pot(None, 2, 11.0, 0.5, True), Pot(4, 2, 11.1, 0.9, True)]), TABLE
    )
    assert ev.potted == [4] and ev.unnamed_potted == 1


def test_trajectories_are_in_ui_units_and_thinned():
    traj = {
        "cue": [(t / 20, 50 + t, 48.0) for t in range(200)],
        "4": [(1.0, 100.0, 48.0), (1.5, 120.0, 40.0)],
    }
    ev = shot_input_from_record(record(trajectories=traj), TABLE)
    assert len(ev.measured["trajectories"]["cue"]) <= 100 and ev.measured["trajectories"]["4"][0] == [
        round(v, 1) for v in TABLE.to_ui(100, 48)
    ]


# ------------------------------------------------------------------ through the engine
def test_a_clean_pot_from_a_record_runs_through_the_engine_and_is_scored():
    g = game_after_break()
    g.groups = {"champ": "solids", "challenger": "stripes"}
    g.on_table = [4, 5, 9, 8]
    res = apply_shot(g, shot_input_from_record(record(), TABLE), 1000, RuleOptions())
    assert res.shot.reason.startswith("Shot 1 · Sam potted 4") and res.game.turn == "champ"
    pub = res.shot.to_public()
    assert pub["score"] > 10 and pub["speedCmps"] == 200.0 and pub["firstContactConfidence"] == 0.9
    assert pub["missQuality"] == "potted" and set(pub["breakdown"]) == {
        "pot",
        "cue_ball",
        "difficulty_bonus",
        "foul",
    }


def test_an_unsure_first_contact_pauses_the_game_instead_of_calling_a_foul():
    g = game_after_break()
    g.groups = {"champ": "solids", "challenger": "stripes"}
    g.on_table = [4, 5, 9, 8]
    wrong = record(first_contact=FirstContact(10.4, 9, 100.0, 48.0, 1.0, 0.35), potted=[])
    res = apply_shot(g, shot_input_from_record(wrong, TABLE), 1000, RuleOptions())
    assert res.game.status == "review" and res.shot.possible == ["Sam hit the 9 first (35% sure)"]


def test_a_lost_cue_ball_does_not_hand_out_a_no_contact_foul():
    g = game_after_break()
    res = apply_shot(
        g,
        shot_input_from_record(
            record(first_contact=None, no_contact=True, potted=[], cue_path_complete=False, confidence=0.5),
            TABLE,
        ),
        1000,
        RuleOptions(),
    )
    assert res.game.status == "review" and res.shot.possible[0].startswith("Cue ball didn't hit any ball")


def test_a_ball_the_camera_could_not_name_goes_to_review_and_the_table_is_left_alone():
    g = game_after_break()
    res = apply_shot(
        g, shot_input_from_record(record(potted=[Pot(None, 2, 11.0, 0.5, True)]), TABLE), 1000, RuleOptions()
    )
    assert res.game.status == "review" and len(res.game.on_table) == 15
    assert res.game.review.foul["text"] == "1 ball went in but the camera could not tell which"
