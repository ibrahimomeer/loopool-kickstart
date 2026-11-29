"""The rules engine: the new decisions (switchable options), the review/vote/flag/confirm flows, staff actions, undo,
and the properties every shot must have. (The old engine's behaviour is pinned by test_golden.py.)"""

from __future__ import annotations

import copy

import pytest

from loopool.domain.rules.engine import (
    GameSession,
    apply_shot,
    cast_vote,
    confirm_result,
    flag_shot,
    new_game,
    report_result,
    staff_resolve,
)
from loopool.domain.rules.types import (
    FOOT_SPOT_UI,
    Finished,
    Log,
    Notify,
    RuleError,
    RuleOptions,
    ShotInput,
    balls_for,
    group_of,
    js_round,
    rack_positions,
)

NOW = 1_700_000_000_000


def game(game_type="8-ball", mode="camera"):
    return new_game(game_type, "Sam", "Lee", game_id="g1", now=NOW, table_name="Table 1", mode=mode)


def ev(potted=(), fc=1, scratch=False, **kw) -> ShotInput:
    return ShotInput(potted=list(potted), first_contact=fc, cue_ball_potted=scratch, **kw)


DEFAULTS = RuleOptions()


def run(g, *events, options=DEFAULTS):
    res = None
    for i, e in enumerate(events):
        res = apply_shot(g, e, NOW + i, options)
        g = res.game
    return g, res


def after_break(game_type="8-ball"):
    """Break with nothing potted: Lee (who broke) is done, Sam to shoot, the table open."""
    g, _ = run(game(game_type), ev([], 1))
    return g


# ------------------------------------------------------------------ the 8 on the 8-ball break
def eight_on_break(mode, **kw):
    pos = {str(b): [100 + 20 * b, 200] for b in balls_for("8-ball") if b != 8}
    return run(game(), ev([8], 1, positions=pos, **kw), options=RuleOptions(break_eight=mode))


def test_the_8_potted_on_the_break_is_respotted_by_default_and_the_breaker_shoots_on():
    g, res = eight_on_break("respot")
    assert 8 in g.on_table and len(g.on_table) == 15
    assert g.positions["8"] == list(FOOT_SPOT_UI)
    assert g.turn == "challenger" and not g.ball_in_hand and g.status == "live"  # Lee broke: Lee shoots on
    assert g.groups == {"champ": None, "challenger": None}  # the table is still open
    assert "the 8 is respotted" in res.shot.reason and res.shot.potted == []
    assert g.break_pending is False


def test_the_8_on_the_break_with_a_scratch_is_respotted_and_the_other_player_has_ball_in_hand():
    g, res = eight_on_break("respot", scratch=True)
    assert 8 in g.on_table and g.turn == "champ" and g.ball_in_hand


def test_the_8_on_the_break_can_be_set_to_win_the_game():
    g, res = eight_on_break("win")
    assert (
        g.status == "confirm" and g.winner == "challenger" and g.win_reason == "Lee potted the 8 on the break"
    )
    assert 8 not in g.on_table


def test_a_winning_8_on_the_break_with_a_scratch_is_not_a_win_it_is_respotted():
    g, _ = eight_on_break("win", scratch=True)
    assert g.status == "live" and 8 in g.on_table and g.ball_in_hand


def test_the_8_on_the_break_can_be_set_to_rerack():
    g, res = eight_on_break("rerack")
    assert g.on_table == balls_for("8-ball") and g.positions == rack_positions()
    assert g.turn == "challenger" and g.break_pending and g.status == "live"
    assert res.shot.note == "re-rack"
    g2, _ = run(g, ev([], 12))  # the next shot is a break again: any ball may be hit first, no foul
    assert g2.shots[-1].fouls == []


def test_the_old_behaviour_loses_the_8_for_good_and_is_kept_only_for_the_golden_tests():
    g, _ = eight_on_break("lost")
    assert 8 not in g.on_table


# ------------------------------------------------------------------ 9- and 10-ball: lowest ball first
@pytest.mark.parametrize("game_type", ["9-ball", "10-ball"])
def test_the_first_ball_hit_must_be_the_lowest_on_the_table(game_type):
    g = game(game_type)
    wrong, res = run(g, ev([], 3))
    assert res.shot.fouls == ["Lee hit the 3 first, but the 1 was the lowest ball"]
    assert wrong.turn == "champ" and wrong.ball_in_hand
    right, res = run(g, ev([], 1))
    assert res.shot.fouls == [] and right.turn == "champ" and not right.ball_in_hand


def test_the_lowest_ball_is_the_lowest_still_on_the_table():
    g, _ = run(game("9-ball"), ev([1], 1))  # the 1 is down; Lee shoots on
    assert run(g, ev([], 2))[1].shot.fouls == []
    assert run(g, ev([], 3))[1].shot.fouls == ["Lee hit the 3 first, but the 2 was the lowest ball"]


def test_an_unsure_lowest_ball_call_goes_to_review_and_the_rule_can_be_switched_off():
    unsure = ev([], 5, confidence={"firstContact": 0.4})
    g, res = run(game("9-ball"), unsure)
    assert g.status == "review" and res.shot.possible and not res.shot.fouls
    g, res = run(game("9-ball"), ev([], 5), options=RuleOptions(lowest_ball_first=False))
    assert res.shot.fouls == []


def test_the_lowest_ball_rule_does_not_apply_to_8_ball():
    _, res = run(after_break(), ev([], 5))
    assert "lowest" not in " ".join(res.shot.fouls)


# ------------------------------------------------------------------ no-rail
def no_rail_shot(**kw):
    return ev([], 3, no_rail=True, **kw)


def test_no_rail_goes_to_review_by_default_and_the_players_decide():
    g, res = run(after_break(), no_rail_shot())
    assert g.status == "review" and res.shot.fouls == []
    assert res.shot.possible == [
        "No ball reached a cushion after the cue ball hit the 3 (40% sure)"
    ]  # 70% / 2
    assert g.review.foul["code"] == "no-rail"
    g = cast_vote(g, "champ", "accept", "Sam", NOW).game  # both players agree it was a foul
    g = cast_vote(g, "challenger", "accept", "Lee", NOW).game
    assert g.status == "live" and g.ball_in_hand and g.turn == "challenger"
    assert g.shots[-1].fouls == [
        "No ball reached a cushion after the cue ball hit the 3 (confirmed by both players)"
    ]


def test_no_rail_can_be_an_immediate_foul_or_switched_off():
    g, res = run(after_break(), no_rail_shot(), options=RuleOptions(no_rail_foul="foul"))
    assert g.status == "live" and res.shot.fouls and g.ball_in_hand
    g, res = run(after_break(), no_rail_shot(), options=RuleOptions(no_rail_foul="off"))
    assert res.shot.fouls == [] and res.shot.possible == []


def test_no_rail_never_applies_on_the_break_or_when_a_ball_was_potted_or_the_cue_ball_scratched():
    _, res = run(game(), no_rail_shot())  # the break
    assert res.shot.possible == [] and res.shot.fouls == []
    on = after_break()
    _, res = run(on, ev([2], 2, no_rail=True))  # a solid went in
    assert res.shot.possible == [] and res.shot.fouls == []
    _, res = run(on, ev([], 3, no_rail=True, scratch=True))  # the scratch is the foul, no second one
    assert [f for f in res.shot.fouls] == ["Scratch: the cue ball went in a pocket"]
    _, res = run(on, ev([], "unknown", no_rail=True))
    assert res.shot.possible == [] and res.shot.fouls == []
    _, res = run(on, ev([], 3, no_rail=False))
    assert res.shot.possible == [] and res.shot.fouls == []


# ------------------------------------------------------------------ the camera's confidence decides foul or review
def test_a_scratch_or_a_missed_contact_the_camera_is_unsure_of_goes_to_review():
    on = after_break()
    g, res = run(on, ev([], 3, scratch=True, confidence={"scratch": 0.5}))
    assert g.status == "review" and res.shot.possible[0].startswith("Scratch")
    g, res = run(on, ev([], None, confidence={"noContact": 0.5}))
    assert g.status == "review" and res.shot.possible[0].startswith("Cue ball didn't hit")


def test_without_a_confidence_a_scratch_and_a_missed_contact_are_fouls_as_before():
    on = after_break()
    assert run(on, ev([], 3, scratch=True))[1].shot.fouls
    assert run(on, ev([], None))[1].shot.fouls


def test_the_review_threshold_is_an_option():
    sure_enough = ev([], 3, scratch=True, confidence={"scratch": 0.7})
    assert run(after_break(), sure_enough)[0].status == "review"  # 0.7 < the default 0.8
    assert run(after_break(), sure_enough, options=RuleOptions(review_below=0.6))[1].shot.fouls  # 0.7 >= 0.6


def test_balls_the_camera_saw_go_in_but_could_not_name_pause_the_game_for_review():
    g, res = run(after_break(), ev([], 3, unnamed_potted=1))
    assert g.status == "review"
    assert res.shot.possible == ["1 ball went in but the camera could not tell which (0% sure)"]
    assert g.review.foul["code"] == "unnamed-pot"


# ------------------------------------------------------------------ reviews: votes, flags, staff
def review_game():
    """Sam (solids) hits a stripe first, but the camera is only 50% sure: play pauses."""
    g, _ = run(after_break(), ev([2], 2))  # Sam takes solids
    g, res = run(g, ev([], 12, confidence={"firstContact": 0.5}))
    assert g.status == "review"
    return g


def test_a_review_pauses_play_and_shows_what_each_answer_would_do():
    g = review_game()
    r = g.review
    assert (r.source, r.side, r.accused, r.if_foul, r.if_clean) == (
        "camera",
        "champ",
        "champ",
        "challenger",
        "challenger",
    )
    assert g.turn is None
    pub = r.to_public()
    assert pub["source"] == "ai" and pub["threshold"] == 0.8  # the old UI knows the camera as "ai"
    with pytest.raises(RuleError, match="Waiting for the foul review on shot 3"):
        apply_shot(g, ev([], 3), NOW, RuleOptions())


def test_both_players_calling_it_a_foul_makes_it_one():
    g = review_game()
    g = cast_vote(g, "champ", "accept", "Sam", NOW).game
    res = cast_vote(g, "challenger", "accept", "Lee", NOW)
    g = res.game
    assert g.status == "live" and g.review is None and g.turn == "challenger" and g.ball_in_hand
    assert g.shots[-1].possible == [] and g.shots[-1].fouls == [
        "Sam hit the 12 first (confirmed by both players)"
    ]
    assert [(e.kind, e.text) for e in res.logs][-1] == (
        "foul",
        "Foul confirmed on shot 3: Sam hit the 12 first. Lee has ball in hand",
    )


def test_both_players_disputing_it_clears_it_and_play_goes_on_as_the_shot_deserved():
    g = review_game()
    g = cast_vote(g, "champ", "dispute", "Sam", NOW).game
    g = cast_vote(g, "challenger", "dispute", "Lee", NOW).game
    assert g.status == "live" and not g.ball_in_hand
    assert g.shots[-1].cleared and g.shots[-1].possible == []
    assert g.turn == "challenger"  # Sam missed (nothing potted): Lee shoots


def test_players_who_disagree_send_it_to_staff_who_then_decide():
    g = review_game()
    g = cast_vote(g, "champ", "dispute", "Sam", NOW).game
    res = cast_vote(g, "challenger", "accept", "Lee", NOW)
    assert res.game.status == "review" and res.game.review.staff
    assert res.logs[-1] == Log("staff", "Players disagree on shot 3 on Table 1. Staff decision needed")
    upheld = staff_resolve(res.game, "uphold", NOW).game
    assert upheld.ball_in_hand and upheld.shots[-1].fouls == [
        "Sam hit the 12 first (confirmed by staff decision)"
    ]
    overruled = staff_resolve(res.game, "overrule", NOW).game
    assert overruled.shots[-1].cleared and not overruled.ball_in_hand


def test_voting_with_nothing_to_review_is_refused():
    with pytest.raises(RuleError, match="nothing to review"):
        cast_vote(after_break(), "champ", "accept", "Sam", NOW)
    with pytest.raises(RuleError, match="No review waiting"):
        staff_resolve(after_break(), "uphold", NOW)


def test_a_player_can_flag_the_last_shot_and_both_decide():
    g, _ = run(after_break(), ev([2], 2))
    res = flag_shot(g, "challenger", "Lee", NOW)
    g = res.game
    assert g.status == "review" and g.turn is None and g.shots[-1].flagged
    r = g.review
    assert (r.source, r.foul["code"], r.if_foul, r.if_clean) == (
        "player",
        "player-flag",
        "challenger",
        "champ",
    )
    assert r.foul["text"] == "Lee flagged shot 2 by Sam" and r.votes == {"challenger": "accept"}
    assert "threshold" not in r.to_public()  # a player's flag has no camera confidence to compare with
    assert [type(e) for e in res.effects] == [Log, Notify]
    with pytest.raises(RuleError, match="already reviewed"):
        flag_shot(staff_resolve(g, "overrule", NOW).game, "challenger", "Lee", NOW)


def test_there_is_nothing_to_flag_before_the_first_shot_or_while_a_review_is_open():
    with pytest.raises(RuleError, match="no shot to flag"):
        flag_shot(game(), "champ", "Sam", NOW)
    with pytest.raises(RuleError, match="no shot to flag"):
        flag_shot(review_game(), "champ", "Sam", NOW)


def test_a_flag_by_the_shooter_counts_as_a_dispute_and_by_the_other_player_as_accepting():
    g, _ = run(after_break(), ev([2], 2))  # Sam shot
    assert flag_shot(g, "champ", "Sam", NOW).game.review.votes == {"champ": "dispute"}
    assert flag_shot(g, "challenger", "Lee", NOW).game.review.votes == {"challenger": "accept"}


# ------------------------------------------------------------------ the end of a game
def finished_game():
    g, _ = run(after_break(), ev([2], 2), ev([1, 3, 4, 5, 6, 7], 1), ev([8], 8))
    assert g.status == "confirm" and g.winner == "champ"
    return g


def test_the_game_is_finished_when_both_players_confirm_and_not_before():
    g = finished_game()
    one = confirm_result(g, "challenger", NOW)
    assert one.game.status == "confirm" and one.finished is None
    both = confirm_result(one.game, "champ", NOW)
    assert both.game.status == "finished" and both.finished == Finished("champ", "Sam potted the 8")
    with pytest.raises(RuleError, match="Nothing to confirm"):
        confirm_result(both.game, "champ", NOW)
    with pytest.raises(RuleError, match="Nothing to confirm"):
        confirm_result(after_break(), "champ", NOW)


def test_the_winner_is_told_you_win_and_the_loser_is_told_who_won():
    res = apply_shot(
        run(after_break(), ev([2], 2), ev([1, 3, 4, 5, 6, 7], 1))[0], ev([8], 8), NOW, RuleOptions()
    )
    note = next(e for e in res.effects if isinstance(e, Notify))
    assert note.texts["champ"].startswith("Sam potted the 8. You win!")
    assert note.texts["challenger"].startswith("Sam potted the 8. Sam wins.")
    assert note.buttons == (("Confirm result", "confirm", None, ""),)


def test_a_game_without_a_camera_is_reported_by_one_player_and_confirmed_by_the_other():
    g = game(mode="manual")
    res = report_result(g, "champ", "lost", "Sam", NOW)
    assert (
        res.game.winner == "challenger"
        and res.game.confirm == {"champ": True}
        and res.game.status == "confirm"
    )
    done = confirm_result(res.game, "challenger", NOW)
    assert done.finished == Finished("challenger", "reported by Sam")
    with pytest.raises(RuleError, match="No game to report"):
        report_result(game(), "champ", "won", "Sam", NOW)  # a camera game is not reported by hand
    with pytest.raises(RuleError, match="not following"):
        apply_shot(g, ev([], 1), NOW, RuleOptions())


# ------------------------------------------------------------------ staff actions and undo
def test_staff_actions_change_the_turn_ball_in_hand_and_groups():
    s = GameSession(after_break())
    s.switch_turn(NOW)
    assert s.game.turn == "challenger" and not s.game.ball_in_hand
    s.foul(NOW)
    assert s.game.turn == "champ" and s.game.ball_in_hand
    s.set_group("Lee", "stripes", NOW)
    assert s.game.groups == {"champ": "solids", "challenger": "stripes"}
    s.set_group("sam", "stripes", NOW)  # names are matched without regard to case
    assert s.game.groups == {"champ": "stripes", "challenger": "solids"}


def test_staff_actions_are_refused_when_there_is_no_live_refereed_game():
    s = GameSession(review_game())
    for act in (lambda: s.switch_turn(NOW), lambda: s.foul(NOW), lambda: s.set_group("Sam", "solids", NOW)):
        with pytest.raises(RuleError, match="paused for a foul review"):
            act()
    done = GameSession(finished_game())
    with pytest.raises(RuleError, match="players are confirming"):
        done.switch_turn(NOW)
    manual = GameSession(game(mode="manual"))
    with pytest.raises(RuleError, match="not following this game"):
        manual.foul(NOW)


def test_staff_can_end_the_match_and_undo_brings_the_game_back():
    s = GameSession(after_break())
    res = s.end_match("champ", NOW)
    assert s.game.status == "finished" and res.finished == Finished("champ", "ended by staff")
    s.undo(NOW)
    assert s.game.status == "live" and s.game.turn == "champ"


def test_undoing_a_game_that_was_just_confirmed_brings_back_the_confirm_step():
    s = GameSession(finished_game())
    s.confirm("champ", NOW)
    s.confirm("challenger", NOW)
    assert s.game.status == "finished"
    s.undo(NOW)
    assert s.game.status == "confirm" and s.game.confirm == {"champ": True}
    s.undo(NOW)
    assert s.game.confirm == {}


def test_undo_keeps_eight_snapshots_and_a_refused_request_leaves_none():
    s = GameSession(game())
    for _ in range(10):
        s.switch_turn(NOW)
    assert s.depth == 8
    for _ in range(8):
        s.undo(NOW)
    with pytest.raises(RuleError, match="Nothing to undo on Table 1"):
        s.undo(NOW)
    s.switch_turn(NOW)
    assert s.depth == 1
    with pytest.raises(RuleError, match="Unknown player"):
        s.set_group("Nobody", "solids", NOW)
    assert s.depth == 1  # the refused request pushed a snapshot and took it back


def test_voting_and_flagging_are_not_undoable_but_shots_and_resolutions_are():
    s = GameSession(after_break())
    s.shot(ev([2], 2), NOW)
    assert s.depth == 1
    s.flag("challenger", "Lee", NOW)
    assert s.depth == 1 and s.game.status == "review"
    s.vote("champ", "dispute", "Sam", NOW)  # the flagger accepted, the shooter disputes: staff must decide
    assert s.depth == 1
    s.staff_resolve("overrule", NOW)
    assert s.depth == 2
    s.undo(NOW)
    assert s.game.status == "review"  # back to the open review


# ------------------------------------------------------------------ properties of every shot
def test_applying_a_shot_never_changes_the_game_it_was_given():
    g = after_break()
    frozen = copy.deepcopy(g)
    apply_shot(g, ev([2], 2, positions={"cue": [1, 2]}), NOW, RuleOptions())
    assert g == frozen


def test_a_ball_can_only_be_potted_once_and_only_if_it_was_on_the_table():
    g, res = run(after_break(), ev([2, 2, 40, 0], 2))
    assert res.shot.potted == [2] and g.on_table.count(2) == 0 and len(g.on_table) == 14


def test_shots_are_numbered_and_the_public_state_shows_the_last_14():
    g = game("9-ball")
    for _ in range(16):
        g, _ = run(g, ev([], 1))  # a miss each time: the turn passes back and forth
    assert [s.no for s in g.shots][-1] == 16
    assert [s["no"] for s in g.to_public()["shots"]] == list(range(3, 17))


def test_the_public_game_has_the_fields_and_units_the_ui_reads():
    g, _ = run(
        game(), ev([], 1, positions={"cue": [250, 250], "1": [750, 250]}, cue_path=[[1, 2]], pockets={})
    )
    pub = g.to_public()
    assert {
        "mode",
        "gameType",
        "turn",
        "groups",
        "onTable",
        "positions",
        "lastShot",
        "shots",
        "review",
        "ballInHand",
        "winner",
        "winReason",
        "lastReason",
        "status",
        "confirm",
    } <= set(pub)
    assert pub["positions"]["1"] == [750, 250] and pub["lastShot"]["cuePath"] == [[1, 2]]
    assert rack_positions()["1"] == [750, 250] and len(rack_positions()) == 16


def test_js_rounding_rounds_halves_up_like_the_old_percentages():
    assert [js_round(x) for x in (62.5, 0.5, 1.5, 2.5, 69.99999999999999)] == [63, 1, 2, 3, 70]
    g, _ = run(after_break(), ev([2], 2))  # Sam has solids now, so a stripe first is a wrong ball
    _, res = run(g, ev([], 12, confidence={"firstContact": 0.625}))
    assert res.shot.possible == ["Sam hit the 12 first (63% sure)"]  # 62.5 shows as 63, not Python's 62


def test_groups_follow_the_ball_numbers():
    assert [group_of(b) for b in (1, 7, 8, 9, 15)] == ["solids", "solids", "eight", "stripes", "stripes"]
    assert balls_for("8-ball") == list(range(1, 16)) and balls_for("9-ball") == list(range(1, 10))
    assert balls_for("10-ball") == list(range(1, 11))


def test_old_style_events_load_from_json_and_ignore_missing_parts():
    e = ShotInput.from_event(
        {
            "potted": ["3", 4],
            "firstContact": 3,
            "cueBallPotted": True,
            "confidence": {"firstContact": 0.9, "x": None},
        }
    )
    assert e.potted == [3, 4] and e.cue_ball_potted and e.confidence == {"firstContact": 0.9}
    assert ShotInput.from_event({}).potted == [] and ShotInput.from_event({}).first_contact is None


def test_a_first_contact_that_is_not_a_ball_number_is_unsure_not_a_foul():
    on = after_break()
    for junk in ("unknown", "eight", "?", [3]):
        g, res = run(on, ev([], junk))
        assert res.shot.fouls == [] and res.shot.first_contact is None and g.turn == "challenger", junk
    assert run(on, ev([], "3"))[1].shot.first_contact == 3  # a number sent as text is a number
    assert run(on, ev([], ""))[1].shot.fouls == [
        "Cue ball didn't hit any ball"
    ]  # empty means nothing was hit


def test_old_behaviour_kept_a_possible_foul_on_the_8_loses_the_game_without_a_review():
    """Found while porting: with the group cleared, potting the 8 on a shot the camera is only unsure is a foul does not
    pause for a review. It ends the game against the shooter ('fouled on the 8'). Kept as it was; see CHANGELOG.md."""
    g, _ = run(after_break(), ev([2], 2), ev([1, 3, 4, 5, 6, 7], 1))
    g, res = run(g, ev([8], 8, scratch=True, confidence={"scratch": 0.5}))
    assert g.status == "confirm" and g.winner == "challenger" and g.win_reason == "Sam fouled on the 8"


def test_a_game_and_its_undo_snapshots_survive_a_round_trip_through_json():
    import json

    s = GameSession(game())
    s.shot(ev([], 1, positions={"cue": [250.0, 250.0]}, cue_path=[[1, 2], [3, 4]], pockets={"3": 2}), NOW)
    s.shot(ev([2], 2, confidence={"firstContact": 0.9}), NOW + 1)
    s.shot(ev([], 12, confidence={"firstContact": 0.5}), NOW + 2)  # a review is open now
    s.vote("champ", "dispute", "Sam", NOW + 3)
    assert s.game.status == "review" and s.game.review is not None
    wire = json.loads(json.dumps(s.to_dict()))
    back = GameSession.from_dict(wire)
    assert back.game == s.game and back.depth == s.depth
    assert back.game.to_public() == s.game.to_public()
    # and it carries on exactly like the original
    for sess in (s, back):
        sess.staff_resolve("uphold", NOW + 4)
        sess.undo(NOW + 5)
    assert back.game == s.game and back.game.status == "review"


def test_a_finished_and_a_manual_game_round_trip_too():
    import json

    from loopool.domain.rules.types import Game

    g = new_game("9-ball", "Sam", "Lee", game_id="g", now=5, mode="manual", table_name="T2")
    assert Game.from_dict(json.loads(json.dumps(g.to_dict()))) == g
    done, _ = run(game("9-ball"), ev([9], 1))
    assert done.status == "confirm" and Game.from_dict(json.loads(json.dumps(done.to_dict()))) == done
