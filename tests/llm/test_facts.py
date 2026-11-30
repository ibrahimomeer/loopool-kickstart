"""What the model is handed: statements from measured numbers and the rules' own state, never anything it may decide."""

from __future__ import annotations

import dataclasses

import pytest

from loopool.domain.lifecycle import CHECKIN_SEC, MAX_WINS
from loopool.domain.rules.types import RuleOptions
from loopool.llm import ask, commentary, tips

from ..camera.test_camera import one_record, runtime, start_game


@pytest.fixture(scope="module")
def record():
    return one_record()


# ------------------------------------------------------------------ tips
def test_tip_facts_state_only_what_was_measured(record):
    shot = {"score": 88, "grade": "Excellent", "breakdown": {"pot": 55, "cue_ball": 25, "difficulty_bonus": 8},
            "difficulty": "medium", "missQuality": "close", "cueBallOutcome": "good_position", "fouls": []}  # fmt: skip
    f = tips.tip_facts(record, shot, "Lee", "8-ball")
    assert "Shooter: Lee. Game: 8-ball." in f
    assert "Balls potted: the 1-ball." in f and "scratch): no." in f
    assert "First ball hit: the 1-ball." in f
    assert "Cue-ball launch speed: about" in f and "an estimate" in f
    assert "Shot score 88 out of 100 (Excellent): difficulty medium, cue ball position afterwards: good." in f
    assert "miss:" not in f  # it went in: no miss quality to talk about
    assert "Fouls called" not in f


def test_a_lost_cue_ball_means_the_facts_say_nothing_about_path_speed_or_spin(record):
    lost = dataclasses.replace(record, cue_path_complete=False)
    f = tips.tip_facts(lost, {}, "Lee", "8-ball")
    assert "say nothing about them" in f
    assert "launch speed" not in f and "spin" not in f.replace(
        "nothing is known about its path, speed or spin", ""
    )


def test_weak_spin_readings_are_left_out_and_strong_ones_kept_as_rough(record):
    weak = dataclasses.replace(record, spin=dataclasses.replace(record.spin, label="draw", confidence=0.1))
    strong = dataclasses.replace(
        record, spin=dataclasses.replace(record.spin, label="follow", confidence=0.5)
    )
    assert "spin" not in tips.tip_facts(weak, {}, "Lee", "8-ball").lower()
    assert "spin read from the path: follow, a rough estimate" in tips.tip_facts(strong, {}, "Lee", "8-ball")


def test_a_miss_says_how_close_and_a_foul_is_listed(record):
    missed = dataclasses.replace(record, potted=[], no_contact=True, first_contact=None)
    shot = {"score": 8, "grade": "Needs work", "breakdown": {"pot": 0, "cue_ball": 5, "difficulty_bonus": 0},
            "difficulty": "hard", "missQuality": "far", "cueBallOutcome": "bad_position", "fouls": ["Cue ball didn't hit any ball"]}  # fmt: skip
    f = tips.tip_facts(missed, shot, "Sam", "9-ball")
    assert "Balls potted: none." in f and "The cue ball hit no other ball." in f
    assert "miss: far" in f and "Fouls called: Cue ball didn't hit any ball." in f


@pytest.mark.parametrize(
    ("cmps", "word"), [(40, "soft"), (119.9, "soft"), (200, "medium"), (300, "medium"), (301, "hard")]
)
def test_speed_words(cmps, word):
    assert tips.speed_word(cmps) == word


# ------------------------------------------------------------------ commentary
def _table_pub(tmp_path, record):
    from ..camera.test_camera import CAL, apply_shot_record

    rt = runtime(tmp_path)
    start_game(rt)
    apply_shot_record(rt, "T1", record, CAL)
    return rt, rt.state()["tables"][0]


def test_commentary_facts_come_from_the_games_state_after_the_shot(tmp_path, record):
    rt, table = _table_pub(tmp_path, record)
    f = commentary.shot_facts(table)
    assert f is not None
    assert "Shooter: Lee." in f and "shot 1 of the game" in f
    assert "Balls potted on this shot: the 1-ball (1 ball)." in f
    assert "No foul called." in f and "Cue ball in a pocket (scratch): no." in f
    assert "Groups now: Sam: open table (no group yet); Lee: open table (no group yet)." in f
    assert "Next to shoot: Lee." in f


def test_no_commentary_facts_without_a_camera_game_or_a_shot():
    assert commentary.shot_facts({"name": "Table 1", "game": None}) is None
    assert commentary.shot_facts({"name": "Table 1", "game": {"mode": "camera", "shots": []}}) is None
    assert (
        commentary.shot_facts({"name": "Table 1", "game": {"mode": "manual", "shots": [{"no": 1}]}}) is None
    )


# ------------------------------------------------------------------ the house rules are made from what the code runs on
def test_house_rules_follow_the_constants_and_options():
    rules = ask.house_rules(RuleOptions(), ["Table 1"])
    assert f"at most {MAX_WINS} games in a row" in rules
    assert f"{round(CHECKIN_SEC / 60)} minutes to check in" in rules
    assert "at least 80% sure" in rules and "Table 1 has a camera referee" in rules
    assert "goes back on the foot spot" in rules and "lowest numbered ball" in rules
    assert "no ball reaches a cushion" in rules and "players vote" in rules


def test_changing_an_option_changes_what_the_referee_is_told():
    r = ask.house_rules(
        RuleOptions(review_below=0.6, break_eight="win", lowest_ball_first=False, no_rail_foul="off"),
        ["Table 1", "Table 2"],
    )
    assert "at least 60% sure" in r and "Table 1, Table 2 have a camera referee" in r
    assert "breaker wins" in r and "lowest numbered" not in r
    assert "Not checked by the camera: a ball reaching a cushion" in r
    assert "goes back on the foot spot" not in r


def test_the_house_rules_never_claim_the_camera_checks_what_it_does_not():
    assert "Not checked by the camera: double hits and balls touched by hand" in ask.house_rules()


def test_the_rating_rules_come_from_the_rating_systems_own_settings():
    from loopool.ratings.glicko2 import GlickoConfig
    from loopool.ratings.system import Glicko2System

    r = ask.house_rules(RuleOptions())
    assert "Glicko-2" in r and "starts at 1500" in r and "above 110 points" in r and "Elo" not in r
    custom = ask.house_rules(
        RuleOptions(ratings=Glicko2System(GlickoConfig(start_rating=1000, provisional_rd=150)))
    )
    assert "starts at 1000" in custom and "above 150 points" in custom


# ------------------------------------------------------------------ the live board
def test_the_board_brief_has_the_tables_the_queue_the_asker_and_the_bar(tmp_path, record):
    rt, _ = _table_pub(tmp_path, record)
    joined = rt.perform("join", {"name": "Ana", "gameType": "8-ball", "email": "ana@example.com"}).response
    ticket = joined["me"]["ticket"]
    text = ask.brief(rt.state(ticket))
    assert "Table 1 (8-ball, camera referee, rated): " in text and "Lee (" in text and "Sam (" in text
    assert "playing" in text and "last shot: Lee potted 1" in text
    assert f"The person asking is Ana (ticket {ticket}" in text
    assert "QUEUE" in text and "Ana (8-ball" in text
    assert "THE BAR:" in text and "UPCOMING EVENTS" in text and "none posted" in text
    assert "ana@example.com" not in text  # nobody's email address goes to the model


def test_the_brief_for_someone_not_in_the_queue_says_so(tmp_path):
    rt = runtime(tmp_path)
    assert "has not joined the queue" in ask.brief(rt.state())
    assert "nobody waiting" in ask.brief(rt.state())


def test_questions_are_cleaned_and_capped():
    assert ask.clean_question("  when\x00's\nmy turn?  ") == "when 's my turn?"
    assert len(ask.clean_question("x" * 500)) == ask.QUESTION_CHARS
    assert ask.clean_question(None) == ""


# ------------------------------------------------------------------ the rate limit
def test_one_phone_gets_a_few_questions_a_minute_and_the_room_a_few_more():
    t = [0.0]
    lim = ask.RateLimiter(limit=3, window=60, total=5, clock=lambda: t[0])
    assert [lim.allow("a") for _ in range(4)] == [True, True, True, False]
    assert lim.allow("b") and lim.allow("b") and not lim.allow("c")  # the room's five are used up
    t[0] = 61
    assert lim.allow("a") and lim.allow("c")  # a minute later it starts over


def test_a_cue_ball_that_started_touching_is_not_given_a_negative_distance(record):
    near = dataclasses.replace(record, first_contact=dataclasses.replace(record.first_contact, gap_cm=-2.0))
    f = tips.tip_facts(near, {}, "Lee", "8-ball")
    assert "The cue ball started almost touching that ball." in f and "-2" not in f
    far = dataclasses.replace(record, first_contact=dataclasses.replace(record.first_contact, gap_cm=61.6))
    assert "started about 62 cm from that ball" in tips.tip_facts(far, {}, "Lee", "8-ball")


def test_with_no_camera_table_the_rules_say_so():
    r = ask.house_rules(RuleOptions(), [])
    assert "No table has a camera referee" in r and "no games are rated" in r


def test_the_referee_is_told_the_queue_rule_the_venue_actually_runs():
    from loopool.queue.skill_matched import SkillMatched
    from loopool.queue.winner_stays import WinnerStays

    assert "matched by skill" in ask.house_rules(RuleOptions(), ["Table 1"], SkillMatched(20).describe())
    assert "20 minutes" in ask.house_rules(RuleOptions(), ["Table 1"], SkillMatched(20).describe())
    rules = ask.house_rules(RuleOptions(), ["Table 1"], WinnerStays(4).describe())
    assert "at most 4 games in a row" in rules and "matched by skill" not in rules
    assert "3 minutes to check in" in rules  # the check-in rule stays whatever the strategy


def test_the_prompt_is_built_from_the_states_queue_rules_and_not_from_a_constant(tmp_path):
    from ..llm.helpers import FakeModel, client

    rt = runtime(tmp_path)
    model = FakeModel("ok")
    rt.perform("queue_save", {"strategy": "round_robin"})
    ask.answer(client(model), "how does the queue work?", rt.state(), rt.options)
    system = model.systems()[0]
    assert (
        "in the order they joined" in system
        and "matched by skill" not in system
        and "Winner stays on" not in system
    )
