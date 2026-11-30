"""The three queue strategies, as pure functions of the waiting players: who is called for the open seats."""

from __future__ import annotations

import random

import pytest

from loopool.queue import strategies
from loopool.queue.base import Seated, Waiter
from loopool.queue.round_robin import RoundRobin
from loopool.queue.skill_matched import SkillMatched
from loopool.queue.winner_stays import WinnerStays

NOW = 10_000_000
MIN = 60_000


def line(*ratings, waited=None):
    """Waiting players A, B, C ... in the order they joined, with the given ratings; `waited` is minutes waited by each."""
    waited = waited or [1] * len(ratings)
    return [
        Waiter(chr(65 + i), NOW - int(w * MIN), r)
        for i, (r, w) in enumerate(zip(ratings, waited, strict=True))
    ]


# ------------------------------------------------------------------ the two that go by the order of joining
@pytest.mark.parametrize("strategy", [WinnerStays(3), RoundRobin()])
def test_the_fifo_strategies_take_the_first_names_whatever_their_ratings(strategy):
    w = line(1900, 1100, 1500, 1495)
    assert strategy.choose(w, 2, None, NOW) == ["A", "B"]
    assert strategy.choose(w, 1, Seated(1500), NOW) == [
        "A"
    ]  # not the 1495 who is closest to the player at the table
    assert strategy.choose(w[:1], 2, None, NOW) == ["A"]  # an odd player out is called alone
    assert strategy.choose([], 2, None, NOW) == [] and strategy.choose(w, 0, None, NOW) == []


def test_only_winner_stays_keeps_the_winner_and_has_a_cap():
    assert (WinnerStays().keeps_winner, WinnerStays().max_wins) == (True, 3)
    assert (RoundRobin().keeps_winner, RoundRobin().max_wins) == (False, None)
    assert (SkillMatched().keeps_winner, SkillMatched().max_wins) == (False, None)


# ------------------------------------------------------------------ skill matched: a table with two open seats
def test_the_pair_with_the_closest_ratings_is_called_in_the_order_they_joined():
    w = line(
        1500, 1900, 1530, 1100, 1880
    )  # 1900 and 1880 are 20 apart: the closest pair (1500 and 1530 are 30)
    assert SkillMatched().choose(w, 2, None, NOW) == ["B", "E"]


def test_with_an_odd_number_waiting_the_odd_one_out_waits():
    w = line(1500, 1700, 1510)
    assert SkillMatched().choose(w, 2, None, NOW) == ["A", "C"]  # B, the outlier, is left for the next round


def test_equal_gaps_go_to_whoever_joined_first():
    w = line(1500, 1600, 1700, 1800)  # every neighbouring pair is 100 apart
    assert SkillMatched().choose(w, 2, None, NOW) == ["A", "B"]
    assert SkillMatched().choose(line(1500, 1500, 1500), 2, None, NOW) == ["A", "B"]


def test_a_lone_waiting_player_is_called_alone():
    assert SkillMatched().choose(line(1500), 2, None, NOW) == ["A"]


def test_nobody_waiting_calls_nobody():
    assert (
        SkillMatched().choose([], 2, None, NOW) == []
        and SkillMatched().choose([], 1, Seated(1500), NOW) == []
    )
    assert SkillMatched().choose(line(1500, 1600), 0, None, NOW) == []


# ------------------------------------------------------------------ the wait limit
def test_after_the_wait_limit_the_longest_waiting_player_plays_next_with_the_closest_rating():
    # A has waited 15 minutes and is 500 below the rest; the closest pair would be C and D, but the limit wins.
    w = line(1000, 1500, 1800, 1801, waited=[15, 9, 5, 4])
    assert SkillMatched(15).choose(w, 2, None, NOW) == ["A", "B"]  # B is closest to A


def test_one_minute_before_the_limit_the_closest_pair_still_wins():
    w = line(1000, 1500, 1800, 1801, waited=[14.9, 9, 5, 4])
    assert SkillMatched(15).choose(w, 2, None, NOW) == ["C", "D"]


def test_the_limit_is_a_setting():
    w = line(1000, 1500, 1800, 1801, waited=[6, 5, 4, 3])
    assert SkillMatched(5).choose(w, 2, None, NOW) == ["A", "B"] and SkillMatched(7).choose(
        w, 2, None, NOW
    ) == ["C", "D"]


def test_with_two_players_over_the_limit_the_longest_waiter_is_the_one_guaranteed_a_game():
    w = line(1000, 2000, 1999, waited=[30, 25, 20])
    assert SkillMatched(15).choose(w, 2, None, NOW) == [
        "A",
        "C",
    ]  # A, who waited longest, with the rating closest to theirs


# ------------------------------------------------------------------ one open seat
def test_the_opponent_closest_in_rating_to_the_player_at_the_table_is_called():
    w = line(1100, 1950, 1620, 1700)
    assert SkillMatched().choose(w, 1, Seated(1650), NOW) == ["C"]  # |1620-1650| = 30, |1700-1650| = 50


def test_equal_distance_goes_to_whoever_joined_first():
    assert SkillMatched().choose(line(1400, 1600), 1, Seated(1500), NOW) == ["A"]


def test_the_wait_limit_overrides_the_match_when_filling_one_seat():
    w = line(1100, 1500, waited=[20, 3])
    assert SkillMatched(15).choose(w, 1, Seated(1500), NOW) == ["A"]
    assert SkillMatched(30).choose(w, 1, Seated(1500), NOW) == ["B"]


def test_without_knowing_who_is_at_the_table_the_oldest_is_called():
    assert SkillMatched().choose(line(1100, 1500), 1, None, NOW) == ["A"]


# ------------------------------------------------------------------ properties over many random queues
def random_queue(rng: random.Random, n: int) -> list[Waiter]:
    t = NOW - 30 * MIN
    out = []
    for i in range(n):
        t += rng.randint(0, 6 * MIN)
        out.append(Waiter(f"T{i}", t, rng.gauss(1500, 250)))
    return out


def test_whatever_the_queue_the_answer_is_distinct_waiting_players_and_the_right_number():
    rng = random.Random(1)
    for _ in range(300):
        w = random_queue(rng, rng.randint(0, 12))
        need = rng.choice([1, 2])
        seated = Seated(rng.gauss(1500, 250)) if need == 1 and rng.random() < 0.8 else None
        got = SkillMatched(rng.choice([5, 15, 60])).choose(w, need, seated, NOW)
        assert (
            len(got) == min(need, len(w)) and len(set(got)) == len(got) and set(got) <= {x.ticket for x in w}
        )


def test_a_player_who_has_waited_past_the_limit_is_always_in_the_next_call():
    rng = random.Random(2)
    for _ in range(300):
        w = random_queue(rng, rng.randint(1, 12))
        s = SkillMatched(15)
        for need, seated in ((2, None), (1, Seated(rng.gauss(1500, 250)))):
            got = s.choose(w, need, seated, NOW)
            if NOW - w[0].joined_at >= 15 * MIN:
                assert w[0].ticket in got


def test_skill_matching_makes_much_closer_games_than_taking_the_names_in_order():
    rng = random.Random(3)
    skill_gaps, fifo_gaps = [], []
    for _ in range(300):
        w = random_queue(rng, 8)
        for strategy, gaps in (
            (SkillMatched(10_000), skill_gaps),
            (RoundRobin(), fifo_gaps),
        ):  # (no cap in play)
            a, b = (next(x for x in w if x.ticket == t).rating for t in strategy.choose(w, 2, None, NOW))
            gaps.append(abs(a - b))
    assert sum(skill_gaps) / len(skill_gaps) < 0.35 * sum(fifo_gaps) / len(fifo_gaps)


def test_the_choice_does_not_depend_on_anything_but_its_inputs():
    w = line(1500, 1900, 1530, 1100, 1880)
    assert SkillMatched().choose(w, 2, None, NOW) == SkillMatched().choose(list(w), 2, None, NOW)


# ------------------------------------------------------------------ the settings and the registry
def test_the_default_is_skill_matched_with_a_15_minute_limit():
    assert strategies.default_settings() == {"queue": {"strategy": "skill_matched", "maxWaitMin": 15}}
    assert strategies.from_settings(None) == SkillMatched(15) == strategies.from_settings({})


def test_a_setting_chooses_the_strategy_and_the_limit():
    assert isinstance(strategies.from_settings({"queue": {"strategy": "winner_stays"}}), WinnerStays)
    assert isinstance(
        strategies.from_settings({"queue": {"strategy": "round_robin", "maxWaitMin": 3}}), RoundRobin
    )
    assert strategies.from_settings(
        {"queue": {"strategy": "skill_matched", "maxWaitMin": 40}}
    ) == SkillMatched(40)


@pytest.mark.parametrize(
    "junk",
    [{"queue": "nope"}, {"queue": {"strategy": "chaos"}}, {"queue": {"strategy": "skill_matched", "maxWaitMin": "x"}},
     {"queue": {"strategy": "skill_matched", "maxWaitMin": 0}}, {"queue": {"strategy": "skill_matched", "maxWaitMin": 999}},
     {"queue": {"strategy": "skill_matched", "maxWaitMin": True}}, {"queue": None}, {"other": 1}],
)  # fmt: skip
def test_a_damaged_setting_falls_back_to_the_defaults_instead_of_breaking_the_queue(junk):
    assert strategies.from_settings(junk) == SkillMatched(15)


def test_validating_what_a_bar_app_sends():
    ok = strategies.validate("round_robin", "20")
    assert ok == {"queue": {"strategy": "round_robin", "maxWaitMin": 20}}
    keep = strategies.validate("skill_matched", None, {"queue": {"strategy": "x", "maxWaitMin": 25}})
    assert keep["queue"]["maxWaitMin"] == 25  # a missing limit keeps the current one
    for bad_strategy in ("", None, "fifo", 3):
        with pytest.raises(ValueError, match="winner stays on, round robin or skill matched"):
            strategies.validate(bad_strategy)
    for bad_wait in ("abc", "0", "121", "-5", "1.5"):
        with pytest.raises(ValueError, match="wait limit"):
            strategies.validate("skill_matched", bad_wait)


def test_every_strategy_says_what_it_is_and_describes_its_rule_for_the_referee():
    ids = [c["id"] for c in strategies.choices()]
    assert ids == ["skill_matched", "winner_stays", "round_robin"]
    assert all(c["label"] and c["about"] for c in strategies.choices())
    assert (
        "at most 3 games in a row" in WinnerStays(3).describe()
        and "at most 5 games" in WinnerStays(5).describe()
    )
    assert "closest" in SkillMatched(20).describe() and "20 minutes" in SkillMatched(20).describe()
    assert "order they joined" in RoundRobin().describe()
