"""Measured game lengths, and the shrinking of their average towards the old guess."""

from __future__ import annotations

import pytest

from loopool.queue import eta

T0 = 1_700_000_000_000
MIN = 60_000


def test_with_no_games_recorded_the_average_is_the_old_guess():
    assert [eta.average_minutes({}, g) for g in ("8-ball", "9-ball", "10-ball")] == [14, 11, 12]
    assert eta.average_minutes({}, "snooker") == 14  # an unknown type uses the 8-ball guess


def test_a_few_games_move_the_average_a_little_and_many_games_move_it_a_lot():
    three = {"8-ball": [20.0, 20.0, 20.0]}
    assert eta.average_minutes(three, "8-ball") == pytest.approx((3 * 14 + 60) / 6)  # 17: half way
    many = {"8-ball": [30.0] * 20}
    assert eta.average_minutes(many, "8-ball") == pytest.approx(
        (42 + 600) / 23
    )  # 27.9: mostly what was measured
    one_short = {"8-ball": [5.0]}
    assert 10 < eta.average_minutes(one_short, "8-ball") < 14


def test_the_types_are_kept_apart():
    d = {"9-ball": [5.0] * 10}
    assert eta.average_minutes(d, "8-ball") == 14 and eta.average_minutes(d, "9-ball") < 11


def test_a_finished_game_is_recorded_with_its_length_in_minutes():
    d = {}
    assert eta.record_duration(d, "8-ball", T0, T0 + 17 * MIN + 30_000) and d == {"8-ball": [17.5]}


@pytest.mark.parametrize("minutes", [0, 0.5, 1.99, 120.5, 500])
def test_games_that_cannot_be_real_games_are_not_recorded(minutes):
    d = {}
    assert not eta.record_duration(d, "8-ball", T0, T0 + int(minutes * MIN)) and d == {}


def test_the_edges_count():
    d = {}
    assert eta.record_duration(d, "8-ball", T0, T0 + 2 * MIN) and eta.record_duration(
        d, "8-ball", T0, T0 + 120 * MIN
    )


def test_only_the_last_twenty_games_of_a_type_are_kept():
    d = {}
    for i in range(1, 31):
        eta.record_duration(d, "9-ball", T0, T0 + (i + 2) * MIN)
    assert len(d["9-ball"]) == 20 and d["9-ball"][0] == 13 and d["9-ball"][-1] == 32
