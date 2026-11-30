"""Glicko-2 against the paper's own worked example, and the properties a rating system must have."""

from __future__ import annotations

import math

import pytest

from loopool.ratings import glicko2 as gl
from loopool.ratings.glicko2 import GlickoConfig, Rating

# Glickman, "Example of the Glicko-2 system" (glicko.net/glicko/glicko2.pdf): a player rated 1500, RD 200, volatility 0.06
# plays three opponents in one period (wins against the first, loses to the other two).
PLAYER = Rating(1500, 200, 0.06)
OPPONENTS = [(Rating(1400, 30), 1.0), (Rating(1550, 100), 0.0), (Rating(1700, 300), 0.0)]


def test_the_published_worked_example():
    r = gl.update(PLAYER, OPPONENTS)
    assert r.rating == pytest.approx(1464.06, abs=0.01)
    assert r.rd == pytest.approx(151.52, abs=0.01)
    assert r.vol == pytest.approx(0.05999, abs=0.00001)


def test_the_example_with_a_different_tau_moves_only_what_it_should():
    """tau only governs how far the volatility may move; the rating and RD barely change in this example."""
    steady = gl.update(PLAYER, OPPONENTS, GlickoConfig(tau=0.2))
    loose = gl.update(PLAYER, OPPONENTS, GlickoConfig(tau=1.2))
    assert abs(loose.vol - 0.06) > abs(steady.vol - 0.06)
    assert steady.rating == pytest.approx(1464.06, abs=0.2) and loose.rating == pytest.approx(
        1464.06, abs=0.5
    )


def test_the_volatility_root_agrees_with_a_plain_bisection():
    """The Illinois solver against a different method on the same equation, over a spread of surprising and ordinary results."""
    cfg = gl.DEFAULT
    for rating, rd, vol, opp, score in [
        (1500, 350, 0.06, Rating(1500, 350), 1.0),
        (1500, 60, 0.06, Rating(1900, 60), 1.0),  # a big upset: volatility should rise
        (1800, 60, 0.06, Rating(1200, 60), 0.0),  # a huge upset the other way
        (1500, 60, 0.06, Rating(1500, 60), 0.0),
        (1500, 45, 0.02, Rating(1300, 100), 1.0),
        (1650, 120, 0.09, Rating(1650, 30), 0.0),
    ]:
        r = Rating(rating, rd, vol)
        mu, phi = (rating - 1500) / gl.SCALE, rd / gl.SCALE
        mu_j, phi_j = (opp.rating - 1500) / gl.SCALE, opp.rd / gl.SCALE
        e = gl.expected(mu, mu_j, phi_j)
        v = 1 / (gl.g(phi_j) ** 2 * e * (1 - e))
        delta = v * gl.g(phi_j) * (score - e)
        a, tau2 = math.log(vol**2), cfg.tau**2

        def f(x, phi=phi, v=v, delta=delta, a=a, tau2=tau2):
            ex = math.exp(x)
            return ex * (delta**2 - phi**2 - v - ex) / (2 * (phi**2 + v + ex) ** 2) - (x - a) / tau2

        lo, hi = a - 12, a + 12
        assert f(lo) > 0 > f(hi)
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        expect = math.exp((lo + hi) / 4)  # sigma' = exp(x/2), x = ln sigma'^2
        got = gl.update(r, [(opp, score)])
        assert got.vol == pytest.approx(expect, rel=1e-4)
        # and the steps after it, written out again from the paper with the bisected volatility
        phi_star = math.sqrt(phi**2 + expect**2)
        phi_new = 1 / math.sqrt(1 / phi_star**2 + 1 / v)
        mu_new = mu + phi_new**2 * gl.g(phi_j) * (score - e)
        assert got.rd == pytest.approx(max(30, phi_new * gl.SCALE), rel=1e-4)
        assert got.rating == pytest.approx(1500 + mu_new * gl.SCALE, rel=1e-6)


# ------------------------------------------------------------------ one game between two players
def test_a_win_raises_the_winner_and_lowers_the_loser_and_both_become_surer():
    w, lo = gl.rate_game(Rating(1500, 350, 0.06), Rating(1500, 350, 0.06))
    assert w.rating > 1500 > lo.rating and w.rd < 350 and lo.rd < 350
    assert w.rating - 1500 == pytest.approx(1500 - lo.rating)  # equal players: the points are conserved


def test_the_first_game_of_two_new_players_worked_out_by_hand():
    """phi = 2.0149, g = 0.6690, E = 0.5, v = 1/(g^2 * 0.25) = 8.936, so phi' = 1/sqrt(1/phi*^2 + 1/v) = 1.6714
    (RD 290.3) and mu' = phi'^2 * g * 0.5 = 0.9344 (+162.3 points)."""
    w, lo = gl.rate_game(Rating(), Rating())
    assert w.rating == pytest.approx(1662.3, abs=0.1) and lo.rating == pytest.approx(1337.7, abs=0.1)
    assert w.rd == pytest.approx(290.3, abs=0.1) and lo.rd == pytest.approx(290.3, abs=0.1)


def test_an_upset_moves_ratings_more_than_the_expected_result():
    strong, weak = Rating(1800, 60, 0.06), Rating(1400, 60, 0.06)
    expected_w, _ = gl.rate_game(strong, weak)
    upset_w, upset_l = gl.rate_game(weak, strong)
    assert upset_w.rating - 1400 > 5 * (expected_w.rating - 1800)
    assert 1800 - upset_l.rating > 5 * (1400 - gl.rate_game(strong, weak)[1].rating)


def test_an_established_player_moves_less_than_a_new_one_against_the_same_opponent():
    opp = Rating(1500, 60, 0.06)
    new, _ = gl.rate_game(Rating(1500, 350, 0.06), opp)
    old, _ = gl.rate_game(Rating(1500, 60, 0.06), opp)
    assert new.rating - 1500 > 3 * (old.rating - 1500)


def test_playing_a_new_player_moves_you_less_than_playing_an_established_one():
    """An opponent we know little about says less about you (g(phi) < 1)."""
    unknown, known = Rating(1500, 350, 0.06), Rating(1500, 50, 0.06)
    vs_unknown = gl.rate_game(Rating(1500, 60, 0.06), unknown)[0].rating - 1500
    vs_known = gl.rate_game(Rating(1500, 60, 0.06), known)[0].rating - 1500
    assert 0 < vs_unknown < vs_known


def test_both_players_are_updated_from_what_they_were_before_the_game():
    a, b = Rating(1700, 80, 0.06), Rating(1500, 200, 0.06)
    w1, l1 = gl.rate_game(a, b)
    assert w1 == gl.update(a, [(b, 1.0)]) and l1 == gl.update(b, [(a, 0.0)])


def test_rd_never_falls_below_the_floor():
    r = Rating(1500, 31, 0.06)
    for _ in range(60):
        r, _ = gl.rate_game(r, Rating(1500, 31, 0.06))
    assert r.rd >= gl.DEFAULT.min_rd - 1e-9
    assert gl.update(Rating(1500, 30, 0.06), [(Rating(1500, 30), 1.0)], GlickoConfig(min_rd=30)).rd >= 30


# ------------------------------------------------------------------ time away
def test_idle_time_grows_rd_by_the_papers_formula_and_never_past_the_start():
    r = Rating(1500, 60, 0.06)
    phi = 60 / gl.SCALE
    assert gl.inflate(r, 10).rd == pytest.approx(math.sqrt(phi**2 + 10 * 0.06**2) * gl.SCALE)
    assert gl.inflate(r, 10).rating == 1500 and gl.inflate(r, 10).vol == 0.06
    assert gl.inflate(r, 1e9).rd == pytest.approx(350)
    assert gl.inflate(r, 0) is r and gl.inflate(r, -5) is r


def test_a_period_with_no_games_is_one_period_of_inflation():
    r = Rating(1620, 80, 0.07)
    assert gl.update(r, []) == gl.inflate(r, 1.0)


def test_a_player_back_after_a_long_absence_moves_more_than_one_who_played_yesterday():
    opp = Rating(1500, 60, 0.06)
    away, _ = gl.rate_game(Rating(1500, 60, 0.06), opp, winner_idle=300)
    daily, _ = gl.rate_game(Rating(1500, 60, 0.06), opp, winner_idle=1)
    assert away.rating > daily.rating


# ------------------------------------------------------------------ predictions and the provisional mark
def test_win_probability_is_a_probability_symmetric_and_even_for_equals():
    a, b = Rating(1650, 80), Rating(1500, 120)
    p = gl.win_probability(a, b)
    assert 0.5 < p < 1 and p + gl.win_probability(b, a) == pytest.approx(1)
    assert gl.win_probability(Rating(1500, 200), Rating(1500, 50)) == pytest.approx(0.5)


def test_uncertainty_pulls_the_prediction_towards_a_coin_toss():
    sure = gl.win_probability(Rating(1700, 40), Rating(1500, 40))
    unsure = gl.win_probability(Rating(1700, 350), Rating(1500, 350))
    assert 0.5 < unsure < sure


def test_win_probability_matches_the_elo_curve_when_the_rds_are_tiny():
    p = gl.win_probability(Rating(1700, 1e-6), Rating(1500, 1e-6))
    assert p == pytest.approx(1 / (1 + 10 ** (-200 / 400)), abs=1e-3)


def test_provisional_while_rd_is_above_110():
    assert gl.is_provisional(Rating(1500, 350)) and gl.is_provisional(Rating(1500, 110.01))
    assert not gl.is_provisional(Rating(1500, 110)) and not gl.is_provisional(Rating(1500, 60))
    assert not gl.is_provisional(Rating(1500, 150), GlickoConfig(provisional_rd=160))  # configurable


def test_how_many_games_until_a_new_player_is_no_longer_provisional():
    """Documented in the plan: a new player alternating results against established opponents settles in ~10 games."""
    r, opp = gl.new_rating(), Rating(1500, 60, 0.06)
    n = 0
    while gl.is_provisional(r):
        r = gl.update(r, [(opp, float(n % 2))])
        n += 1
        assert n < 40
    assert 5 <= n <= 14
