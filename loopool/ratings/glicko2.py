"""Glicko-2, as published by Mark Glickman (http://www.glicko.net/glicko/glicko2.pdf), as pure functions.

A rating is three numbers: the rating itself, its deviation (RD: how unsure we are, in rating points) and its volatility
(how erratic the player's results are). A new player starts at 1500 / 350 / 0.06. Results shrink the RD; time without a
game grows it back (up to the starting 350).

Glicko-2 is defined over "rating periods" in which a player's games are batched. A pool hall rates each game as soon as it
is over, so here every game is its own update, and the time since a player's last game is turned into fractional periods
(`GlickoConfig.period_days`, a day by default) over which their RD is inflated first, as the paper does for players who sat
a period out. Both players of a game are updated from the values they had *before* it.

Nothing here knows about players, tables or the database.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SCALE = 173.7178  # converts between the familiar rating scale and Glicko-2's internal one


@dataclass(frozen=True)
class GlickoConfig:
    tau: float = 0.5  # how fast volatility may change (Glickman suggests 0.3 to 1.2; lower = steadier)
    start_rating: float = 1500.0
    start_rd: float = 350.0
    start_vol: float = 0.06
    provisional_rd: float = 110.0  # still "provisional" while the RD is above this (Lichess's convention)
    min_rd: float = 30.0  # RD never falls below this, so a rating can always still move (a first guess)
    period_days: float = 1.0  # one rating period; idle time inflates RD by this much per period
    epsilon: float = 1e-6  # accuracy of the volatility solution


DEFAULT = GlickoConfig()


@dataclass(frozen=True)
class Rating:
    rating: float = 1500.0
    rd: float = 350.0
    vol: float = 0.06


def new_rating(cfg: GlickoConfig = DEFAULT) -> Rating:
    return Rating(cfg.start_rating, cfg.start_rd, cfg.start_vol)


# ------------------------------------------------------------------ the paper's building blocks
def g(phi: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))


def expected(mu: float, mu_j: float, phi_j: float) -> float:
    """The expected score of a player rated `mu` against one rated `mu_j` with deviation `phi_j` (internal scale)."""
    return 1.0 / (1.0 + math.exp(-g(phi_j) * (mu - mu_j)))


def _volatility(phi: float, vol: float, delta: float, v: float, cfg: GlickoConfig) -> float:
    """Step 5: the new volatility, by the Illinois algorithm the paper gives."""
    a = math.log(vol * vol)
    tau2 = cfg.tau * cfg.tau

    def f(x: float) -> float:
        ex = math.exp(x)
        return ex * (delta * delta - phi * phi - v - ex) / (2.0 * (phi * phi + v + ex) ** 2) - (x - a) / tau2

    big_a = a
    if delta * delta > phi * phi + v:
        big_b = math.log(delta * delta - phi * phi - v)
    else:
        k = 1
        while f(a - k * cfg.tau) < 0:
            k += 1
        big_b = a - k * cfg.tau
    fa, fb = f(big_a), f(big_b)
    while abs(big_b - big_a) > cfg.epsilon:
        c = big_a + (big_a - big_b) * fa / (fb - fa)
        fc = f(c)
        if fc * fb <= 0:
            big_a, fa = big_b, fb
        else:
            fa /= 2.0
        big_b, fb = c, fc
    return math.exp(big_a / 2.0)


# ------------------------------------------------------------------ the operations
def inflate(r: Rating, periods: float, cfg: GlickoConfig = DEFAULT) -> Rating:
    """The RD of a player who has not played for `periods` rating periods: it grows, never past the starting RD."""
    if periods <= 0:
        return r
    phi = r.rd / SCALE
    phi = min(math.sqrt(phi * phi + periods * r.vol * r.vol), cfg.start_rd / SCALE)
    return Rating(r.rating, phi * SCALE, r.vol)


def update(r: Rating, results: list[tuple[Rating, float]], cfg: GlickoConfig = DEFAULT) -> Rating:
    """One rating period: `results` are (the opponent's rating, the score: 1 win, 0.5 draw, 0 loss). With no games the RD
    grows by one period, as the paper says."""
    mu, phi = (r.rating - cfg.start_rating) / SCALE, r.rd / SCALE
    if not results:
        return inflate(r, 1.0, cfg)
    v_inv = 0.0
    delta_sum = 0.0
    for opp, score in results:
        mu_j, phi_j = (opp.rating - cfg.start_rating) / SCALE, opp.rd / SCALE
        gj, ej = g(phi_j), expected(mu, mu_j, phi_j)
        v_inv += gj * gj * ej * (1.0 - ej)
        delta_sum += gj * (score - ej)
    v = 1.0 / v_inv
    delta = v * delta_sum
    vol = _volatility(phi, r.vol, delta, v, cfg)
    phi_star = math.sqrt(phi * phi + vol * vol)
    phi_new = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    mu_new = mu + phi_new * phi_new * delta_sum
    return Rating(
        mu_new * SCALE + cfg.start_rating,
        max(cfg.min_rd, phi_new * SCALE),
        vol,
    )


def rate_game(
    winner: Rating,
    loser: Rating,
    winner_idle: float = 0.0,
    loser_idle: float = 0.0,
    cfg: GlickoConfig = DEFAULT,
) -> tuple[Rating, Rating]:
    """The two players' new ratings after one game. `*_idle` is the time since each last played, in rating periods; their
    RD is inflated by it first, and then each is updated against the other's (inflated) pre-game rating."""
    w, l_ = inflate(winner, winner_idle, cfg), inflate(loser, loser_idle, cfg)
    return update(w, [(l_, 1.0)], cfg), update(l_, [(w, 0.0)], cfg)


def win_probability(a: Rating, b: Rating, cfg: GlickoConfig = DEFAULT) -> float:
    """The chance that `a` beats `b`, with both players' uncertainty folded in (Glickman's match prediction): the same
    rating gap says less when either RD is large, so a new player against a veteran is closer to a coin toss."""
    phi = math.sqrt((a.rd / SCALE) ** 2 + (b.rd / SCALE) ** 2)
    return 1.0 / (1.0 + math.exp(-g(phi) * (a.rating - b.rating) / SCALE))


def is_provisional(r: Rating, cfg: GlickoConfig = DEFAULT) -> bool:
    return r.rd > cfg.provisional_rd
