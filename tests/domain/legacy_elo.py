"""The OLD rating arithmetic (Elo with a margin factor and a shot-score bonus), kept in the tests only.

The golden tests prove the port of everything else in the venue (queue, tables, results, staff actions, undo) against
recordings of the original engine, and those recordings contain Elo ratings. This class lets them still run: it is a
`RatingSystem` that does exactly what the old `finishGame` did. It is not used by the app, which rates with Glicko-2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loopool.domain.rules.types import group_of, js_round
from loopool.ratings.system import GameFacts


@dataclass(frozen=True)
class LegacyElo:
    def start_fields(self) -> dict[str, Any]:
        return {"rating": 1200.0, "rd": 0.0, "vol": 0.0, "rated_at": None}

    def start_rating(self) -> int:
        return 1200

    def display(self, p: Any) -> int:
        return int(p.rating)

    def deviation(self, p: Any, now: int) -> None:
        return None

    def provisional(self, p: Any, now: int) -> bool:
        return False

    def win_probability(self, a: Any, b: Any, now: int) -> None:
        return None

    def describe(self) -> str:
        return ""

    def rate_game(self, winner: Any, loser: Any, facts: GameFacts, now: int) -> tuple[int, int]:
        g = facts.game
        loser_left = 0
        if g.mode == "camera" and g.game_type == "8-ball":
            lg = g.groups.get(facts.lose_side)
            loser_left = len([b for b in g.on_table if group_of(b) == lg]) if lg else 7
        e = 1 / (1 + 10 ** ((loser.rating - winner.rating) / 400))
        mult = 1 + 0.05 * max(0, min(7, loser_left or 0))

        def perf(side: str) -> float:
            scores = [
                x.measured["score"] for x in g.shots if x.side == side and x.measured.get("score") is not None
            ]
            return sum(scores) / len(scores) if scores else 50.0

        def bonus(v: float) -> float:
            return max(-5.0, min(5.0, (v - 50) / 10))

        def k(p: Any) -> int:
            return 48 if (p.w + p.l) < 5 else 32

        delta = js_round(k(winner) * (1 - e) * mult + bonus(perf(facts.win_side)))
        loss_delta = js_round(-k(loser) * (1 - e) * mult + bonus(perf(facts.lose_side)))
        winner.rating += delta
        loser.rating += loss_delta
        return delta, loss_delta
