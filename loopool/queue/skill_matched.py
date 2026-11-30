"""Skill matched: pair the waiting players whose ratings are closest, but never keep anybody waiting too long.

When a table needs two players, the pair with the smallest rating gap among the waiting is called (ties go to whoever
joined first). When it needs one (someone is already there), the waiting player closest in rating to them is called.
The cap is what keeps this fair: once the player who has waited longest has waited `max_wait_min` minutes, they are
called next whatever their rating, with the closest-rated opponent available. Both players leave the table when the game
is over, so every game is a fresh match-up.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .base import Seated, Waiter

MIN_MS = 60_000


@dataclass(frozen=True)
class SkillMatched:
    max_wait_min: int = 15
    max_wins: int | None = None
    name = "skill_matched"
    label = "Skill matched"
    about = "Players with the closest ratings are matched; nobody waits longer than the wait limit."
    keeps_winner = False

    @property
    def max_wait_ms(self) -> int:
        return self.max_wait_min * MIN_MS

    def choose(self, waiting: Sequence[Waiter], need: int, seated: Seated | None, now: int) -> list[str]:
        if need <= 0 or not waiting:
            return []
        if need == 1:
            return [self._opponent(waiting, seated.rating if seated else None, now).ticket]
        if len(waiting) == 1:
            return [waiting[0].ticket]
        oldest = waiting[0]
        if (
            now - oldest.joined_at >= self.max_wait_ms
        ):  # the cap: the longest waiter plays next, whoever that is
            rest = waiting[1:]
            other = min(enumerate(rest), key=lambda iw: (abs(iw[1].rating - oldest.rating), iw[0]))[1]
            return [oldest.ticket, other.ticket]
        best: tuple[float, int, int] | None = None
        for i in range(len(waiting)):
            for j in range(i + 1, len(waiting)):
                key = (abs(waiting[i].rating - waiting[j].rating), i + j, i)
                if best is None or key < best:
                    best = key
        assert best is not None
        _, _, i = best
        j = best[1] - i
        return [waiting[i].ticket, waiting[j].ticket]

    def _opponent(self, waiting: Sequence[Waiter], rating: float | None, now: int) -> Waiter:
        oldest = waiting[0]
        if rating is None or now - oldest.joined_at >= self.max_wait_ms:
            return oldest
        return min(enumerate(waiting), key=lambda iw: (abs(iw[1].rating - rating), iw[0]))[1]

    def describe(self) -> str:
        return (
            "- Players are matched by skill: when a table is free, the two waiting players whose ratings are closest play each "
            f"other. Nobody waits more than {self.max_wait_min} minutes for that: after that, the player who has waited longest "
            "is matched with the closest-rated player available. When a game is over both players leave the table; put your "
            "name back on the board to play again."
        )
