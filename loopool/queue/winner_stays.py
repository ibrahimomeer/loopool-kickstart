"""Winner stays on: the classic pub rule, and what the old system did.

The winner keeps the table and plays the next name on the board, up to `max_wins` games in a row while anybody is
waiting; then the table goes to the next two names. Names are taken in the order they joined.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .base import Seated, Waiter


@dataclass(frozen=True)
class WinnerStays:
    max_wins: int | None = 3
    name = "winner_stays"
    label = "Winner stays on"
    about = "The winner keeps the table and plays the next name on the board, up to a few games in a row."
    keeps_winner = True

    def choose(self, waiting: Sequence[Waiter], need: int, seated: Seated | None, now: int) -> list[str]:
        return [w.ticket for w in waiting[: max(0, need)]]

    def describe(self) -> str:
        return (
            f"- Winner stays on. A table holder can win at most {self.max_wins} games in a row while people are waiting, "
            "then the table goes to the next players. Names are called in the order they joined."
        )
