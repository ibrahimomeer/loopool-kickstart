"""Round robin: everyone takes a turn, in the order they joined.

When a table is free the next two names on the board play each other, and when the game is over both leave the table
(they put their name back on the board to play again). Nobody keeps a table.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .base import Seated, Waiter


@dataclass(frozen=True)
class RoundRobin:
    max_wins: int | None = None
    name = "round_robin"
    label = "Round robin"
    about = (
        "Everyone takes a turn in the order they joined: the next two names play, then both go to the back."
    )
    keeps_winner = False

    def choose(self, waiting: Sequence[Waiter], need: int, seated: Seated | None, now: int) -> list[str]:
        return [w.ticket for w in waiting[: max(0, need)]]

    def describe(self) -> str:
        return (
            "- Everyone plays in the order they joined: when a table is free, the next two names on the board play each other. "
            "When the game is over both players leave the table; put your name back on the board to play again."
        )
