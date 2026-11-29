"""What a queue strategy is given and what it answers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Waiter:
    """A player waiting for a table that can take them. `waiting` lists are always in the order the players joined."""

    ticket: str
    joined_at: int  # epoch ms
    rating: float


@dataclass(frozen=True)
class Seated:
    """A player already called to the table and waiting there for an opponent."""

    rating: float


class QueueStrategy(Protocol):
    name: str  # the id stored in the venue settings
    label: str  # what the bar app calls it
    about: str  # one line for the bar app
    keeps_winner: bool  # does the winner of a game stay at the table for the next one?
    max_wins: int | None  # (winner stays on) the most games in a row, while others wait; None: no such rule

    def choose(self, waiting: Sequence[Waiter], need: int, seated: Seated | None, now: int) -> list[str]:
        """The tickets to call for `need` open seats (1 or 2), best first; fewer if not enough are waiting. `seated` is
        the player already at the table when only one seat is open."""
        ...

    def describe(self) -> str:
        """The rule in words, for the house rules the AI referee is given."""
        ...
