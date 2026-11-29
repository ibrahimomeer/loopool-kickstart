"""The rating system as the venue uses it: what a new player starts with, what a finished game does to the two players,
what the screens show (rating, "provisional", win chances), and a sentence for the house rules.

`Glicko2System` is the system. The venue holds one (`RuleOptions.ratings`) and only ever talks to this interface, so a
test (or a later change) can supply another without the queue, the actions or the screens knowing. A player is any object
with `rating`, `rd`, `vol`, `rated_at`, `w` and `l` (the venue's `Player`); this module does not import the venue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from . import glicko2 as gl
from .scale import display

MS_PER_DAY = 86_400_000


@dataclass(frozen=True)
class GameFacts:
    """What a finished game offers a rating system besides who won: the game itself and which side won."""

    game: Any
    win_side: str
    lose_side: str


class RatingSystem(Protocol):
    def start_fields(self) -> dict[str, Any]: ...
    def start_rating(self) -> int: ...
    def display(self, player: Any) -> int: ...
    def deviation(self, player: Any, now: int) -> int | None: ...
    def provisional(self, player: Any, now: int) -> bool: ...
    def win_probability(self, a: Any, b: Any, now: int) -> float | None: ...
    def rate_game(self, winner: Any, loser: Any, facts: GameFacts, now: int) -> tuple[int, int]: ...
    def describe(self) -> str: ...


@dataclass(frozen=True)
class Glicko2System:
    cfg: gl.GlickoConfig = gl.DEFAULT

    # ---- a new player
    def start_fields(self) -> dict[str, Any]:
        return {
            "rating": self.cfg.start_rating,
            "rd": self.cfg.start_rd,
            "vol": self.cfg.start_vol,
            "rated_at": None,
        }

    def start_rating(self) -> int:
        return display(self.cfg.start_rating)

    # ---- reading a player
    def _stored(self, p: Any) -> gl.Rating:
        return gl.Rating(p.rating, p.rd, p.vol)

    def _idle(self, p: Any, now: int) -> float:
        """The time since the player's last rated game, in rating periods (0 for a player who has not played one)."""
        if p.rated_at is None:
            return 0.0
        return max(0.0, (now - p.rated_at) / (self.cfg.period_days * MS_PER_DAY))

    def current(self, p: Any, now: int) -> gl.Rating:
        """The player's rating as of `now`: the stored one with the time away folded into the RD."""
        return gl.inflate(self._stored(p), self._idle(p, now), self.cfg)

    def display(self, p: Any) -> int:
        return display(p.rating)

    def deviation(self, p: Any, now: int) -> int:
        return display(self.current(p, now).rd)

    def provisional(self, p: Any, now: int) -> bool:
        return gl.is_provisional(self.current(p, now), self.cfg)

    def win_probability(self, a: Any, b: Any, now: int) -> float:
        return gl.win_probability(self.current(a, now), self.current(b, now), self.cfg)

    # ---- a finished game
    def rate_game(self, winner: Any, loser: Any, facts: GameFacts, now: int) -> tuple[int, int]:
        """Update both players from the values they had before the game; returns the two displayed changes."""
        before = self.display(winner), self.display(loser)
        w, lo = gl.rate_game(
            self._stored(winner),
            self._stored(loser),
            self._idle(winner, now),
            self._idle(loser, now),
            self.cfg,
        )
        for p, r in ((winner, w), (loser, lo)):
            p.rating, p.rd, p.vol, p.rated_at = r.rating, r.rd, r.vol, now
        return self.display(winner) - before[0], self.display(loser) - before[1]

    def describe(self) -> str:
        c = self.cfg
        return (
            f"- Skill ratings (Glicko-2): everyone starts at {self.start_rating()}. Only rated games change them. "
            "Beating a higher-rated player is worth more than beating a lower-rated one, and how much a game moves you also "
            f"depends on how sure the system is of your rating: a new rating is marked provisional (the system is still unsure) "
            f"until it has settled, usually after about ten rated games, and a rating you have not used for a long time becomes "
            f"less sure again. Provisional means the number is still moving fast, not that you are bad. (Provisional while the "
            f"uncertainty is above {round(c.provisional_rd)} points.)"
        )
