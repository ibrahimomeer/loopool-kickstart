"""How long games really take, kept per game type, and the waiting time that follows from it.

The old system guessed 14, 11 and 12 minutes for 8-, 9- and 10-ball for ever. Here the length of every finished game is
recorded (the last 20 of each type) and the average used for the estimate is *shrunk towards the old guess*: with no
games recorded it is the guess, with a few it is mostly the guess, with twenty it is mostly what was measured. A game
that lasted under two minutes (a staff mistake, or a test) or over two hours is not a real game and is not recorded.
"""

from __future__ import annotations

DEFAULT_MINUTES = {"8-ball": 14.0, "9-ball": 11.0, "10-ball": 12.0}
KEEP = 20  # games remembered per type
SHRINK = 3  # the guess counts as this many games
MIN_GAME_MIN, MAX_GAME_MIN = 2.0, 120.0
MS_PER_MIN = 60_000


def record_duration(durations: dict[str, list[float]], game_type: str, started_at: int, now: int) -> bool:
    """Remember how long a finished game took. Returns False if it was not a real game."""
    minutes = (now - started_at) / MS_PER_MIN
    if not MIN_GAME_MIN <= minutes <= MAX_GAME_MIN:
        return False
    seen = durations.setdefault(game_type, [])
    seen.append(round(minutes, 2))
    del seen[:-KEEP]
    return True


def average_minutes(durations: dict[str, list[float]], game_type: str) -> float:
    guess = DEFAULT_MINUTES.get(game_type, DEFAULT_MINUTES["8-ball"])
    seen = durations.get(game_type) or []
    return (SHRINK * guess + sum(seen)) / (SHRINK + len(seen))
