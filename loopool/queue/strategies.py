"""The strategies by name, and the venue setting that chooses one.

The setting is plain data kept with the venue: `{"queue": {"strategy": "skill_matched", "maxWaitMin": 15}}`. A missing or
unreadable setting means the default (skill matched, 15 minutes), so an older venue opens in the current default.
"""

from __future__ import annotations

from typing import Any

from .base import QueueStrategy
from .round_robin import RoundRobin
from .skill_matched import SkillMatched
from .winner_stays import WinnerStays

DEFAULT_STRATEGY = "skill_matched"
DEFAULT_MAX_WAIT_MIN = 15
MAX_WAIT_RANGE = (1, 120)  # minutes
DEFAULT_MAX_WINS = 3

NAMES = ("skill_matched", "winner_stays", "round_robin")


def default_settings() -> dict[str, Any]:
    return {"queue": {"strategy": DEFAULT_STRATEGY, "maxWaitMin": DEFAULT_MAX_WAIT_MIN}}


def build(name: str, max_wait_min: int = DEFAULT_MAX_WAIT_MIN) -> QueueStrategy:
    if name == "winner_stays":
        return WinnerStays(DEFAULT_MAX_WINS)
    if name == "round_robin":
        return RoundRobin()
    return SkillMatched(max_wait_min)


def _queue(settings: dict[str, Any] | None) -> dict[str, Any]:
    q = (settings or {}).get("queue")
    return q if isinstance(q, dict) else {}


def max_wait_minutes(settings: dict[str, Any] | None) -> int:
    """The wait limit that is set (kept even while another strategy is chosen, so switching back remembers it)."""
    wait = _queue(settings).get("maxWaitMin")
    ok = (
        isinstance(wait, int)
        and not isinstance(wait, bool)
        and MAX_WAIT_RANGE[0] <= wait <= MAX_WAIT_RANGE[1]
    )
    return wait if ok else DEFAULT_MAX_WAIT_MIN


def from_settings(settings: dict[str, Any] | None) -> QueueStrategy:
    name = _queue(settings).get("strategy")
    return build(name if name in NAMES else DEFAULT_STRATEGY, max_wait_minutes(settings))


def choices() -> list[dict[str, str]]:
    return [{"id": n, "label": build(n).label, "about": build(n).about} for n in NAMES]


def validate(
    strategy: Any, max_wait_min: Any = None, current: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The new queue setting from what a bar app sent, or a ValueError with a message for the person. A missing
    maxWaitMin keeps the current one."""
    if strategy not in NAMES:
        raise ValueError("Choose winner stays on, round robin or skill matched.")
    keep = (current or {}).get("queue", {}).get("maxWaitMin", DEFAULT_MAX_WAIT_MIN)
    if max_wait_min in (None, ""):
        wait = keep
    else:
        try:
            wait = int(str(max_wait_min).strip())
        except ValueError:
            raise ValueError("The wait limit is a whole number of minutes.") from None
        if not MAX_WAIT_RANGE[0] <= wait <= MAX_WAIT_RANGE[1]:
            raise ValueError(
                f"The wait limit is between {MAX_WAIT_RANGE[0]} and {MAX_WAIT_RANGE[1]} minutes."
            )
    return {"queue": {"strategy": strategy, "maxWaitMin": wait}}
