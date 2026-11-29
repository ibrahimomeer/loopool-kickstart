"""The venue layer against the ORIGINAL engine: the queue, check-in, games with real tickets, results and ratings,
staff actions, undo, accounts, the bar profile and events. `fixtures/old_venue_golden.json` holds the complete public
state the old engine answered with after every request of 14 flows (224 requests), recorded from an empty venue (the old
engine's pretend players are not part of the new system). The Python `handle` must answer identically, with the old Elo
supplied as the rating system (the app itself rates with Glicko-2) and without the seven keys the new screens add, and with the queue set to winner stays on (and the old
phone-side password hash sent as the `password`, which the server now hashes itself)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from loopool.domain.actions import handle
from loopool.domain.rules.types import RuleOptions
from loopool.domain.state import new_venue_state

from .legacy_elo import LegacyElo

# The old engine rated with Elo (tests/domain/legacy_elo.py supplies it here), and its screens did not know about the
# provisional mark, the RD, win chances or starting rating that the rating system adds, nor the queue rules and "next up" lists of the queue
# strategies. Those seven keys are the only difference, and the venue is set to winner stays on (the old behaviour).
OLD_OPTIONS = replace(RuleOptions.legacy(), ratings=LegacyElo())
NEW_KEYS = {"provisional", "rd", "winProb", "startRating", "queueRules", "nextUp", "token"}

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "old_venue_golden.json").read_text())
NOW = GOLDEN["now"]


def without_new_keys(v):
    if isinstance(v, dict):
        return {k: without_new_keys(x) for k, x in v.items() if k not in NEW_KEYS}
    if isinstance(v, list):
        return [without_new_keys(x) for x in v]
    return v


def first_difference(a, b, path="response"):
    """Where two JSON values first differ (for a readable failure)."""
    if type(a) is not type(b) and not (isinstance(a, int | float) and isinstance(b, int | float)):
        return f"{path}: {a!r} != {b!r}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return (
                    f"{path}.{k}: only in {'expected' if k in a else 'actual'}: {(a if k in a else b)[k]!r}"
                )
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}: {a!r} vs {b!r}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: expected {a!r}, got {b!r}"


@pytest.mark.parametrize("scenario", GOLDEN["scenarios"], ids=lambda s: s["name"])
def test_the_python_venue_answers_exactly_like_the_old_engine(scenario):
    s = new_venue_state()
    s.settings = {"queue": {"strategy": "winner_stays", "maxWaitMin": 15}}  # the old engine's queue
    for n, step in enumerate(scenario["steps"], 1):
        params = dict(step["params"])
        if "ticketOf" in params:
            # tickets are named in the flows: a game's id comes from the ticket counter, so the numbers move around
            name = params.pop("ticketOf")
            q = next((x for x in reversed(s.queue) if x.name == name), None)
            params["ticket"] = q.ticket if q else "NONE"
        if (
            "hash" in params
        ):  # the old UI sent a hash of the password; the new server takes the password itself
            params["password"] = params.pop("hash")
        if step["action"] == "shot" and step["event"] is not None:
            params["event"] = json.dumps(step["event"])
        out = handle(s, step["action"], params, NOW + step["at"], OLD_OPTIONS)
        diff = first_difference(step["response"], without_new_keys(json.loads(json.dumps(out.response))))
        assert diff is None, f"{scenario['name']} step {n} ({step['action']} {step['params']}): {diff}"
        assert len(out.notify) == step["notifyCount"], f"step {n}: messages to email"
        finished = json.loads(json.dumps(out.finished)) if out.finished else None
        assert finished == step["finished"], f"step {n}: the finished games"
