"""The Python rules engine against the ORIGINAL engine.

`fixtures/old_engine_golden.json` was recorded by running the old `engine.js` (see `fixtures/generate_golden.js`) on
27 games: the demo's scripted 14-shot game with a break, a scratch, a low-confidence shot, ball in hand and the 8,
the 8-ball cases (open table, groups, wrong group, the 8 early / legal / on a foul), 9- and 10-ball, staff actions,
and undo. Each step records what the old engine answered and the game it left behind. With `RuleOptions.legacy()`
(no no-rail foul, no lowest-ball rule, the 8 lost on the break) the port must match all of it, step by step.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from loopool.domain.rules.engine import GameSession, new_game, side_by_name
from loopool.domain.rules.types import Finished, RuleError, RuleOptions, ShotInput

FIXTURE = Path(__file__).parent / "fixtures" / "old_engine_golden.json"
GOLDEN = json.loads(FIXTURE.read_text())
NOW, TICK = GOLDEN["now"], GOLDEN["tickMs"]
COMPARED = ["mode", "gameType", "turn", "groups", "onTable", "positions", "lastShot", "shots", "review", "ballInHand",
            "winner", "winReason", "lastReason", "status", "confirm"]  # fmt: skip


def the_game(public: dict) -> dict:
    """The part of a game both engines report, with the old engine's habit of leaving keys out filled in."""
    g = {k: public.get(k) for k in COMPARED}
    g["winReason"] = g["winReason"] or ""
    g["lastReason"] = g["lastReason"] or ""
    g["shots"] = (g["shots"] or [])[-14:]  # the public state shows the last 14 shots
    return g


def run_step(session: GameSession, step: dict, now: int):
    a, p = step["action"], step["params"] or {}
    if a == "shot":
        return session.shot(ShotInput.from_event(step["event"]), now)
    if a == "staff":
        return session.staff_resolve(p["decision"], now)
    if a == "switch_turn":
        return session.switch_turn(now)
    if a == "foul":
        return session.foul(now)
    if a == "set_group":
        return session.set_group(p["player"], p["group"], now)
    if a == "undo":
        return session.undo(now)
    if a == "end_match":
        side = side_by_name(session.game, p["winner"])
        assert side, p
        return session.end_match(side, now)
    raise AssertionError(f"unmapped action {a}")


@pytest.mark.parametrize("scenario", GOLDEN["scenarios"], ids=lambda s: s["name"])
def test_the_port_matches_the_old_engine_step_by_step(scenario):
    game_type = f"{scenario['gameType']}-ball"
    # start_match 'Lee, Sam': the first name is the challenger, who breaks
    game = new_game(game_type, "Sam", "Lee", game_id="g1", now=NOW, table_name="Table 1")
    assert the_game(game.to_public()) == the_game(scenario["start"]["game"]), "the starting position"
    session = GameSession(game, RuleOptions.legacy())
    for n, step in enumerate(scenario["steps"], 1):
        now = NOW + n * TICK
        where = f"{scenario['name']} step {n} ({step['action']})"
        try:
            result = run_step(session, step, now)
        except RuleError as e:
            assert not step["ok"], f"{where}: refused ({e.message}) but the old engine accepted it"
            assert (e.message, e.code) == (step["error"], step["code"]), where
            assert the_game(session.game.to_public()) == the_game(step["after"]["game"]), (
                f"{where}: a refused request must change nothing"
            )
            continue
        assert step["ok"], f"{where}: accepted but the old engine refused it: {step['error']}"
        after = step["after"]["game"]
        if after is None:  # the old engine removes a finished game from the table
            assert session.game.status == "finished" and result.finished == Finished(
                session.game.winner, "ended by staff"
            ), where
        else:
            assert the_game(session.game.to_public()) == the_game(after), where
        if (
            step["action"] != "end_match"
        ):  # (its feed lines are the table's, ratings and queue: not the rules')
            assert [(e.kind, e.text) for e in result.logs] == [
                (f["kind"], f["text"]) for f in step["feed"]
            ], where


def test_the_fixture_covers_what_it_claims():
    names = {s["name"] for s in GOLDEN["scenarios"]}
    assert len(names) == len(GOLDEN["scenarios"]) >= 25
    assert sum(len(s["steps"]) for s in GOLDEN["scenarios"]) >= 120
    for needle in ("scripted_8ball", "9ball", "10ball", "undo", "break", "8_too_early", "end_match"):
        assert any(needle in n for n in names), needle
