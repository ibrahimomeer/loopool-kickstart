"""The commentator: one line on the bar TV right after each shot (a port of the old workflow's "AI commentator").

The facts come from the game as the rules layer left it (who potted what, the foul, who is next), never from the
model, and the model is told to use nothing else.
"""

from __future__ import annotations

from typing import Any

from .openrouter import OpenRouterClient
from .text import tidy

COMMENT_CHARS = 240

SYSTEM = """You are the live commentator on the bar TV at a pool hall, speaking right after each shot.
Write one or two short sentences, 32 words at most, about the shot that just happened: what the shooter did, any foul and what it costs, and what it means for the game (balls left, who shoots next, ball in hand, on the 8, game over).
Use only the facts given. Never invent spin, speed, difficulty or anything not in the facts. No markdown, no emojis, no quotation marks."""


def shot_facts(table: dict[str, Any]) -> str | None:
    """The newest shot of the table's game, as statements. `table` is the table's entry in the public state."""
    g = table.get("game") or {}
    shots = g.get("shots") or []
    if g.get("mode") != "camera" or not shots:
        return None
    s = shots[-1]

    def name(side: str) -> str:
        return (table.get(side) or {}).get("name") or side

    def group(side: str) -> str:
        grp = (g.get("groups") or {}).get(side)
        if not grp:
            return f"{name(side)}: open table (no group yet)"
        left = [b for b in g.get("onTable", []) if (b < 8 if grp == "solids" else b > 8)]
        return f"{name(side)}: {grp}, " + (f"{len(left)} left" if left else "all cleared, on the 8")

    potted = s.get("potted") or []
    fc = s.get("firstContact")
    lines = [
        f"Table: {table.get('name')} ({table.get('gameType')}), shot {s['no']} of the game.",
        f"Shooter: {s['shooter']}.",
        # ball numbers are written as "the 2-ball" so the model never reads them as counts ("pots two solids")
        "Balls potted on this shot: "
        + (
            " and ".join(f"the {b}-ball" for b in potted)
            + f" ({len(potted)} ball{'s' if len(potted) > 1 else ''})"
            if potted
            else "none"
        )
        + ".",
        "First ball the cue ball hit: " + ("none" if fc is None else f"the {fc}-ball") + ".",
        "Cue ball in a pocket (scratch): " + ("yes" if s.get("scratch") else "no") + ".",
        "Fouls called: " + "; ".join(s["fouls"]) + "." if s.get("fouls") else "No foul called.",
        "Possible foul, play paused for the players to review: " + "; ".join(s["possible"]) + "."
        if s.get("possible")
        else "",
        f"Groups decided: {s['note']}." if s.get("note") else "",
        f"Groups now: {group('champ')}; {group('challenger')}.",
        f"Game over: {g.get('winReason')}. Winner: {name(g['winner'])}."
        if g.get("status") == "confirm" and g.get("winner")
        else f"Next to shoot: {name(g['turn'])}"
        + (", with ball in hand" if g.get("ballInHand") else "")
        + "."
        if g.get("turn")
        else "",
    ]
    return "\n".join(x for x in lines if x)


def write_commentary(client: OpenRouterClient, facts: str) -> str | None:
    return tidy(client.complete(SYSTEM, facts, max_tokens=120, temperature=0.7), COMMENT_CHARS)
