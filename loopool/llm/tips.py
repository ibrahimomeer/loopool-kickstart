"""The coaching tip: one or two short sentences for the shooter, from the numbers the camera measured.

`tip_facts` turns a ShotRecord (and the score the rules layer worked out from it) into plain statements. The model is
told to use only those statements, and where the camera was not sure of something the facts say so, so the tip does
not talk about a path, speed or spin nobody measured.
"""

from __future__ import annotations

from typing import Any

from ..vision.shotrecord import ShotRecord
from .openrouter import OpenRouterClient
from .text import tidy

TIP_CHARS = 200

# FIRST GUESS, like the score thresholds: the words used for the cue ball's launch speed (cm/s, an estimate).
SOFT_BELOW, HARD_ABOVE = 120.0, 300.0
MIN_SPIN_CONFIDENCE = 0.3

SYSTEM = """You are a friendly pool coach. A camera measured the shot below. Give the shooter one or two short coaching tips about THIS shot, 35 words at most in total.
Use only the facts given. Never invent spin, speed, aim, angles, cue action or anything that is not in the facts. Where a fact says the camera was not sure, do not comment on it.
If the shot went well, say what went well. Speak to the shooter as "you". No markdown, no emojis, no quotation marks."""


def speed_word(cmps: float) -> str:
    return "soft" if cmps < SOFT_BELOW else "hard" if cmps > HARD_ABOVE else "medium"


def _words(label: Any) -> str:
    """A score label as words: "ok_position" -> "ok"."""
    return str(label).replace("_position", "").replace("_", " ")


def tip_facts(record: ShotRecord, shot: dict[str, Any] | None, shooter: str, game_type: str) -> str:
    """The shot as statements. `shot` is the public shot (or the practice shot): score, breakdown, fouls."""
    shot = shot or {}
    potted = [p for p in record.potted if p.identity]
    unnamed = sum(1 for p in record.potted if p.identity is None)
    lines = [f"Shooter: {shooter}. Game: {game_type}."]
    named = [f"the {p.identity}-ball" for p in potted if p.identity != 0]
    lines.append(
        "Balls potted: " + (" and ".join(named) if named else "none") + (f" (plus {unnamed} the camera could not name)" if unnamed else "") + "."
    )  # fmt: skip
    lines.append("The cue ball went in a pocket (scratch): " + ("yes." if record.scratch else "no."))
    fc = record.first_contact
    if record.no_contact:
        lines.append("The cue ball hit no other ball.")
    elif fc is not None:
        lines.append(
            "First ball hit: "
            + (f"the {fc.identity}-ball." if fc.identity else "a ball the camera could not name.")
        )
        if (
            fc.gap_cm is not None
        ):  # (a centre-to-centre distance less two radii: a hair under zero is "touching")
            lines.append(
                "The cue ball started almost touching that ball."
                if fc.gap_cm < 1
                else f"The cue ball started about {round(fc.gap_cm)} cm from that ball."
            )
    if record.cue_path_complete:
        if record.cue_launch_speed is not None:
            lines.append(
                f"Cue-ball launch speed: about {round(record.cue_launch_speed)} cm/s ({speed_word(record.cue_launch_speed)}), an estimate."
            )
        if record.spin.label != "unknown" and record.spin.confidence >= MIN_SPIN_CONFIDENCE:
            lines.append(f"Cue-ball spin read from the path: {record.spin.label}, a rough estimate.")
        rails = len(record.cushions)
        lines.append(f"Cushion hits counted: {rails}.")
    else:
        lines.append(
            "The camera lost the cue ball part-way, so nothing is known about its path, speed or spin: say nothing about them."
        )
    if shot.get("fouls"):
        lines.append("Fouls called: " + "; ".join(shot["fouls"]) + ".")
    if shot.get("score") is not None:
        bd = shot.get("breakdown") or {}
        lines.append(
            f"Shot score {shot['score']} out of 100 ({shot.get('grade')}): "
            f"difficulty {shot.get('difficulty')}, "
            + (f"miss: {shot.get('missQuality')}, " if not potted and shot.get("missQuality") else "")
            + f"cue ball position afterwards: {_words(shot.get('cueBallOutcome'))}. Points: ball {bd.get('pot')}, cue ball position {bd.get('cue_ball')}, difficulty {bd.get('difficulty_bonus')}."
        )  # fmt: skip
    return "\n".join(lines)


def write_tip(client: OpenRouterClient, facts: str) -> str | None:
    return tidy(client.complete(SYSTEM, facts, max_tokens=120, temperature=0.5), TIP_CHARS)
