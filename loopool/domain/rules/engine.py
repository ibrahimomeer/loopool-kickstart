"""The rules engine: what a shot, a vote, a flag or a staff action does to a game.

Pure functions: each takes a game and returns a NEW game plus a list of effects (log lines, messages to the players,
"the game is over"). Nothing here reads a clock, a database or the network. It is a port of the old `engine.js`
(`applyShot`, `resolveReview`, the vote/flag/staff/confirm handlers) with the old behaviour as the baseline and the
decisions made for the rebuild as switchable `RuleOptions`; `RuleOptions.legacy()` is the old engine exactly, and the
golden tests prove it against the real old code.

What stays out: the queue, ratings, seats and the table lifecycle (Phases 7 and 8 and the persistence layer), the
camera pipeline, and every message's delivery. The engine only says what should be logged and sent.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from .. import scoring
from .types import (
    DEFAULT_OPTIONS,
    FOOT_SPOT_UI,
    SIDES,
    Effect,
    Finished,
    Game,
    Log,
    Notify,
    Result,
    Review,
    RuleError,
    RuleOptions,
    Shot,
    ShotInput,
    Side,
    balls_for,
    group_of,
    js_round,
    money_ball,
    other_side,
    rack_positions,
)

# (label, action, vote, style): the old engine's button arrays
VOTE_BUTTONS = (("Foul", "vote", "accept", "foul"), ("No foul", "vote", "dispute", ""))
CONFIRM_BUTTONS = (("Confirm result", "confirm", None, ""),)


def new_game(
    game_type: str,
    champ: str,
    challenger: str,
    *,
    game_id: str,
    now: int,
    breaker: Side = "challenger",
    mode: str = "camera",
    table_name: str = "the table",
) -> Game:
    """A fresh game (the old `startGame`). The challenger breaks unless told otherwise."""
    g = Game(
        id=game_id,
        game_type=game_type,
        players={"champ": champ, "challenger": challenger},
        table_name=table_name,
        mode=mode,
        started_at=now,
    )
    if mode == "camera":
        g.turn = breaker
        g.on_table = balls_for(game_type)
        g.positions = rack_positions() if game_type == "8-ball" else None
    else:
        g.turn = None
    return g


# ------------------------------------------------------------------ a shot
def apply_shot(game: Game, ev: ShotInput, now: int, options: RuleOptions = DEFAULT_OPTIONS) -> Result:
    if game.mode != "camera":
        raise RuleError(f"The camera is not following a game on {game.table_name} right now.", 409)
    if game.status == "review":
        assert game.review is not None
        raise RuleError(f"Waiting for the foul review on shot {game.review.shot_no}.", 409)
    if game.status != "live" or game.turn is None:
        raise RuleError("This game is over.", 409)

    g = copy.deepcopy(game)
    side: Side = g.turn  # type: ignore[assignment]
    other = other_side(side)
    nm = g.name
    eight_ball = g.game_type == "8-ball"
    money = money_ball(g.game_type)
    before = list(g.on_table)
    potted = list(
        dict.fromkeys(b for b in ev.potted if b in before)
    )  # only balls that were on the table, once each
    mine = g.groups[side] if eight_ball else None
    left_before = len([b for b in before if group_of(b) == mine]) if mine else None
    is_break = g.break_pending
    fc, fc_unknown = _first_contact(ev.first_contact)

    fouls: list[dict[str, Any]] = []
    possible: list[dict[str, Any]] = []

    def call(code: str, text: str, conf: float) -> None:
        """A foul is called outright when the camera is sure enough, and goes to review when it is not."""
        (possible if conf < options.review_below else fouls).append(
            {"code": code, "text": text, "conf": conf}
        )

    def conf_of(key: str) -> float:
        return float(ev.confidence.get(key, 0.95))

    if fc is None and not fc_unknown:
        call("no-contact", "Cue ball didn't hit any ball", conf_of("noContact"))
    if ev.cue_ball_potted:
        call("scratch", "Scratch: the cue ball went in a pocket", conf_of("scratch"))
    if eight_ball and fc is not None and not is_break:  # on the break any ball may be hit first
        legal = (group_of(fc) == mine if left_before else fc == 8) if mine else fc != 8
        if not legal:
            call("wrong-ball", f"{nm(side)} hit the {fc} first", conf_of("firstContact"))
    if not eight_ball and options.lowest_ball_first and fc is not None and before and fc != min(before):
        call(
            "wrong-ball",
            f"{nm(side)} hit the {fc} first, but the {min(before)} was the lowest ball",
            conf_of("firstContact"),
        )
    if options.no_rail_foul != "off" and not is_break and fc is not None and ev.no_rail and not potted:
        if not ev.cue_ball_potted:
            text = f"No ball reached a cushion after the cue ball hit the {fc}"
            if options.no_rail_foul == "review":
                call("no-rail", text, min(conf_of("noRail"), options.review_below / 2))
            else:
                call("no-rail", text, conf_of("noRail"))

    if ev.unnamed_potted:
        n = ev.unnamed_potted
        possible.append(
            {
                "code": "unnamed-pot",
                "text": f"{n} ball{'s' if n > 1 else ''} went in but the camera could not tell which",
                "conf": 0.0,
            }
        )

    respot = not eight_ball and money in potted and bool(fouls or possible)  # 9/10: the money ball comes back
    if respot:
        potted = [b for b in potted if b != money]

    eight_on_break = eight_ball and 8 in potted and is_break
    eight_respotted = win_on_break = rerack = False
    if eight_on_break:
        mode = options.break_eight
        clean = not fouls and not possible
        if mode == "win" and clean:
            win_on_break = True
        elif mode == "rerack" and clean:
            rerack = True
        elif mode != "lost":
            potted = [b for b in potted if b != 8]
            eight_respotted = True

    g.on_table = [b for b in before if b not in potted]
    from_positions = g.positions
    if ev.positions:
        g.positions = copy.deepcopy(ev.positions)
    if eight_respotted and g.positions is not None and "8" not in g.positions:
        g.positions = {**g.positions, "8": list(FOOT_SPOT_UI)}
    g.last_shot = {
        "no": len(g.shots) + 1,
        "cuePath": ev.cue_path or None,
        "pockets": ev.pockets or {},
        "from": from_positions,
    }
    shot = Shot(
        no=len(g.shots) + 1,
        side=side,
        shooter=nm(side),
        potted=list(potted),
        first_contact=fc,
        scratch=bool(ev.cue_ball_potted),
        fouls=[f["text"] for f in fouls],
        possible=[f"{f['text']} ({js_round(f['conf'] * 100)}% sure)" for f in possible],
        at=now,
        clip=str(ev.clip)[:60] if ev.clip else None,
    )

    effects: list[Effect] = []
    lines: list[str] = []

    def confirm_flow(winner: Side, why: str) -> None:
        g.winner, g.win_reason, g.status, g.confirm_at, g.confirm, g.turn = (
            winner,
            why,
            "confirm",
            now,
            {},
            None,
        )
        lines.append(f"Shot {shot.no}: {why}. {nm(winner)} wins! Waiting for both players to confirm.")
        effects.append(_confirm_notice(g, winner, why))

    if eight_ball and 8 in potted and not is_break:
        cleared = bool(mine) and left_before == 0
        ok = cleared and not fouls and not possible
        confirm_flow(
            side if ok else other,
            f"{nm(side)} potted the 8"
            if ok
            else (f"{nm(side)} fouled on the 8" if cleared else f"{nm(side)} potted the 8 too early"),
        )
    elif win_on_break:
        confirm_flow(side, f"{nm(side)} potted the 8 on the break")
    elif not eight_ball and money in potted:
        confirm_flow(side, f"{nm(side)} potted the {money}")
    else:
        if eight_ball and not mine and not fouls and not possible and potted and not is_break:
            # open table: the first legal pot after the break sets the groups (the majority if both kinds went down)
            solids = len([b for b in potted if group_of(b) == "solids"])
            stripes = len([b for b in potted if group_of(b) == "stripes"])
            if solids or stripes:
                grp = "solids" if solids >= stripes else "stripes"
                g.groups[side] = grp
                g.groups[other] = "stripes" if grp == "solids" else "solids"
                shot.note = f"{nm(side)} takes {grp}"
                lines.append(shot.note)
        if eight_ball:
            own = any(group_of(b) == g.groups[side] for b in potted) if g.groups[side] else bool(potted)
        else:
            own = bool(potted)
        own = own or eight_respotted
        desc = f"Shot {shot.no} · {nm(side)}" + (
            f" potted {' and '.join(str(b) for b in potted)}" if potted else " missed"
        )
        if respot:
            desc += f" (the {money} comes back on a foul)"
        if eight_respotted:
            desc += " (the 8 is respotted)"
        if possible:
            g.status = "review"
            g.review = Review(
                shot_no=shot.no,
                side=side,
                accused=side,
                source="camera",
                foul=possible[0],
                threshold=options.review_below,
                ball=fc,
                clip=shot.clip,
                votes={},
                at=now,
                staff=False,
                if_foul=other,
                if_clean=side if own and not fouls else other,
                replay={
                    "from": from_positions,
                    "to": g.positions,
                    "cuePath": g.last_shot["cuePath"],
                    "pockets": g.last_shot["pockets"],
                    "highlight": fc,
                },
            )
            g.turn = None
            lines.insert(0, desc)
            pct = js_round(possible[0]["conf"] * 100)
            lines.append(f"Possible foul: {possible[0]['text']} ({pct}% sure). Play paused for review.")
            effects.append(
                Notify(
                    {s: _possible_text(shot.no, possible[0]["text"], pct) for s in SIDES},
                    f"Possible foul on {g.table_name}, shot {shot.no}",
                    VOTE_BUTTONS,
                )
            )
        elif fouls:
            g.turn, g.ball_in_hand = other, True
            lines.insert(0, desc)
            lines.append(f"Foul: {', '.join(f['text'] for f in fouls)}. {nm(other)} has ball in hand.")
        else:
            g.turn, g.ball_in_hand = (side if own else other), False
            lines.insert(0, desc + (". Still shooting" if own else f". {nm(other)} to shoot"))

    if rerack:
        g.on_table = balls_for(g.game_type)
        g.positions = rack_positions()
        g.break_pending = True
        g.turn, g.ball_in_hand = side, False
        lines[0] += " (the 8 went in on the break: rack again, same player breaks)"
        shot.note = "re-rack"
    else:
        g.break_pending = False

    shot.reason = " · ".join(lines)
    g.last_reason = shot.reason
    shot.measured.update(ev.measured)
    scoring.attach_score(g, shot, ev, side, bool(fouls))
    g.shots.append(shot)
    kind = "foul" if possible or fouls else "shot"
    effects[:0] = [Log(kind, f"{g.table_name} · {line}") for line in lines]
    return Result(g, effects, shot)


def _first_contact(value: object) -> tuple[int | None, bool]:
    """(the ball number or None, whether the camera was unsure which ball it was). Nothing hit is (None, False); a
    value that is not a ball number ("unknown", or anything unreadable) is (None, True): not sure, so not a foul."""
    if value in (None, ""):
        return None, False
    try:
        return int(value), False  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None, True


def _possible_text(shot_no: int, text: str, pct: int) -> str:
    return (
        f"Possible foul on shot {shot_no}: {text} (the camera is {pct}% sure). "
        "Play is paused until you both decide. Watch the replay on your phone, or answer here."
    )


def _confirm_notice(g: Game, winner: Side, why: str) -> Notify:
    texts = {
        s: f"{why}. {'You win!' if s == winner else g.name(winner) + ' wins.'} Confirm the result so the ratings update."
        for s in SIDES
    }
    return Notify(texts, f"Game over on {g.table_name}: please confirm", CONFIRM_BUTTONS)


# ------------------------------------------------------------------ reviews
def _resolve_review(g: Game, decision: str, by: str | None, effects: list[Effect]) -> None:
    """Close the review: the foul stands (turn passes, ball in hand) or it was not a foul."""
    r = g.review
    assert r is not None
    shot = next((s for s in g.shots if s.no == r.shot_no), None)
    if decision == "foul":
        g.turn, g.ball_in_hand = r.if_foul, True
        if shot:
            shot.fouls.append(f"{r.foul['text']} (confirmed{f' by {by}' if by else ''})")
            shot.possible = []
            scoring.cap_for_foul(shot)
        effects.append(
            Log(
                "foul",
                f"Foul confirmed on shot {r.shot_no}: {r.foul['text']}. {g.name(r.if_foul)} has ball in hand",
            )
        )
    else:
        g.turn = r.if_clean
        if shot:
            shot.possible = []
            shot.cleared = True
        who = f" ({by})" if by else ""
        effects.append(Log("foul", f"No foul on shot {r.shot_no}{who}. {g.name(r.if_clean)} to shoot"))  # type: ignore[arg-type]
    g.status, g.review = "live", None


def flag_shot(game: Game, side: Side, flagger: str, now: int) -> Result:
    """A player asks for the last shot to be reviewed. Play pauses until both players decide."""
    if game.mode != "camera" or game.status != "live" or not game.shots:
        raise RuleError("There's no shot to flag right now.")
    last = game.shots[-1]
    if last.flagged:
        raise RuleError("That shot was already reviewed.")
    g = copy.deepcopy(game)
    last = g.shots[-1]
    last.flagged = True
    g.status = "review"
    ls = g.last_shot
    g.review = Review(
        shot_no=last.no,
        side=last.side,
        accused=last.side,
        source="player",
        foul={"code": "player-flag", "text": f"{flagger} flagged shot {last.no} by {last.shooter}"},
        threshold=None,  # type: ignore[arg-type]
        ball=last.first_contact,
        clip=last.clip,
        votes={side: "dispute" if side == last.side else "accept"},
        at=now,
        staff=False,
        if_foul=other_side(last.side),
        if_clean=g.turn,
        replay={
            "from": ls["from"] if ls else g.positions,
            "to": g.positions,
            "cuePath": ls["cuePath"] if ls else None,
            "pockets": ls["pockets"] if ls else {},
            "highlight": last.first_contact,
        },
    )
    g.turn = None
    effects: list[Effect] = [
        Log("foul", f"{flagger} flagged shot {last.no} on {g.table_name} for review"),
        Notify(
            {
                s: f"{flagger} flagged shot {last.no} ({last.shooter}) as a foul. Play is paused until you both decide."
                for s in SIDES
            },
            f"Foul review on {g.table_name}, shot {last.no}",
            VOTE_BUTTONS,
        ),
    ]
    return Result(g, effects)


def cast_vote(game: Game, side: Side, vote: str, voter: str, now: int) -> Result:
    """A player's vote on a review. Both agree: it is decided. They disagree: staff decide."""
    if game.status != "review" or game.review is None or side not in SIDES:
        raise RuleError("There's nothing to review.")
    g = copy.deepcopy(game)
    r = g.review
    assert r is not None
    v = "dispute" if vote == "dispute" else "accept"
    r.votes[side] = v
    effects: list[Effect] = [
        Log("foul", f"{voter} {'accepted' if v == 'accept' else 'disputed'} the foul call")
    ]
    votes = r.votes
    if votes.get("champ") and votes.get("challenger") and not r.staff:
        if votes["champ"] == votes["challenger"]:
            _resolve_review(g, "foul" if votes["champ"] == "accept" else "clean", "both players", effects)
        else:
            r.staff = True
            effects.append(
                Log("staff", f"Players disagree on shot {r.shot_no} on {g.table_name}. Staff decision needed")
            )
    return Result(g, effects)


def staff_resolve(game: Game, decision: str, now: int) -> Result:
    """Staff settle a review: "uphold" (it was a foul) or anything else (it was not)."""
    if game.status != "review" or game.review is None:
        raise RuleError("No review waiting on that table.")
    g = copy.deepcopy(game)
    effects: list[Effect] = []
    _resolve_review(g, "foul" if decision == "uphold" else "clean", "staff decision", effects)
    return Result(g, effects)


# ------------------------------------------------------------------ staff actions on a live, refereed game
def _require_live(game: Game) -> None:
    if game.mode == "camera" and game.status == "live":
        return
    t = game.table_name
    if game.mode != "camera":
        raise RuleError(
            f"The camera is not following this game on {t}, so staff can only declare the winner or clear the table."
        )
    if game.status == "review":
        raise RuleError(f"Play on {t} is paused for a foul review. Decide the review first.")
    raise RuleError(f"The game on {t} is over. The players are confirming the result.")


def staff_switch_turn(game: Game, now: int) -> Result:
    _require_live(game)
    g = copy.deepcopy(game)
    assert g.turn is not None
    g.turn, g.ball_in_hand = other_side(g.turn), False
    g.last_reason = f"Turn switched by staff: {g.name(g.turn)} to shoot"
    return Result(g, [Log("table", f"{g.table_name} · {g.last_reason}")])


def staff_foul(game: Game, now: int) -> Result:
    _require_live(game)
    g = copy.deepcopy(game)
    assert g.turn is not None
    g.turn, g.ball_in_hand = other_side(g.turn), True
    g.last_reason = f"Foul called by staff: ball in hand for {g.name(g.turn)}"
    return Result(g, [Log("foul", f"{g.table_name} · {g.last_reason}")])


def side_by_name(game: Game, name: str) -> Side | None:
    n = str(name or "").strip().lower()
    return next((s for s in SIDES if game.players[s].lower() == n), None)


def staff_set_group(game: Game, player: str, group: str, now: int) -> Result:
    """Staff say which player has solids or stripes (8-ball only), e.g. when the camera missed the first pot."""
    _require_live(game)
    if game.game_type != "8-ball":
        raise RuleError("Groups only exist in 8-ball.")
    side = side_by_name(game, player)
    if side is None:
        raise RuleError("Unknown player.")
    g = copy.deepcopy(game)
    grp = "stripes" if group == "stripes" else "solids"
    g.groups[side] = grp
    g.groups[other_side(side)] = "solids" if grp == "stripes" else "stripes"
    g.last_reason = f"{g.name(side)} set to {grp} by staff"
    return Result(g, [Log("table", f"{g.table_name} · {g.last_reason}")])


def end_match(game: Game, winner: Side, now: int) -> Result:
    """Staff declare the winner. The game is over; the caller updates ratings and the table."""
    g = copy.deepcopy(game)
    g.winner, g.win_reason, g.status, g.turn = winner, "ended by staff", "finished", None
    return Result(g, [Finished(winner, "ended by staff")])


# ------------------------------------------------------------------ the end of a game
def confirm_result(game: Game, side: Side, now: int) -> Result:
    """A player confirms the winner. When both have, the game is finished."""
    if game.status != "confirm" or side not in SIDES:
        raise RuleError("Nothing to confirm.")
    g = copy.deepcopy(game)
    g.confirm[side] = True
    effects: list[Effect] = []
    if g.confirm.get("champ") and g.confirm.get("challenger"):
        assert g.winner is not None
        g.status = "finished"
        effects.append(Finished(g.winner, g.win_reason))
    return Result(g, effects)


def report_result(game: Game, side: Side, result: str, reporter: str, now: int) -> Result:
    """A game with no camera: a player says who won, and the other confirms."""
    if game.mode != "manual" or side not in SIDES:
        raise RuleError("No game to report.")
    g = copy.deepcopy(game)
    g.winner = other_side(side) if result == "lost" else side
    g.status, g.confirm_at, g.confirm = "confirm", now, {side: True}
    g.win_reason = f"reported by {reporter}"
    texts = {
        s: f"{reporter} reported that {'you won' if g.winner == s else g.name(g.winner) + ' won'}. "
        "Confirm the result so it counts."
        for s in SIDES
    }
    return Result(g, [Notify(texts, f"Confirm the result on {g.table_name}", CONFIRM_BUTTONS)])


# ------------------------------------------------------------------ a game with undo
@dataclass
class _Snapshot:
    game: Game


class GameSession:
    """A game and its undo stack, behaving like one table in the old engine: every change that staff could want to take
    back is snapshotted first (depth `options.undo_depth`), a refused request leaves no snapshot behind, and `undo`
    restores the last one, including a game that was just finished."""

    def __init__(self, game: Game, options: RuleOptions = DEFAULT_OPTIONS):
        self.game, self.options = game, options
        self._stack: list[_Snapshot] = []

    @property
    def depth(self) -> int:
        return len(self._stack)

    def _push(self) -> None:
        self._stack.append(_Snapshot(copy.deepcopy(self.game)))
        if len(self._stack) > self.options.undo_depth:
            self._stack.pop(0)

    def _do(self, fn, *args, undoable: bool = True) -> Result:  # noqa: ANN001
        if undoable:
            self._push()
        try:
            result = fn(self.game, *args)
        except RuleError:
            if undoable:
                self._stack.pop()
            raise
        self.game = result.game
        return result

    def shot(self, ev: ShotInput, now: int) -> Result:
        return self._do(lambda g, e, n: apply_shot(g, e, n, self.options), ev, now)

    def flag(self, side: Side, flagger: str, now: int) -> Result:
        return self._do(flag_shot, side, flagger, now, undoable=False)

    def vote(self, side: Side, vote: str, voter: str, now: int) -> Result:
        return self._do(cast_vote, side, vote, voter, now, undoable=False)

    def staff_resolve(self, decision: str, now: int) -> Result:
        return self._do(staff_resolve, decision, now)

    def switch_turn(self, now: int) -> Result:
        return self._do(staff_switch_turn, now)

    def foul(self, now: int) -> Result:
        return self._do(staff_foul, now)

    def set_group(self, player: str, group: str, now: int) -> Result:
        return self._do(staff_set_group, player, group, now)

    def end_match(self, winner: Side, now: int) -> Result:
        return self._do(end_match, winner, now)

    def confirm(self, side: Side, now: int) -> Result:
        return self._do(confirm_result, side, now)

    def report(self, side: Side, result: str, reporter: str, now: int) -> Result:
        return self._do(report_result, side, result, reporter, now, undoable=False)

    # ---- storage: the game and its snapshots as plain JSON, and back
    def to_dict(self) -> dict[str, Any]:
        return {"game": self.game.to_dict(), "undo": [snap.game.to_dict() for snap in self._stack]}

    @classmethod
    def from_dict(cls, d: dict[str, Any], options: RuleOptions = DEFAULT_OPTIONS) -> GameSession:
        session = cls(Game.from_dict(d["game"]), options)
        session._stack = [_Snapshot(Game.from_dict(x)) for x in d.get("undo", [])]
        return session

    def undo(self, now: int) -> Result:
        if not self._stack:
            raise RuleError(f"Nothing to undo on {self.game.table_name}.")
        self.game = self._stack.pop().game
        return Result(self.game, [Log("table", f"Staff undid the last change on {self.game.table_name}")])
