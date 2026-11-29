"""Data for the rules engine: the game, its shots and reviews, what the camera reports for a shot, and the options.

Everything here is plain data that converts to JSON. The UI's own field names (camelCase, positions in its 1000 x 500
units) are produced by the `to_public()` methods, so the public state keeps the exact shape the UI already reads.
Times are epoch milliseconds, as in the UI.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from ...ratings.system import Glicko2System, RatingSystem

Side = Literal["champ", "challenger"]
SIDES: tuple[Side, ...] = ("champ", "challenger")
GAME_TYPES = ("8-ball", "9-ball", "10-ball")

# The UI draws the table on a 1000 x 500 canvas; a ball radius there is 11 units.
UI_BALL_RADIUS = 11
FOOT_SPOT_UI = (750.0, 250.0)  # where a respotted ball goes: the apex of the rack
HEAD_SPOT_UI = (250.0, 250.0)  # the cue ball at the start


def other_side(side: Side) -> Side:
    return "challenger" if side == "champ" else "champ"


def group_of(ball: int) -> str:
    """'eight', 'solids' (1-7) or 'stripes' (9-15)."""
    return "eight" if ball == 8 else "solids" if ball < 8 else "stripes"


def balls_for(game_type: str) -> list[int]:
    n = {"9-ball": 9, "10-ball": 10}.get(game_type, 15)
    return list(range(1, n + 1))


def money_ball(game_type: str) -> int:
    """The ball that wins the game: the 9, the 10, or (8-ball) the 8."""
    return {"9-ball": 9, "10-ball": 10}.get(game_type, 8)


def js_round(x: float) -> int:
    """JavaScript's Math.round (halves go up), which the old engine used for the percentages it shows."""
    return math.floor(x + 0.5)


def rack_positions() -> dict[str, list[int]]:
    """The 8-ball rack on the UI canvas (the old engine's `rackPositions`), plus the cue ball."""
    r = UI_BALL_RADIUS
    rows = [[1], [10, 2], [3, 8, 11], [12, 5, 13, 4], [6, 14, 7, 15, 9]]
    pos: dict[str, list[int]] = {"cue": [250, 250]}
    for i, row in enumerate(rows):
        for j, b in enumerate(row):
            pos[str(b)] = [
                js_round(750 + i * (2 * r * 0.87 + 0.6)),
                js_round(250 + (j - i / 2) * (2 * r + 0.8)),
            ]
    return pos


class RuleError(Exception):
    """A request the rules refuse (the old engine's `fail(message, code)`)."""

    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.message, self.code = message, code


# ------------------------------------------------------------------ options
@dataclass(frozen=True)
class RuleOptions:
    """The rules choices. The defaults are the decisions approved for the rebuild; `legacy()` is the old engine."""

    review_below: float = (
        0.8  # a foul the camera is less sure of than this pauses play for a review (old event path)
    )
    # 8 potted on the 8-ball break. "respot": the 8 goes back on the foot spot and the breaker shoots on. "win":
    # the breaker wins (unless the shot was a foul, then it is respotted). "rerack": rack again, same breaker.
    # "lost": the OLD behaviour (the 8 vanishes and the game can never end), kept only so the golden tests can prove
    # the port. Do not use it.
    break_eight: str = "respot"
    lowest_ball_first: bool = True  # 9- and 10-ball: the first ball hit must be the lowest on the table
    # No ball reached a cushion after contact and nothing was potted. "review": a possible foul that both players
    # decide on (the cushion count is the least tested measurement: the demo has no such shot); "foul": an
    # immediate foul; "off": not checked. Never applies on the break.
    no_rail_foul: str = "review"
    undo_depth: int = 8
    # How a finished rated game changes the two players, and what the screens show of a rating. Glicko-2 by default; the
    # golden tests supply the OLD Elo (tests/domain/legacy_elo.py) to prove the port of everything else.
    ratings: RatingSystem = field(default_factory=Glicko2System)

    @classmethod
    def legacy(cls) -> RuleOptions:
        """The old engine exactly: no no-rail foul, no lowest-ball rule, and the 8 lost on the break."""
        return cls(break_eight="lost", lowest_ball_first=False, no_rail_foul="off")


DEFAULT_OPTIONS = RuleOptions()


# ------------------------------------------------------------------ what the camera pipeline reports for a shot
@dataclass
class ShotInput:
    """One shot as the vision pipeline reports it. The shape of the old `/pool?action=shot&event=` hook, plus the
    measured extras the new rules use (all optional, so an old-style event works unchanged)."""

    potted: list[int] = field(default_factory=list)
    first_contact: int | str | None = None  # a ball number; "unknown" = not sure which; None = hit nothing
    cue_ball_potted: bool = False
    confidence: dict[str, float] = field(
        default_factory=dict
    )  # firstContact, noContact, scratch, noRail (0..1)
    positions: dict[str, list[float]] | None = None  # by ball number ("cue" for the cue ball), UI units
    cue_path: list[list[float]] | None = None
    pockets: dict[str, int] = field(default_factory=dict)
    clip: str | None = None
    no_rail: bool | None = None  # after the first contact nothing reached a cushion and nothing was potted
    unnamed_potted: int = (
        0  # balls the camera saw go in but could not name: they cannot be applied, so staff review
    )
    measured: dict[str, Any] = field(
        default_factory=dict
    )  # speed, cushions, spin, confidence: carried to the shot
    geometry: Any = None  # scoring.ShotGeometry, for the shot score (optional)

    @classmethod
    def from_event(cls, ev: dict[str, Any]) -> ShotInput:
        """From the old event JSON (`potted`, `firstContact`, `cueBallPotted`, `confidence`, `positions`, ...)."""
        conf = {k: float(v) for k, v in (ev.get("confidence") or {}).items() if v is not None}
        return cls(
            potted=[int(b) for b in (ev.get("potted") or [])],
            first_contact=ev.get("firstContact"),
            cue_ball_potted=bool(ev.get("cueBallPotted")),
            confidence=conf,
            positions=ev.get("positions") or None,
            cue_path=ev.get("cuePath") or None,
            pockets=dict(ev.get("pockets") or {}),
            clip=ev.get("clip"),
            no_rail=ev.get("noRail"),
        )


# ------------------------------------------------------------------ the game
@dataclass
class Shot:
    no: int
    side: Side
    shooter: str
    potted: list[int]
    first_contact: int | None
    scratch: bool
    fouls: list[str]
    possible: list[str]
    at: int
    clip: str | None
    reason: str = ""
    note: str | None = None
    cleared: bool = False  # a possible foul that the players or staff decided was not one
    flagged: bool = False  # a player asked for this shot to be reviewed
    measured: dict[str, Any] = field(
        default_factory=dict
    )  # score, speed, cushions, spin, ... (new, optional)

    def to_public(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "no": self.no, "side": self.side, "shooter": self.shooter, "potted": list(self.potted),
            "firstContact": self.first_contact, "scratch": self.scratch, "fouls": list(self.fouls),
            "possible": list(self.possible), "at": self.at, "clip": self.clip, "reason": self.reason,
        }  # fmt: skip
        if self.note:
            d["note"] = self.note
        if self.cleared:
            d["cleared"] = True
        if self.flagged:
            d["flagged"] = True
        d.update(self.measured)
        return d


@dataclass
class Review:
    shot_no: int
    side: Side
    accused: Side
    source: str  # "camera" (the pipeline was unsure) or "player" (someone flagged the shot)
    foul: dict[str, Any]  # {code, text, conf?}
    threshold: float
    ball: int | None
    clip: str | None
    votes: dict[str, str]  # side -> "accept" | "dispute"
    at: int
    staff: bool  # the players disagree: staff decide
    if_foul: Side
    if_clean: Side | None
    replay: dict[str, Any]

    def to_public(self) -> dict[str, Any]:
        d = {
            "shotNo": self.shot_no, "side": self.side, "accused": self.accused,
            # the old UI knows the camera's source as "ai"; the key is kept so it needs no change
            "source": "ai" if self.source == "camera" else self.source,
            "foul": dict(self.foul), "ball": self.ball, "clip": self.clip,
            "votes": dict(self.votes), "at": self.at, "staff": self.staff, "ifFoul": self.if_foul,
            "ifClean": self.if_clean, "replay": self.replay,
        }  # fmt: skip
        if self.threshold is not None:  # a review a player asked for has no camera confidence threshold
            d["threshold"] = self.threshold
        return d


@dataclass
class Game:
    id: str
    game_type: str
    players: dict[str, str]  # side -> name
    table_name: str = "the table"  # used in the messages
    mode: str = "camera"  # "camera" (refereed) or "manual" (the players report the result)
    turn: Side | None = "challenger"
    groups: dict[str, str | None] = field(default_factory=lambda: {"champ": None, "challenger": None})
    on_table: list[int] = field(default_factory=list)
    positions: dict[str, list[float]] | None = None
    last_shot: dict[str, Any] | None = None
    shots: list[Shot] = field(default_factory=list)
    review: Review | None = None
    ball_in_hand: bool = False
    winner: Side | None = None
    win_reason: str = ""
    status: str = "live"  # live | review | confirm | finished
    confirm: dict[str, bool] = field(default_factory=dict)
    last_reason: str = ""
    break_pending: bool = True  # the next shot is the break
    started_at: int = 0
    confirm_at: int | None = None

    def name(self, side: Side | str) -> str:
        return self.players[side]

    # ---- storage: the whole game as plain JSON (what the database keeps), and back
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Game:
        d = dict(d)
        d["shots"] = [Shot(**s) for s in d.get("shots", [])]
        d["review"] = Review(**d["review"]) if d.get("review") else None
        return cls(**d)

    def to_public(self) -> dict[str, Any]:
        """The fields of the old `game` object the UI reads in camera mode (same names, same units)."""
        d: dict[str, Any] = {
            "id": self.id, "mode": self.mode, "startedAt": self.started_at, "status": self.status,
            "winner": self.winner, "confirm": dict(self.confirm),
        }  # fmt: skip
        if self.mode == "camera":
            d.update(
                {
                    "gameType": self.game_type, "turn": self.turn, "groups": dict(self.groups),
                    "onTable": list(self.on_table), "positions": self.positions, "lastShot": self.last_shot,
                    "shots": [s.to_public() for s in self.shots[-14:]],
                    "review": self.review.to_public() if self.review else None,
                    "ballInHand": self.ball_in_hand, "winReason": self.win_reason, "lastReason": self.last_reason,
                }
            )  # fmt: skip
        elif self.win_reason:
            d["winReason"] = self.win_reason
        return d


# ------------------------------------------------------------------ effects: what the rules ask the caller to do
@dataclass(frozen=True)
class Log:
    """A line for the activity feed (the caller prefixes the table name)."""

    kind: str  # shot | foul | table | staff
    text: str


@dataclass(frozen=True)
class Notify:
    """A message to the players, per side, with optional buttons (label, action, vote)."""

    texts: dict[str, str]
    subject: str
    buttons: tuple[tuple[str, str, str | None, str], ...] = ()  # (label, action, vote, style)


@dataclass(frozen=True)
class Finished:
    """The game is over: the caller updates ratings, the queue and the history."""

    winner: Side
    reason: str


Effect = Log | Notify | Finished


@dataclass
class Result:
    game: Game
    effects: list[Effect] = field(default_factory=list)
    shot: Shot | None = None

    @property
    def logs(self) -> list[Log]:
        return [e for e in self.effects if isinstance(e, Log)]

    @property
    def finished(self) -> Finished | None:
        return next((e for e in self.effects if isinstance(e, Finished)), None)
