"""The 0-100 shot score, computed from what the camera measured.

The old system had a language model JUDGE three things from photos (how close a miss was, where the cue ball ended up,
how hard the shot was) and a few lines of code turned the judgements into a number. Here the three are MEASURED
from the shot's geometry, with the definitions the old prompt gave in words coded as literally as possible, and the
arithmetic is the old arithmetic:

    pot         55 if the ball aimed at went in, else close 25 / medium 12 / far 0
    cue ball    good 25 / ok 15 / bad 5 / scratch 0
    difficulty  easy 0 / medium 10 / hard 20, and half of that if the ball was missed
    total       capped at 100; a foul caps it at 10

The thresholds below are the prompt's own wording turned into numbers ("about a quarter of the table length", "more
than about 45 degrees off straight"). Where the wording left a number open (what counts as a close miss, as a clear
line) the choice is marked FIRST GUESS: the demo video has only two shots that potted nothing, so there is nothing
real to tune them on yet. They are constants so that they can be tuned once there is data.

`target` = the ball played (the old AI's "target ball"). The camera cannot know what a player aimed at, so: the ball
that went in if one did (a combination, where the cue ball hit one ball and it knocked in another, counts as a pot
and is rated "hard"), otherwise the ball the cue ball hit first.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..vision.geometry import TableSpec
from .rules.types import Game, Shot, ShotInput, Side, group_of

if TYPE_CHECKING:
    from ..vision.shotrecord import ShotRecord

POT_POINTS = {"potted": 55, "close": 25, "medium": 12, "far": 0}
CUE_POINTS = {"good_position": 25, "ok_position": 15, "bad_position": 5, "scratch": 0}
DIFFICULTY_POINTS = {"easy": 0, "medium": 10, "hard": 20}
FOUL_CAP = 10
REVIEW_BELOW = (
    0.6  # the score's own confidence below which it is marked "needs review" (the old needs_review)
)

# --- difficulty (the prompt: easy = within about a quarter of the table length of its pocket and nearly straight;
# hard = more than half the table to the pocket, a cut past about 45 degrees, a bank or kick, or the cue ball passing
# close to other balls)
EASY_MAX_DISTANCE = 0.25  # of the table length
EASY_MAX_CUT_DEG = 20.0  # FIRST GUESS for "nearly straight"
HARD_MIN_DISTANCE = 0.5
HARD_MIN_CUT_DEG = 45.0
CLOSE_PASS_DIAMETERS = (
    1.25  # FIRST GUESS: the cue ball's line passes another ball within this many ball widths
)
# --- how close a miss was (FIRST GUESS: the prompt gives no numbers)
CLOSE_MISS = 0.10  # of the table length, from the intended pocket
MEDIUM_MISS = 0.25
BARELY_MOVED_CM = 3.0  # a ball that moved less than this was not played at a pocket
# --- the cue ball's final position (the prompt: good = within a quarter of the table length of a ball that has a clear,
# nearly straight line into a pocket; bad = touching or almost touching a cushion, or blocked from every ball, or more
# than half the table from all of them)
GOOD_MAX_DISTANCE = 0.25
BAD_MIN_DISTANCE = 0.5
GOOD_MAX_CUT_DEG = 35.0  # FIRST GUESS for "nearly straight"
CUSHION_ALMOST_TOUCHING_CM = (
    2.0  # the cue ball's centre within this of touching a cushion (a radius from the nose)
)


@dataclass
class ShotGeometry:
    """The measured geometry of one shot, in table cm."""

    table: TableSpec
    cue_start: tuple[float, float]
    cue_end: tuple[float, float] | None  # None if the cue ball was potted
    before: list[tuple[int | None, float, float]]  # every ball at rest before the shot, (number, x, y)
    after: list[tuple[int | None, float, float]]
    target: tuple[int, float, float] | None  # the ball played and where it sat
    contact_t: float | None = None
    combination: bool = False  # the ball that went in was not the one the cue ball hit
    potted: list[tuple[int | None, int | None, float | None]] = field(
        default_factory=list
    )  # (number, pocket, time)
    cushions: list[tuple[float, str, str]] = field(default_factory=list)  # (time, rail, "cue" | "ball")
    target_path: list[tuple[float, float, float]] | None = None
    confidence: float = 1.0

    @classmethod
    def from_record(cls, record: ShotRecord, table: TableSpec) -> ShotGeometry:
        fc = record.first_contact
        hit = (fc.identity, fc.x, fc.y) if fc is not None and fc.identity is not None else None
        spots = {b.identity: (b.x, b.y) for b in record.before if b.identity is not None}
        went_in = next((p.identity for p in record.potted if p.identity and p.identity in spots), None)
        combination = went_in is not None and (hit is None or went_in != hit[0])
        target = (went_in, *spots[went_in]) if combination and went_in is not None else hit
        path = record.trajectories.get(str(target[0])) if target is not None else None
        return cls(
            table=table,
            cue_start=record.cue_start,
            cue_end=record.cue_end,
            before=[(b.identity, b.x, b.y) for b in record.before],
            after=[(b.identity, b.x, b.y) for b in record.after],
            target=target,
            combination=combination,
            contact_t=fc.t if fc else None,
            potted=[(p.identity, p.pocket, p.t) for p in record.potted],
            cushions=[(c.t, c.rail, c.ball) for c in record.cushions],
            target_path=[tuple(p) for p in path] if path else None,  # type: ignore[misc]
            confidence=record.confidence,
        )


@dataclass(frozen=True)
class ScoreContext:
    """What the rules know that the geometry does not: which balls the shooter may play next."""

    next_targets: tuple[int, ...]
    scratch: bool = False


@dataclass(frozen=True)
class ShotScore:
    score: int
    grade: str
    pot: int
    cue_ball: int
    difficulty_bonus: int
    foul: bool
    confidence: float
    difficulty: str
    miss_quality: str
    cue_ball_outcome: str

    def fields(self) -> dict[str, Any]:
        """The fields added to a shot in the public state (the names the old AI path used)."""
        return {
            "score": self.score,
            "grade": self.grade,
            "breakdown": {
                "pot": self.pot,
                "cue_ball": self.cue_ball,
                "difficulty_bonus": self.difficulty_bonus,
                "foul": self.foul,
            },
            "confidence": round(self.confidence, 2),
            "needsReview": self.confidence < REVIEW_BELOW,
            "difficulty": self.difficulty,
            "missQuality": self.miss_quality,
            "cueBallOutcome": self.cue_ball_outcome,
        }


def grade_of(score: int) -> str:
    return "Excellent" if score >= 85 else "Good" if score >= 70 else "Okay" if score >= 50 else "Needs work"


def compute_score(
    difficulty: str, miss_quality: str, cue_outcome: str, target_potted: bool, foul: bool, confidence: float
) -> ShotScore:
    """The old arithmetic (`scoreShot`), unchanged."""
    pot = 55 if target_potted else POT_POINTS[miss_quality]
    cue = CUE_POINTS[cue_outcome]
    diff = DIFFICULTY_POINTS[difficulty]
    bonus = diff if target_potted else math.floor(diff / 2 + 0.5)
    score = min(100, pot + cue + bonus)
    if foul:
        score = min(score, FOUL_CAP)
    return ShotScore(
        score,
        grade_of(score),
        pot,
        cue,
        bonus,
        foul,
        max(0.0, min(1.0, confidence)),
        difficulty,
        miss_quality,
        cue_outcome,
    )


# ------------------------------------------------------------------ the geometry helpers
def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_between(u: tuple[float, float], v: tuple[float, float]) -> float:
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    c = max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))
    return math.degrees(math.acos(c))


def _point_to_segment(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    ab = (b[0] - a[0], b[1] - a[1])
    L2 = ab[0] ** 2 + ab[1] ** 2
    if L2 < 1e-9:
        return _dist(p, a)
    u = max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / L2))
    return _dist(p, (a[0] + ab[0] * u, a[1] + ab[1] * u))


def cut_angle(origin: Sequence[float], ball: Sequence[float], pocket: Sequence[float]) -> float:
    """How far from straight a shot is: the angle between 'from here to the ball' and 'from the ball to the pocket'
    (0 = cue ball, ball and pocket on one line; 90 = a very thin cut)."""
    return _angle_between(
        (ball[0] - origin[0], ball[1] - origin[1]), (pocket[0] - ball[0], pocket[1] - ball[1])
    )


def _blocked(a: Sequence[float], b: Sequence[float], others: Sequence[Sequence[float]], width: float) -> bool:
    """Is any other ball closer than `width` (the two radii) to the line from a to b, between the two ends?"""
    for o in others:
        if _dist(o, a) < 1e-6 or _dist(o, b) < 1e-6:
            continue
        if _point_to_segment(o, a, b) < width:
            return True
    return False


def _best_pocket(
    table: TableSpec, ball: Sequence[float], origin: Sequence[float]
) -> tuple[int, float, float]:
    """The pocket a ball is best lined up for from `origin`: (index, distance, cut angle)."""
    best = min(table.pockets, key=lambda p: cut_angle(origin, ball, (p.x, p.y)))
    return best.index, _dist(ball, (best.x, best.y)), cut_angle(origin, ball, (best.x, best.y))


# ------------------------------------------------------------------ the three judgements, measured
def _target_pocket(geo: ShotGeometry) -> tuple[int, bool]:
    """The pocket the target was played for and whether it went in. When it did, the pocket it went in; when it did
    not, the pocket it was heading for (the one its movement points at), else the nearest."""
    assert geo.target is not None
    ident, tx, ty = geo.target
    for number, pocket, _ in geo.potted:
        if number == ident:
            if pocket is not None:
                return pocket, True
            return min(geo.table.pockets, key=lambda p: _dist((tx, ty), (p.x, p.y))).index, True
    end = next((p for n, *p in geo.after if n == ident), None)
    if end is not None and _dist((tx, ty), end) > 3.0:
        move = (end[0] - tx, end[1] - ty)
        heading = min(geo.table.pockets, key=lambda p: _angle_between(move, (p.x - tx, p.y - ty)))
        return heading.index, False
    return min(geo.table.pockets, key=lambda p: _dist((tx, ty), (p.x, p.y))).index, False


def measure_difficulty(geo: ShotGeometry) -> str:
    if geo.target is None:
        return "easy"  # nothing was hit, so there was no shot to be hard
    if geo.combination:
        return "hard"  # two exact collisions in a row
    t = geo.table
    ident, tx, ty = geo.target
    pocket_index, potted = _target_pocket(geo)
    pocket = t.pockets[pocket_index]
    distance = _dist((tx, ty), (pocket.x, pocket.y))
    cut = cut_angle(geo.cue_start, (tx, ty), (pocket.x, pocket.y))
    bank_or_kick = False
    if geo.contact_t is not None:
        bank_or_kick = any(c < geo.contact_t - 0.02 and who == "cue" for c, _, who in geo.cushions)
        if potted:
            t_pot = next((tp for n, _, tp in geo.potted if n == ident and tp is not None), None)
            if t_pot is not None:
                bank_or_kick = bank_or_kick or any(
                    geo.contact_t < c < t_pot - 0.05 for c, _, _ in geo.cushions
                )
    others = [(x, y) for n, x, y in geo.before if n not in (0, ident) and _dist((x, y), geo.cue_start) > 1.0]
    close_pass = any(
        _point_to_segment(o, geo.cue_start, (tx, ty)) < CLOSE_PASS_DIAMETERS * t.ball_diameter
        and _dist(o, geo.cue_start) < _dist((tx, ty), geo.cue_start)
        for o in others
    )
    if distance > HARD_MIN_DISTANCE * t.length or cut > HARD_MIN_CUT_DEG or bank_or_kick or close_pass:
        return "hard"
    if distance <= EASY_MAX_DISTANCE * t.length and cut <= EASY_MAX_CUT_DEG:
        return "easy"
    return "medium"


def measure_miss_quality(geo: ShotGeometry) -> str:
    """'potted', else how near the ball came to its pocket: close / medium / far."""
    if geo.target is None:
        return "far"
    ident, tx, ty = geo.target
    pocket_index, potted = _target_pocket(geo)
    if potted:
        return "potted"
    end = next(((x, y) for n, x, y in geo.after if n == ident), None)
    if end is not None and _dist((tx, ty), end) < BARELY_MOVED_CM:
        return "far"  # hit but hardly moved: it was not sent towards any pocket, however near one it sat
    pocket = geo.table.pockets[pocket_index]
    p = (pocket.x, pocket.y)
    points = [(x, y) for _, x, y in (geo.target_path or [])]
    end = next(((x, y) for n, x, y in geo.after if n == ident), None)
    if end is not None:
        points.append(end)
    if not points:
        return "far"
    nearest = min(_dist(q, p) for q in points)
    L = geo.table.length
    return "close" if nearest <= CLOSE_MISS * L else "medium" if nearest <= MEDIUM_MISS * L else "far"


def measure_cue_ball_outcome(geo: ShotGeometry, ctx: ScoreContext) -> str:
    if ctx.scratch or geo.cue_end is None:
        return "scratch" if ctx.scratch else "ok_position"
    t = geo.table
    cue = geo.cue_end
    # touching or almost touching a cushion
    rail, d = t.nearest_rail(*cue)
    if abs(d) <= t.ball_radius + CUSHION_ALMOST_TOUCHING_CM:
        return "bad_position"
    balls = [(n, x, y) for n, x, y in geo.after if n not in (0, None)]
    nexts = [(n, x, y) for n, x, y in balls if n in ctx.next_targets]
    if not nexts:
        return "ok_position"
    width = t.ball_diameter
    good = False
    reachable = False
    for n, x, y in nexts:
        d_cue = _dist(cue, (x, y))
        others = [(bx, by) for bn, bx, by in balls if bn != n]
        clear_to_ball = not _blocked(cue, (x, y), others, width)
        if clear_to_ball:
            reachable = True
        if d_cue <= GOOD_MAX_DISTANCE * t.length and clear_to_ball:
            for p in t.pockets:
                if cut_angle(cue, (x, y), (p.x, p.y)) <= GOOD_MAX_CUT_DEG and not _blocked(
                    (x, y), (p.x, p.y), others, width
                ):
                    good = True
                    break
        if good:
            break
    if good:
        return "good_position"
    if not reachable or all(_dist(cue, (x, y)) > BAD_MIN_DISTANCE * t.length for _, x, y in nexts):
        return "bad_position"
    return "ok_position"


def score_shot(geo: ShotGeometry, ctx: ScoreContext, foul: bool) -> ShotScore:
    miss = measure_miss_quality(geo)
    return compute_score(
        measure_difficulty(geo),
        miss,
        measure_cue_ball_outcome(geo, ctx),
        miss == "potted",
        foul,
        geo.confidence,
    )


# ------------------------------------------------------------------ the rules engine's side of it
def next_targets(g: Game, side: Side) -> tuple[int, ...]:
    """The balls `side` could play next, given the game as it stands after the shot."""
    on = g.on_table
    if g.game_type == "8-ball":
        mine = g.groups[side]
        if not mine:
            return tuple(b for b in on if b != 8)
        own = tuple(b for b in on if group_of(b) == mine)
        return own or ((8,) if 8 in on else ())
    return (min(on),) if on else ()


def attach_score(g: Game, shot: Shot, ev: ShotInput, side: Side, foul: bool) -> None:
    """Score the shot (if the camera supplied its geometry) and store the result on the shot."""
    if ev.geometry is None:
        return
    ctx = ScoreContext(next_targets(g, side), scratch=ev.cue_ball_potted)
    shot.measured.update(score_shot(ev.geometry, ctx, foul).fields())


def cap_for_foul(shot: Shot) -> None:
    """A foul that was only possible when the shot was scored and has now been upheld: apply the foul cap."""
    bd = shot.measured.get("breakdown")
    if not bd or bd.get("foul"):
        return
    score = min(int(shot.measured["score"]), FOUL_CAP)
    shot.measured["score"], shot.measured["grade"] = score, grade_of(score)
    bd["foul"] = True
