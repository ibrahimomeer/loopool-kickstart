"""What one shot looked like, as plain data: the ShotRecord the rules layer, the database and the UI consume.

Everything here is measured by the camera pipeline and is deterministic. Nothing is decided by a language model.
Positions are table centimetres (see geometry.py); `to_event_form()` converts to the UI's 1000 x 500 units and to
the field names of the existing `GET /pool?action=shot&event=...` hook in the old engine.

Every judgement carries a confidence (0..1). A value that could not be measured is None, never a guess.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .geometry import TableSpec


@dataclass(frozen=True)
class RestBall:
    """A ball sitting still, as seen at a quiet moment before or after a shot."""

    identity: int | None  # 0 = cue ball, 1-15, None = not sure
    x: float
    y: float
    track_id: int
    identity_conf: float = 0.0


@dataclass
class FirstContact:
    """The cue ball's first touch of another ball."""

    t: float
    identity: (
        int | None
    )  # the number of the ball that was hit (read from the resting snapshot before the shot)
    x: float  # where that ball was sitting, cm
    y: float
    gap_cm: (
        float | None
    )  # cue-ball-to-ball centre distance when it started to move, minus two radii (None: unseen)
    confidence: float


@dataclass
class Pot:
    """A ball that left the table into a pocket."""

    identity: int | None  # None = the camera could not tell which ball it was
    pocket: int | None  # 0..5 in the UI's order (TL, TM, TR, BL, BM, BR); None = no pocket exit was seen
    t: float | None  # when it disappeared
    confidence: float
    seen_exit: bool  # the tracker saw it run into the pocket (otherwise only the ball count dropped)


@dataclass
class CushionHit:
    t: float
    rail: str  # "top" | "right" | "bottom" | "left"
    ball: str  # "cue" (before the first contact, when it is the only ball moving) | "ball" (after: not known)
    identity: int | None
    x: float
    y: float
    speed_in: float  # cm/s into the rail, just before the bounce


@dataclass
class SpinEstimate:
    """An ESTIMATE of the cue ball's vertical spin, from how its path bends at the first contact. At 1080p/60 fps
    this is coarse: a few degrees of deflection. `label` is "unknown" when the geometry does not allow a reading."""

    label: str = "unknown"  # "follow" | "stun" | "draw" | "unknown"
    confidence: float = 0.0
    deflection_deg: float | None = (
        None  # signed: positive = follow, negative = draw, ~0 = stun (shot_events.py)
    )
    side: None = None  # side spin is not estimated (not measurable at this frame rate and resolution)
    note: str = "estimate"


@dataclass
class ShotRecord:
    shot_id: int
    start_t: float  # the cue ball left its spot
    end_t: float  # the last ball stopped
    settled_t: float  # the table had then been still for the settle time
    cue_track: int
    cue_start: tuple[float, float]
    cue_end: tuple[float, float] | None
    cue_path: list[tuple[float, float, float]]  # (t, x, y), 20 samples a second
    cue_path_complete: (
        bool  # False: the cue ball could not be followed reliably (path, spin not to be trusted)
    )
    cue_launch_speed: float | None  # cm/s, just after the stroke (an estimate; None if it cannot be told)
    cue_speed_source: (
        str | None
    )  # "distance/time" (cue start to first contact) | "tracker" (its own velocity)
    first_contact: FirstContact | None
    no_contact: bool  # the cue ball never touched a ball
    potted: list[Pot]
    scratch: bool  # the cue ball was potted
    cushions: list[CushionHit]
    no_rail: (
        bool | None
    )  # after first contact nothing reached a cushion and nothing was potted (None: no contact)
    spin: SpinEstimate
    before: list[RestBall]
    after: list[RestBall]
    balls_before: int
    balls_after: int
    trajectories: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    confidence: float = 1.0
    notes: list[str] = field(default_factory=list)
    clip: tuple[float, float] | None = None  # (from_s, to_s) in the recording, for the replay clip

    def to_dict(self) -> dict[str, Any]:
        return _round(asdict(self))

    @property
    def potted_identities(self) -> list[int | None]:
        return [p.identity for p in self.potted]

    # ---- the old UI / engine shapes ----
    def to_event_form(self, table: TableSpec) -> dict[str, Any]:
        """The `event` object of the old `/pool?action=shot` hook: `potted`, `firstContact` ("unknown" when not
        sure), `cueBallPotted`, `confidence`, `positions` (UI units, by ball number, "cue" for the cue ball),
        `cuePath` and `pockets` (ball number -> pocket index). Positions of balls whose number is unknown are left
        out: the UI keys them by number."""
        fc = self.first_contact
        positions: dict[str, list[float]] = {}
        for b in self.after:
            if b.identity is None:
                continue
            ux, uy = table.to_ui(b.x, b.y)
            positions["cue" if b.identity == 0 else str(b.identity)] = [round(ux, 1), round(uy, 1)]
        cue_path = [[round(v, 1) for v in table.to_ui(x, y)] for _, x, y in self.cue_path]
        pockets = {str(p.identity): p.pocket for p in self.potted if p.identity and p.pocket is not None}
        if fc is None:
            first: int | str | None = None if self.no_contact else "unknown"
        else:
            first = fc.identity if fc.identity else "unknown"
        return {
            "potted": [p.identity for p in self.potted if p.identity],
            "firstContact": first,
            "cueBallPotted": self.scratch,
            "confidence": {"firstContact": round(fc.confidence, 2) if fc else 0.0},
            "positions": positions,
            "cuePath": cue_path,
            "pockets": pockets,
            "clip": None,
        }


def _round(v: Any, nd: int = 3) -> Any:
    if isinstance(v, float):
        return round(v, nd)
    if isinstance(v, dict):
        return {k: _round(x, nd) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_round(x, nd) for x in v]
    return v
