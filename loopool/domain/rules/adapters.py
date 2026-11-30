"""From what the camera pipeline produces (a ShotRecord) to what the rules engine takes (a ShotInput)."""

from __future__ import annotations

from ...vision.geometry import TableSpec
from ...vision.shotrecord import ShotRecord
from ..scoring import ShotGeometry
from .types import ShotInput

TRAJECTORY_POINTS = 60  # per ball, at most, for the replay map
NO_CONTACT_CONFIDENCE = 0.9  # an unseen first contact is a foul the camera is fairly sure of ...
NO_CONTACT_CONFIDENCE_LOST_CUE = (
    0.5  # ... unless it lost the cue ball, which is also what an unseen hit looks like
)
NO_RAIL_CONFIDENCE = 0.7


def shot_input_from_record(record: ShotRecord, table: TableSpec) -> ShotInput:
    """The old event form plus the measured extras.

    The confidences are the camera's, so that the engine can send an uncertain call to review instead of making it:
      firstContact  how sure the first ball hit is
      noContact     how sure it is that nothing was hit (less so if the cue ball was lost)
      scratch       how sure it is that the cue ball went in
    A ball seen going in whose number could not be read cannot be applied to the game: it is counted separately and
    the engine pauses for a review."""
    ev = record.to_event_form(table)
    fc = record.first_contact
    conf: dict[str, float] = {}
    if fc is not None:
        conf["firstContact"] = fc.confidence
    if record.no_contact:
        base = NO_CONTACT_CONFIDENCE if record.cue_path_complete else NO_CONTACT_CONFIDENCE_LOST_CUE
        conf["noContact"] = min(base, record.confidence)
    cue_pot = next((p for p in record.potted if p.identity == 0), None)
    if cue_pot is not None:
        conf["scratch"] = cue_pot.confidence
    if record.no_rail:
        conf["noRail"] = NO_RAIL_CONFIDENCE
    measured = {
        "speedCmps": record.cue_launch_speed,
        "cushions": [{"t": c.t, "rail": c.rail, "ball": c.ball} for c in record.cushions],
        "firstContactConfidence": fc.confidence if fc else None,
        "trajectories": _trajectories(record, table),
    }
    if record.spin.label != "unknown":
        measured["spin"] = {"label": record.spin.label, "confidence": record.spin.confidence}
    return ShotInput(
        potted=ev["potted"],
        first_contact=ev["firstContact"],
        cue_ball_potted=ev["cueBallPotted"],
        confidence=conf,
        positions=ev["positions"],
        cue_path=ev["cuePath"],
        pockets=ev["pockets"],
        clip=None,
        no_rail=record.no_rail,
        unnamed_potted=sum(1 for p in record.potted if p.identity is None),
        measured=measured,
        geometry=ShotGeometry.from_record(record, table),
    )


def _trajectories(record: ShotRecord, table: TableSpec) -> dict[str, list[list[float]]]:
    out: dict[str, list[list[float]]] = {}
    for name, pts in record.trajectories.items():
        step = max(1, len(pts) // TRAJECTORY_POINTS)
        out[name] = [[round(v, 1) for v in table.to_ui(x, y)] for _, x, y in pts[::step]]
    return out
