"""A shot the camera measured, applied to the venue.

If the table has a refereed game on, the rules decide (a foul, a pot, whose turn it is) exactly as for a shot sent by
hand. With no game on, it is a practice shot: scored, shown on the table, counted for nothing. Either way the full
ShotRecord is kept in the database, the screens are told at once, and the table's snapshot is refreshed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from ..api.runtime import Runtime
from ..domain import scoring
from ..domain.actions import camera_shot
from ..domain.public_state import public_state
from ..domain.rules.adapters import shot_input_from_record
from ..domain.rules.types import RuleError
from ..llm import commentary, tips
from ..llm.words import ShotWords
from ..vision.calibration import Calibration
from ..vision.shotrecord import ShotRecord

log = logging.getLogger("loopool.camera")
SNAPSHOT_PX_PER_CM = 5.0
SNAPSHOT_MARGIN_CM = 4.0


@dataclass
class Applied:
    kind: str  # "game" | "practice" | "ignored"
    shot_no: int | None = None
    game_id: str | None = None
    note: str = ""


def snapshot_jpeg(cal: Calibration, image: np.ndarray, quality: int = 80) -> bytes:
    """The table seen from above, as a JPEG (what the TV and the phones show after a shot)."""
    top = cal.scaled_to((image.shape[1], image.shape[0])).warp(image, SNAPSHOT_PX_PER_CM, SNAPSHOT_MARGIN_CM)
    ok, buf = cv2.imencode(".jpg", top, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode the snapshot")
    return bytes(buf)


def save_snapshot(rt: Runtime, table_id: str, cal: Calibration, image: np.ndarray | None) -> bool:
    if image is None:
        return False
    try:
        data = snapshot_jpeg(cal, image)
        rt.frames_dir.mkdir(parents=True, exist_ok=True)
        tmp = rt.frame_path(table_id).with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(rt.frame_path(table_id))  # atomic: a screen never sees half a picture
        return True
    except (OSError, ValueError, cv2.error):
        log.exception("could not save the snapshot for %s", table_id)
        return False


def apply_shot_record(
    rt: Runtime, table_id: str, record: ShotRecord, cal: Calibration, image: np.ndarray | None = None
) -> Applied:
    ev = shot_input_from_record(record, cal.table)
    saved = save_snapshot(rt, table_id, cal, image)
    now = rt.clock()
    notes: list[dict[str, Any]] = []
    public_shot: dict[str, Any] | None = None
    words: ShotWords | None = None
    with rt.store.transaction() as venue:
        venue.base = rt.settings.public_base_url.rstrip("/")
        t = venue.table(table_id)
        if t is None:
            raise ValueError(f"unknown table {table_id}")
        if saved:
            t.frame_at = now
        g = t.game
        if g and g.mode == "camera" and g.status == "live":
            try:
                res = camera_shot(venue, t, ev, now, notes, rt.options)
                shot = res.shot
                assert shot is not None
                applied = Applied("game", shot.no, g.id)
                public_shot = shot.to_public()
                score = shot.measured.get("score")
                words = _game_words(rt, venue, t, record, g.id, shot, public_shot, now)
            except RuleError as e:  # not expected while live, but a shot must never break the pipeline
                applied, score = Applied("ignored", None, g.id, e.message), None
        elif (
            g and g.mode == "camera"
        ):  # a foul review or the result is waiting: the shot is kept but not played
            applied, score = Applied("ignored", None, g.id, f"the game is {g.status}"), None
        else:
            practice = _practice(ev, record, now)
            t.practice = practice
            applied, score = Applied("practice"), practice.get("score")
            public_shot = practice
            words = _practice_words(rt, t, record, practice, now)
    row_id = rt.store.record_shot(table_id, applied.game_id, applied.shot_no, now, record.to_dict(), score)
    if notes:
        rt.send_messages(notes)
    rt.hub.publish(
        {
            "type": "shot",
            "table": table_id,
            "kind": applied.kind,
            "gameId": applied.game_id,
            "shot": public_shot,
        }
    )
    if (
        words is not None
    ):  # the model's words come later, in the background; the shot is already decided and shown
        rt.words.after_shot(replace(words, row_id=row_id))
    return applied


def _game_words(
    rt: Runtime,
    venue: Any,
    t: Any,
    record: ShotRecord,
    game_id: str,
    shot: Any,
    public_shot: dict[str, Any],
    now: int,
) -> ShotWords | None:
    """The facts the model will write from, taken now while the game is exactly as the rules left it. Never raises."""
    if rt.words is None or not rt.words.wanted:
        return None
    try:
        table_pub = next(x for x in public_state(venue, now)["tables"] if x["id"] == t.id)
        return ShotWords(
            t.id,
            game_id,
            shot.no,
            None,
            None,
            tips.tip_facts(record, public_shot, shot.shooter, t.game.game_type if t.game else t.game_type),
            commentary.shot_facts(table_pub),
        )
    except Exception:
        log.exception("could not prepare the words for a shot")
        return None


def _practice_words(
    rt: Runtime, t: Any, record: ShotRecord, practice: dict[str, Any], now: int
) -> ShotWords | None:
    if rt.words is None or not rt.words.wanted:
        return None
    try:
        shot = {**practice, "fouls": [practice["foul"]] if practice.get("foul") else []}
        return ShotWords(
            t.id, None, None, now, None, tips.tip_facts(record, shot, "The player", t.game_type), None
        )
    except Exception:
        log.exception("could not prepare the words for a practice shot")
        return None


def _practice(ev: Any, record: ShotRecord, now: int) -> dict[str, Any]:
    """A shot with no game on: scored on its own, with every ball still on the table a possible next ball."""
    potted = [p.identity for p in record.potted if p.identity]
    foul = None
    if record.scratch:
        foul = "Scratch: the cue ball went in a pocket"
    elif record.no_contact:
        foul = "Cue ball didn't hit any ball"
    score = grade = None
    if ev.geometry is not None:
        left = tuple(b.identity for b in record.after if b.identity)
        s = scoring.score_shot(ev.geometry, scoring.ScoreContext(left, scratch=record.scratch), bool(foul))
        score, grade = s.score, s.grade
    return {
        "at": now,
        "score": score,
        "grade": grade,
        "tip": "",
        "observations": "",
        "potted": potted,
        "foul": foul,
    }
