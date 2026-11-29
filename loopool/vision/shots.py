"""Shot segmentation: turn a stream of tracked balls into ShotRecords.

    all still -> the cue ball leaves its spot fast = SHOT START
    everything still again for SETTLE_S seconds    = SHOT END, and the record is built

A shot is only believed when a ball that had been resting for at least REST_MIN_S leaves its spot and, within
CONFIRM_S, reaches START_SPEED having moved START_DISPLACEMENT. On the demo video this is what separates the real
strokes from a hand or cue stick brushing a ball (30-40 cm/s, comes back) and from tracks the tracker holds on the
stick itself (those were never at rest).

What happened in the shot is then read from three places (shot_events.py): the table BEFORE the stroke, the table
AFTER it, and the frames in between. "The table" is the tracker's reference snapshot, the last moment the detector
saw only sharp balls with nothing over them and a steady count. A ball is potted when it was on the table before,
is not after, and there is POSITIVE evidence for it: a pocket exit seen on its own track or a firmly read number. A
ghost track around the stick or an arm that comes and goes is not a pot. The tracker's live ball count is never
used to decide a pot, because those ghosts skew it. Pockets and pot times come from the tracker's pocket exits.
Deterministic code; nothing here asks a language model anything.

`ShotPipeline` bundles the tracker with the segmenter, which is how the rest of the system uses them:
    pipe = ShotPipeline(GatedTracker(table))
    balls, finished_shots = pipe.update(t, detections)
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from .detector import Detection
from .geometry import TableSpec
from .shot_events import (
    CueSample,
    cue_path_20hz,
    cue_speed_stats,
    cushion_hits,
    first_contact,
    follow_cue,
    match_rest,
    resolve_pots,
    spin_estimate,
)
from .shotrecord import RestBall, ShotRecord, SpinEstimate
from .tracker import EndedTrack, GatedTracker, TrackedBall

START_SPEED = 80.0  # cm/s the cue ball must reach (a soft stroke is ~100; a hand moving a ball is below 50)
START_DISPLACEMENT_CM = 4.0
CONFIRM_S = 0.3
REST_MIN_S = 0.5  # a ball must have been resting this long to count as "the cue ball leaving its spot"
SETTLE_S = 1.5  # the table is still for this long: the shot is over
QUIET_WAIT_S = 4.0  # after that, wait up to this long for a quiet moment to read the balls left on the table
STILL_SPEED = 8.0  # cm/s: below this a ball is not moving
MAX_SHOT_S = 90.0
PREROLL_S = 0.5  # frames kept from before the departure
CUE_PATH_END_TOLERANCE_CM = 15.0  # the tracked cue ball must end this close to where the cue ball rested
DISTANCE_SPEED_MIN_CM = 30.0  # speed from distance/time needs at least this much travel to the first contact
STROKE_LAG_S = 0.03  # the stroke is noticed about this long after it happened
ROLL_DECEL = 20.0  # cm/s^2: rolling friction, to turn an average speed into the launch speed
ESTABLISHED_S = 1.0  # a pocket exit counts only from a track that had been alive this long
REFERENCE_MAX_AGE_S = 180.0  # a reference snapshot older than this is not trusted to describe the table now
KNOWN_CUE_S = (
    3.0  # the cue ball last seen at rest this recently is "the cue ball" for deciding what is a stroke
)


@dataclass
class _Rest:
    since: float
    anchor: tuple[float, float]


@dataclass
class _Pending:
    t0: float
    anchor: tuple[float, float]
    peak: float = 0.0
    displacement: float = 0.0


@dataclass
class _Active:
    shot_id: int
    start_t: float
    cue_track: int
    before: list[RestBall]
    cue_index: int
    frames: list[tuple[float, list[TrackedBall]]] = field(default_factory=list)
    exits: list[EndedTrack] = field(default_factory=list)
    last_motion_t: float = 0.0
    notes: list[str] = field(default_factory=list)


Reference = tuple[float, list[TrackedBall]]


def _snapshot(balls: Sequence[TrackedBall]) -> list[RestBall]:
    return [
        RestBall(b.identity, round(b.x, 3), round(b.y, 3), b.track_id, round(b.identity_conf, 3))
        for b in balls
    ]


class ShotSegmenter:
    """See the module docstring. Feed it every frame with `update()`; it returns finished ShotRecords.

    The balls on the table before and after a stroke are read from the tracker's REFERENCE snapshots (the last
    quiet moment: only sharp balls, nothing over the table, a steady count). Around a stroke the table is never
    quiet: the player's stick, hand and arm produce ghost tracks that make the live ball count unreliable, so the
    live tracks are used only for the motion itself, and as a fallback when no quiet moment exists."""

    def __init__(
        self,
        table: TableSpec,
        *,
        start_speed: float = START_SPEED,
        start_displacement_cm: float = START_DISPLACEMENT_CM,
        confirm_s: float = CONFIRM_S,
        rest_min_s: float = REST_MIN_S,
        settle_s: float = SETTLE_S,
        still_speed: float = STILL_SPEED,
        max_shot_s: float = MAX_SHOT_S,
    ):
        self.table = table
        self.start_speed, self.start_disp = start_speed, start_displacement_cm
        self.confirm_s, self.rest_min_s, self.settle_s = confirm_s, rest_min_s, settle_s
        self.still_speed, self.max_shot_s = still_speed, max_shot_s
        self._rest: dict[int, _Rest] = {}
        self._pending: dict[int, _Pending] = {}
        self._ring: deque[tuple[float, list[TrackedBall]]] = deque()
        self._recent_exits: deque[EndedTrack] = deque(maxlen=32)
        self._active: _Active | None = None
        self._reference: Reference | None = None  # the tracker's latest quiet-moment snapshot
        self._born: dict[int, float] = {}  # when each track was first seen
        self._cue_rest: tuple[int, float] | None = None  # (track, time) the cue ball was last seen at rest
        self._prev_after: tuple[float, list[RestBall]] | None = None  # the table the last finished shot left
        self._next_id = 1
        self.cue_track: int | None = None  # the cue ball's track in the current shot

    @property
    def in_shot(self) -> bool:
        return self._active is not None

    @property
    def shot_start(self) -> float | None:
        return self._active.start_t if self._active else None

    # ------------------------------------------------------------ per frame
    def update(
        self,
        t: float,
        balls: Sequence[TrackedBall],
        ended: Sequence[EndedTrack] = (),
        reference: Reference | None = None,
    ) -> list[ShotRecord]:
        """Feed one frame. `ended` are tracks that ended since the last call; `reference` is the tracker's latest
        quiet-moment snapshot (`GatedTracker.reference`). Returns the shots that finished in this frame."""
        balls = list(balls)
        self._reference = reference
        for b in balls:
            self._born.setdefault(b.track_id, t)
        pockets = [e for e in ended if e.reason == "pocket"]
        done: list[ShotRecord] = []
        if self._active is None:
            self._recent_exits.extend(pockets)
            self._idle(t, balls)
        else:
            a = self._active
            a.exits.extend(pockets)
            a.frames.append((t, balls))
            if any((not b.at_rest) and b.speed >= self.still_speed for b in balls):
                a.last_motion_t = t
            over = t - a.start_t >= self.max_shot_s
            idle_for = t - a.last_motion_t
            if idle_for >= self.settle_s or over:
                after_ref = (
                    reference if reference is not None and reference[0] >= a.last_motion_t + 1.0 else None
                )
                if after_ref is not None or idle_for >= self.settle_s + QUIET_WAIT_S or over:
                    if over:
                        a.notes.append(
                            f"the table never settled: the shot was cut off after {self.max_shot_s:.0f} s"
                        )
                    done.append(self._finish(t, balls, after_ref))
        return done

    def flush(self, t: float | None = None) -> list[ShotRecord]:
        """The recording ended: finish a shot that is still in progress."""
        if self._active is None:
            return []
        a = self._active
        a.notes.append("the recording ended before the table settled")
        last_t, last_balls = a.frames[-1] if a.frames else (a.start_t, [])
        ref = self._reference
        after_ref = ref if ref is not None and ref[0] >= a.last_motion_t + 1.0 else None
        return [self._finish(t if t is not None else last_t, last_balls, after_ref)]

    # ------------------------------------------------------------ idle: waiting for a stroke
    def _idle(self, t: float, balls: list[TrackedBall]) -> None:
        self._ring.append((t, balls))
        while self._ring and t - self._ring[0][0] > 1.5:
            self._ring.popleft()
        live = {b.track_id for b in balls}
        for tid in [k for k in self._rest if k not in live]:
            del self._rest[tid]
        for tid in [k for k in self._pending if k not in live]:
            del self._pending[tid]
        for b in balls:
            tid = b.track_id
            if b.at_rest:
                if b.identity == 0:
                    self._cue_rest = (tid, t)
                self._rest.setdefault(tid, _Rest(t, (b.x, b.y)))
                self._pending.pop(tid, None)  # back at rest: it was a flicker, not a stroke
                continue
            rs = self._rest.pop(tid, None)
            if rs is not None and t - rs.since >= self.rest_min_s and tid not in self._pending:
                self._pending[tid] = _Pending(t, rs.anchor)
            p = self._pending.get(tid)
            if p is None:
                continue
            if b.measured:
                p.peak = max(p.peak, b.speed)
            p.displacement = math.hypot(b.x - p.anchor[0], b.y - p.anchor[1])
            if not self._confirmed(p) and t - p.t0 > self.confirm_s:
                del self._pending[tid]
        starter = self._starter(t, balls)
        if starter is not None:
            self._start(self._pending[starter], starter)

    def _confirmed(self, p: _Pending) -> bool:
        return p.peak >= self.start_speed and p.displacement >= self.start_disp

    def _starter(self, t: float, balls: Sequence[TrackedBall]) -> int | None:
        """The track that has just taken a stroke, or None. A resting ball that leaves its spot fast is a stroke
        only if it is the cue ball. While the cue ball is still at rest, whatever else moved (a ghost on the stick,
        a ball knocked by a hand) is not a stroke. If the cue ball itself moved, it starts the shot even when the
        ball it hit was confirmed a frame earlier. With no recognised cue ball, the earliest confirmed mover is
        taken for it."""
        confirmed = {tid: p for tid, p in self._pending.items() if self._confirmed(p)}
        if not confirmed:
            return None
        cue_tid = self._cue_rest[0] if self._cue_rest and t - self._cue_rest[1] <= KNOWN_CUE_S else None
        if cue_tid is not None:
            if cue_tid in confirmed:
                return cue_tid
            cue_b = next((b for b in balls if b.track_id == cue_tid), None)
            if cue_tid in self._pending or (cue_b is not None and cue_b.at_rest):
                return None
        return min(confirmed, key=lambda k: confirmed[k].t0)

    def _before_snapshot(self, p: _Pending) -> tuple[list[RestBall], str]:
        """The balls on the table just before the stroke: the latest reference snapshot if there is a fresh one,
        else the balls sitting at rest in the frame before the stroke, minus young tracks (ghosts)."""
        ref, prev = self._reference, self._prev_after
        if prev is not None and (ref is None or prev[0] > ref[0]) and p.t0 - prev[0] <= REFERENCE_MAX_AGE_S:
            # no quiet moment since the last shot: the table is what that shot left (balls only ever leave)
            return list(prev[1]), "previous shot"
        if ref is not None and p.t0 - ref[0] <= REFERENCE_MAX_AGE_S:
            return _snapshot(ref[1]), "reference"
        t_before, balls_before = next(((t, bl) for t, bl in reversed(self._ring) if t < p.t0), self._ring[0])
        kept = [
            b
            for b in balls_before
            if b.at_rest and t_before - self._born.get(b.track_id, t_before) >= ESTABLISHED_S
        ]
        return _snapshot(kept), "live"

    def _start(self, p: _Pending, starter: int) -> None:
        before, source = self._before_snapshot(p)
        notes: list[str] = []
        if source == "live":
            notes.append(
                "no quiet moment before the stroke: the balls before it are the ones tracked at rest"
            )
        elif source == "previous shot":
            notes.append("no quiet moment since the last shot: the balls before this one are what it left")
        # the cue ball: the ball read as number 0 in the snapshot, else the ball that moved first
        zero = [i for i, rb in enumerate(before) if rb.identity == 0]
        if zero:
            idx = max(zero, key=lambda i: before[i].identity_conf)
        else:
            idx = next((i for i, rb in enumerate(before) if rb.track_id == starter), None)
            if idx is None:
                before.append(RestBall(0, p.anchor[0], p.anchor[1], starter, 0.0))
                idx = len(before) - 1
            notes.append("no ball was recognised as the cue ball; the ball that moved first is taken for it")
        cue = before[idx]
        for i, rb in enumerate(before):
            if i != idx and rb.identity == 0:  # one cue ball only
                before[i] = RestBall(None, rb.x, rb.y, rb.track_id, 0.0)
        before[idx] = RestBall(0, cue.x, cue.y, cue.track_id, max(cue.identity_conf, 0.5))
        live_ids = {b.track_id for _, bl in self._ring for b in bl}
        cue_track = cue.track_id if cue.track_id in live_ids else starter
        active = _Active(self._next_id, p.t0, cue_track, before, idx, notes=notes)
        self._next_id += 1
        for t, bl in self._ring:
            if t >= p.t0 - PREROLL_S:
                active.frames.append((t, bl))
        active.exits = [e for e in self._recent_exits if e.end_t >= p.t0 - 0.05]
        active.last_motion_t = active.frames[-1][0]
        self._active = active
        self._rest.clear()
        self._pending.clear()
        self._ring.clear()
        self.cue_track = cue_track

    # ------------------------------------------------------------ the shot is over: build the record
    def _finish(self, t: float, balls: Sequence[TrackedBall], after_ref: Reference | None) -> ShotRecord:
        a = self._active
        assert a is not None
        table = self.table
        frames = a.frames
        before = a.before
        if after_ref is not None:
            after = _snapshot(after_ref[1])
        else:
            after = _snapshot(balls)
            a.notes.append(
                "no quiet moment after the shot: the balls after it are the ones tracked at the end"
            )
        cue_samples = follow_cue(frames, a.cue_track, {rb.track_id for rb in before})
        cue_ids = {s.track_id for s in cue_samples if s is not None}
        tracker_speed, _ = cue_speed_stats(cue_samples, a.start_t)
        lost = sum(s is None for s in cue_samples)
        path_complete = lost <= 0.05 * max(1, len(cue_samples))

        fc = first_contact(frames, before, a.cue_index, cue_samples, table, a.start_t)
        struck_track = None
        if fc is not None:
            struck_track = next((rb.track_id for rb in before if (rb.x, rb.y) == (fc.x, fc.y)), None)
        cush = cushion_hits(frames, table, cue_ids, fc.t if fc else None)
        cushions = [c for c in cush if c.t >= a.start_t - 0.02]

        exits = [
            e for e in a.exits
            if e.end_t - (e.history[0, 0] if len(e.history) else e.end_t) >= ESTABLISHED_S and a.start_t - 0.05 <= e.end_t <= t
        ]  # fmt: skip
        pots, potted_rows, pot_notes = resolve_pots(before, after, exits, a.cue_index)
        a.notes += pot_notes
        if after_ref is None:
            # This is the tracker's own view at the end. A ball it lost (the flickering maroon one on the rail, a
            # ball under an arm) is still on the table, since balls only ever leave through a pocket.
            matches = match_rest(before, after)
            lost = [
                i
                for i, (j, _) in enumerate(matches)
                if j is None and i not in potted_rows and i != a.cue_index and before[i].identity is not None
            ]
            for i in lost:
                rb = before[i]
                after.append(RestBall(rb.identity, rb.x, rb.y, rb.track_id, 0.0))
            if lost:
                a.notes.append(
                    f"{len(lost)} ball(s) the tracker lost ({', '.join(str(before[i].identity) for i in lost)}) "
                    "are assumed to be where they were before the shot"
                )
        n_before, n_after = len(before), len(after)
        scratch = a.cue_index in potted_rows
        cue_end: tuple[float, float] | None = None
        if not scratch:
            j = match_rest(before, after)[a.cue_index][0]
            if j is not None:
                cue_end = (after[j].x, after[j].y)
        no_rail = None if fc is None else not (cushions_after(cushions, fc.t) or bool(pots))
        cue_start = (before[a.cue_index].x, before[a.cue_index].y)
        # Self-check: the tracked cue ball must end where the cue ball really came to rest. A hard stroke can lose
        # the blurred ball to the stick or arm, and then its path, speed and spin are not to be believed.
        last = next((c for c in reversed(cue_samples) if c is not None), None)
        if path_complete and cue_end is not None and last is not None:
            if math.hypot(last.x - cue_end[0], last.y - cue_end[1]) > CUE_PATH_END_TOLERANCE_CM:
                path_complete = False
                a.notes.append("the tracked cue ball does not end where the cue ball came to rest")
        speed, speed_source = None, None
        if fc is not None and a.start_t < fc.t:
            run = math.hypot(fc.x - cue_start[0], fc.y - cue_start[1]) - table.ball_diameter
            if run >= DISTANCE_SPEED_MIN_CM:
                # the stroke is seen a few ms late, and friction slows the ball on the way: v0 = average + a*t/2
                travel_t = fc.t - a.start_t + STROKE_LAG_S
                speed, speed_source = run / travel_t + 0.5 * ROLL_DECEL * travel_t, "distance/time"
        if speed is None and path_complete and tracker_speed is not None:
            speed, speed_source = tracker_speed, "tracker"
        spin = (
            spin_estimate(cue_samples, frames, fc, struck_track)
            if fc is not None and path_complete
            else SpinEstimate()
        )

        conf = 1.0
        if fc is not None:
            conf = min(conf, fc.confidence)
        conf = min([conf] + [p.confidence for p in pots])
        if not path_complete:
            conf = min(conf, 0.7)
            a.notes.append(
                "the cue ball could not be followed reliably: its path is not reported as complete"
            )
        end_t = a.last_motion_t
        record = ShotRecord(
            shot_id=a.shot_id,
            start_t=round(a.start_t, 3),
            end_t=round(end_t, 3),
            settled_t=round(t, 3),
            cue_track=a.cue_track,
            cue_start=cue_start,
            cue_end=cue_end,
            cue_path=cue_path_20hz(cue_samples),
            cue_path_complete=path_complete,
            cue_launch_speed=None if speed is None else round(speed, 1),
            cue_speed_source=speed_source,
            first_contact=fc,
            no_contact=fc is None,
            potted=pots,
            scratch=scratch,
            cushions=cushions,
            no_rail=no_rail,
            spin=spin,
            before=before,
            after=after,
            balls_before=n_before,
            balls_after=n_after,
            trajectories=_trajectories(frames, before, a.cue_index, cue_samples),
            confidence=round(conf, 2),
            notes=a.notes,
            clip=(round(max(0.0, a.start_t - 1.5), 2), round(t, 2)),
        )
        self._prev_after = (t, list(after))
        self._active = None
        self.cue_track = None
        self._rest.clear()
        self._pending.clear()
        self._ring.clear()
        self._recent_exits.clear()
        return record


def cushions_after(cushions: Sequence, t: float) -> bool:
    """Did anything reach a cushion at or after time t (the first contact)? The 0.03 s slack covers the contact
    time being read a frame late."""
    return any(c.t >= t - 0.03 for c in cushions)


def _trajectories(
    frames: Sequence[tuple[float, Sequence[TrackedBall]]],
    before: Sequence[RestBall],
    cue_index: int,
    cue: Sequence[CueSample | None],
) -> dict[str, list[tuple[float, float, float]]]:
    """Paths for the replay map: the cue ball, and every other ball that was on the move, at 20 samples a second.
    Keyed "cue", then by ball number (or "track<id>" when the number is unknown). A ball that is only ever seen
    on a track other than its original one has a short or missing path: this is for display, not for decisions."""
    out: dict[str, list[tuple[float, float, float]]] = {"cue": cue_path_20hz(cue)}
    cue_ids = {s.track_id for s in cue if s is not None}
    names = {rb.track_id: (str(rb.identity) if rb.identity else f"track{rb.track_id}") for rb in before}
    rows: dict[int, list[tuple[float, float, float]]] = {}
    for t, balls in frames:
        for b in balls:
            if b.track_id in names and b.track_id not in cue_ids and not b.at_rest:
                rows.setdefault(b.track_id, []).append((t, b.x, b.y))
    for tid, pts in rows.items():
        keep, last_t = [], -math.inf
        for p in pts:
            if p[0] - last_t >= 1.0 / 20 - 1e-6:
                keep.append(p)
                last_t = p[0]
        if len(keep) >= 2:
            out[names[tid]] = keep
    return out


class ShotPipeline:
    """The tracker and the shot segmenter together: detections in, tracked balls and finished shots out.

    It also feeds one thing back to the tracker: balls seen running into a pocket are removed from the identities
    still in play, so a ball with no evidence of its own can be named by elimination.

    It deliberately does NOT hint the tracker that "the ball that moved first is the cue ball". At a stop shot the
    cue ball's track can ride on into the object ball's pocket; a hint would pin identity 0 on the wrong ball and
    block the next stroke."""

    def __init__(self, tracker: GatedTracker, segmenter: ShotSegmenter | None = None):
        self.tracker = tracker
        self.segmenter = segmenter or ShotSegmenter(tracker.table)
        self._seen_ended = 0
        self.shots: list[ShotRecord] = []

    def update(self, t: float, detections: list[Detection]) -> tuple[list[TrackedBall], list[ShotRecord]]:
        balls = self.tracker.update(t, detections)
        new_ended = self.tracker.ended[self._seen_ended :]
        self._seen_ended = len(self.tracker.ended)
        done = self.segmenter.update(t, balls, new_ended, self.tracker.reference)
        for s in done:
            for (
                pot
            ) in s.potted:  # a ball seen running into a pocket is off the table: no other track may be it
                if pot.identity and pot.seen_exit:
                    self.tracker.absent_identities.add(pot.identity)
        self.shots += done
        return balls, done

    def flush(self) -> list[ShotRecord]:
        done = self.segmenter.flush()
        self.shots += done
        return done
