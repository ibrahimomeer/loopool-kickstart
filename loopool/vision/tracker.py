"""Ball tracking: keep each ball's identity from frame to frame and give it a smooth position and velocity.

`GatedTracker` is what the pipeline uses. Per frame it
  1. predicts every track forward with its Kalman filter,
  2. matches detections to tracks (Hungarian assignment) inside a gate that grows with the ball's speed and
     its uncertainty, in two stages like ByteTrack: confident detections first, then the weak ones,
  3. updates matched tracks, and lets unmatched ones COAST on their prediction:
       - under a detected arm / hand / cue the ball is `occluded` and simply waits;
       - gone just beside a pocket while moving: the track ends with reason "pocket" (Phase 4 calls that a pot);
       - otherwise it coasts for a short while and is then dropped ("timeout"),
  4. starts new tracks only while fewer than `max_balls` are alive (a table holds at most 16 balls) and never on
     top of an existing track,
  5. pools single-frame identity guesses over each track and assigns identities uniquely (identity.py).

`ByteTrackTracker` wraps the `supervision` library's ByteTrack behind the same interface, for comparison.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detection
from .geometry import TableSpec
from .identity import Evidence, IdentityBook, identities_for
from .kalman import BallKalman

INF = 1e6
# How far (cm) each kind of detection may be from the ball's true centre: sharp blobs are exact, a smeared fast
# ball or a split cluster is not. The Kalman filter trusts a measurement in proportion.
MEASUREMENT_SIGMA = {"blob": 0.25, "rack": 0.5, "yolo": 0.4, "smear": 1.2, "split": 1.5, "kmeans": 2.0}
MAX_SPEED = 1200.0  # cm/s: a hard break is about 800; anything above is noise
QUIET_SOURCES = ("blob", "rack")
QUIET_HOLD_S = 0.5  # the table counts as quiet after this long with only sharp detections and nothing over it
GHOST_UNSEEN_S = 1.0  # a track unseen this long, when the table is quiet and over-full, is a ghost
REFERENCE_HOLD_S = (
    1.0  # the ball count must stay the same this long at a quiet moment to count as a reference
)
EVIDENCE_MAX_SPEED = 150.0  # a faster ball is blurred: its colours are not trustworthy


@dataclass(frozen=True)
class TrackedBall:
    """One ball in one frame, as the rest of the system sees it."""

    track_id: int
    x: float  # filtered position, table cm
    y: float
    vx: float  # cm/s
    vy: float
    speed: float
    at_rest: bool
    status: str  # "tentative" | "confirmed" | "coasting" | "occluded"
    measured: bool  # was it actually detected in this frame?
    identity: int | None  # 0 = cue ball, 1-15 = numbered ball, None = not sure yet
    identity_conf: float
    label_kind: str | None  # the latest single-frame guess ("cue", "solid", ...), for debugging
    sigma: float  # position uncertainty, cm


@dataclass
class EndedTrack:
    track_id: int
    end_t: float
    reason: str  # "pocket" | "timeout"
    last_xy: tuple[float, float]
    last_speed: float
    pocket: int | None
    identity: int | None
    history: np.ndarray  # rows of (t, x, y, vx, vy)
    last_seen_t: float | None = None  # the last frame the ball was really detected: when a pot happened


@dataclass
class Track:
    id: int
    kf: BallKalman
    born_t: float
    evidence: Evidence = field(default_factory=Evidence)
    hits: int = 1
    consecutive_hits: int = 1
    status: str = "tentative"
    last_seen_t: float = 0.0
    unseen_since: float | None = None
    occluded_since: float | None = None
    at_rest: bool = False
    rest_anchor: tuple[float, float] | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=64))  # (t, x, y) measurements
    history: list = field(default_factory=list)  # (t, x, y, vx, vy) every frame
    measured: bool = True
    last_meas: tuple | None = None  # (t, x, y, vx, vy) at the last real detection
    last_kind: str | None = None
    last_conf: float = 0.0


class GatedTracker:
    def __init__(
        self,
        table: TableSpec,
        *,
        game_type: str = "8-ball",
        ball_set: str = "standard",
        max_balls: int | None = None,
        gate_base_cm: float = 2.0,
        gate_speed_factor: float = 1.3,
        confirm_hits: int = 3,
        high_conf: float = 0.65,
        coast_moving_s: float = 0.5,
        coast_rest_s: float = 4.0,
        occluded_max_s: float = 30.0,
        pocket_loss_s: float = 0.15,
        rest_window_s: float = 0.3,
        rest_tolerance_cm: float = 0.2,
        rest_leave_cm: float = 0.4,
        reacquire_speed: float = 800.0,
        spawn_conf: float = 0.65,
    ):
        self.table = table
        self.max_balls = max_balls or len(identities_for(game_type))
        self.book = IdentityBook(identities_for(game_type), ball_set)
        self.gate_base, self.gate_speed = gate_base_cm, gate_speed_factor
        self.confirm_hits, self.high_conf = confirm_hits, high_conf
        self.coast_moving_s, self.coast_rest_s, self.occluded_max_s = (
            coast_moving_s,
            coast_rest_s,
            occluded_max_s,
        )
        self.pocket_loss_s = pocket_loss_s
        self.rest_window_s, self.rest_tol, self.rest_leave = rest_window_s, rest_tolerance_cm, rest_leave_cm
        self.reacquire_speed, self.spawn_conf = reacquire_speed, spawn_conf
        self.tracks: dict[int, Track] = {}
        self.ended: list[EndedTrack] = []
        self.relinks: list[
            tuple[float, int, tuple[float, float], tuple[float, float]]
        ] = []  # lost ball found elsewhere
        self.balls_on_table = (
            self.max_balls
        )  # how many balls exist right now: only ever goes down, except at rest
        self.absent_identities: set[int] = (
            set()
        )  # identities known to be potted; filled in by the shot logic (Phase 4)
        self._quiet_since: float | None = None
        # The last "reference" snapshot: (t, balls) at the latest moment the detector saw only sharp balls, nothing
        # over the table and the same count for REFERENCE_HOLD_S. That is the one moment a count can be trusted:
        # a ghost beside the cue stick or an arm never survives it. The shot logic reads the table before and after
        # a stroke from here.
        self.reference: tuple[float, list[TrackedBall]] | None = None
        self._ref_count: int | None = None
        self._ref_since = 0.0
        self._ref_ready = False
        self._next_id = 1
        self._t: float | None = None
        self._assigned: dict[int, tuple[int | None, float]] = {}
        self._frame_balls: list[Detection] = []

    # ---------- public ----------
    def hint(self, track_id: int, identity: int, weight: float | None = None) -> None:
        """Outside evidence about a ball (e.g. "it was the first to move at a shot start: the cue ball")."""
        tr = self.tracks.get(track_id)
        if tr is not None:
            tr.evidence.hint(identity, weight) if weight is not None else tr.evidence.hint(identity)

    def update(self, t: float, detections: list[Detection]) -> list[TrackedBall]:
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        balls = [d for d in detections if d.kind == "ball"]
        self._frame_balls = balls
        outlines = [
            np.asarray(d.extra["outline_cm"], np.float32)
            for d in detections
            if d.kind == "occluder" and d.extra
        ]
        for tr in self.tracks.values():
            tr.kf.predict(t)
            self._bound(tr.kf)

        live = list(self.tracks.values())
        hi = [d for d in balls if d.conf >= self.high_conf]
        lo = [d for d in balls if d.conf < self.high_conf]
        matches: list[tuple[Track, Detection]] = []
        free_tracks = live
        # stage 1-2 (like ByteTrack): confident detections first, then weak ones, inside the normal gate
        for stage in (hi, lo):
            m, free_tracks, _ = self._associate(free_tracks, stage, dt)
            matches += m
        # stage 3: a resting ball that was just struck moves further in one frame than any resting gate allows.
        # Let still-unmatched, established tracks claim still-unmatched detections within one frame of a hard hit.
        taken = {id(d) for _, d in matches}
        rest_dets = [d for d in balls if id(d) not in taken]
        m, free_tracks, _ = (
            self._associate([tr for tr in free_tracks if tr.status != "tentative"], rest_dets, dt, wide=True)
            if rest_dets
            else ([], free_tracks, [])
        )
        matches += m
        matched_ids = {id(tr) for tr, _ in matches}
        free_tracks = [tr for tr in live if id(tr) not in matched_ids]
        taken = {id(d) for _, d in matches}
        free_dets = [d for d in balls if id(d) not in taken]
        for tr in live:
            tr.measured = False
        for tr, d in matches:
            self._apply_match(tr, d, t)
        for tr in free_tracks:
            self._apply_miss(tr, t, dt, outlines)
        self._track_quiet(t, balls, detections)
        self._spawn(free_dets, t)
        self._retire(t)
        out = self._snapshot(t)
        if self._ref_ready and len(out) == self._ref_count:
            self.reference = (t, out)
        return out

    # ---------- association ----------
    def _gate(self, tr: Track, dt: float) -> float:
        return self.gate_base + self.gate_speed * tr.kf.speed * dt + 3.0 * tr.kf.pos_sigma

    def _penalty(self, tr: Track, d: Detection) -> float:
        """Extra matching cost when what the detection looks like clearly disagrees with what the track has been."""
        ev, lab = tr.evidence, d.label
        if lab is None or lab.confidence < 0.6 or ev.observations < 5 or ev.weight <= 0:
            return 0.0
        pen = 0.0
        if ev.eight_w / ev.weight > 0.8 and lab.kind != "eight":
            pen += 0.8
        if lab.kind == "eight" and ev.eight_w / ev.weight < 0.2:
            pen += 0.8
        colour = max(ev.colour_w, key=ev.colour_w.get) if ev.colour_w else None
        if (
            colour
            and ev.colour_w[colour] / ev.weight > 0.7
            and lab.colour
            and lab.colour != colour
            and lab.kind in ("solid", "stripe")
        ):
            pen += 0.6
        return pen

    def _associate(self, tracks: list[Track], dets: list[Detection], dt: float, wide: bool = False):
        if not tracks or not dets:
            return [], list(tracks), list(dets)
        cost = np.full((len(tracks), len(dets)), INF)
        for i, tr in enumerate(tracks):
            gate = (
                self.gate_base + self.reacquire_speed * dt + 3.0 * tr.kf.pos_sigma
                if wide
                else self._gate(tr, dt)
            )
            px, py = tr.kf.pos
            for j, d in enumerate(dets):
                dist = math.hypot(d.x_cm - px, d.y_cm - py)
                if dist <= gate:
                    pen = self._penalty(tr, d)
                    if wide and pen >= 0.5:
                        continue  # a long jump has to look like the same ball
                    cost[i, j] = dist / gate + pen
        rows, cols = linear_sum_assignment(cost)
        matched, used_t, used_d = [], set(), set()
        for i, j in zip(rows, cols, strict=True):
            if cost[i, j] < INF:
                matched.append((tracks[i], dets[j]))
                used_t.add(i)
                used_d.add(j)
        return (
            matched,
            [tr for i, tr in enumerate(tracks) if i not in used_t],
            [d for j, d in enumerate(dets) if j not in used_d],
        )

    # ---------- per-track updates ----------
    def _apply_match(self, tr: Track, d: Detection, t: float) -> None:
        tr.kf.update(d.x_cm, d.y_cm, sigma=MEASUREMENT_SIGMA.get(d.source, 0.5))
        self._cap_speed(tr.kf)
        tr.last_meas = (t, d.x_cm, d.y_cm, *tr.kf.vel)
        tr.hits += 1
        tr.consecutive_hits += 1
        tr.last_seen_t, tr.unseen_since, tr.occluded_since, tr.measured = t, None, None, True
        tr.last_kind, tr.last_conf = (d.label.kind if d.label else None), d.conf
        if d.conf >= 0.5 and self._clean_view(tr, d):
            tr.evidence.add(d.label)
            if tr.evidence.weight > 200:  # keep old evidence from drowning out new
                for f in ("weight", "cue_w", "eight_w", "solid_w", "stripe_w"):
                    setattr(tr.evidence, f, getattr(tr.evidence, f) / 2)
                tr.evidence.colour_w = {k: v / 2 for k, v in tr.evidence.colour_w.items()}
        if tr.status == "tentative" and tr.consecutive_hits >= self.confirm_hits:
            tr.status = "confirmed"
        elif tr.status in ("coasting", "occluded"):
            tr.status = "confirmed"
        self._update_rest(tr, t, d.x_cm, d.y_cm)

    def _clean_view(self, tr: Track, d: Detection) -> bool:
        """May this detection vote on the ball's identity? Only a sharp view of a ball that is not touching another:
        a blurred or merged crop is partly a neighbour's colours (a purple ball next to the white cue ball)."""
        if d.source not in QUIET_SOURCES or tr.kf.speed > EVIDENCE_MAX_SPEED:
            return False
        return all(
            math.hypot(d.x_cm - o.x_cm, d.y_cm - o.y_cm) >= 2.2 * self.table.ball_radius
            for o in self._frame_balls
            if o is not d
        )

    def _track_quiet(self, t: float, balls: list[Detection], detections: list[Detection]) -> None:
        """Balls on the table can only disappear (potted), never appear. At a quiet moment the detector is reliable,
        so take its count as the truth and clear any ghost track beyond it; between quiet moments the count only
        drops, by one per pot."""
        self._ref_ready = False
        quiet = (
            all(d.source in QUIET_SOURCES for d in balls)
            and not any(d.kind == "occluder" for d in detections)
            and all(tr.kf.speed < 10.0 for tr in self.tracks.values() if tr.measured)  # nothing is rolling
        )
        if not quiet:
            self._quiet_since = None
            self._ref_count = None
            return
        if self._quiet_since is None:
            self._quiet_since = t
        if t - self._quiet_since < QUIET_HOLD_S:
            return
        self.balls_on_table = len(balls)
        if len(balls) != self._ref_count:
            self._ref_count, self._ref_since = len(balls), t
        self._ref_ready = t - self._ref_since >= REFERENCE_HOLD_S
        alive = [tr for tr in self.tracks.values() if tr.status != "dead"]
        surplus = len(alive) - len(balls)
        if surplus <= 0:
            return
        # a ghost is a track nobody has seen for a full second, that is not hiding under an arm or at a pocket mouth
        ghosts = [
            a
            for a in alive
            if not a.measured
            and a.status == "coasting"
            and t - a.last_seen_t >= GHOST_UNSEEN_S
            and not any(
                math.hypot(a.kf.pos[0] - p.x, a.kf.pos[1] - p.y) <= 1.5 * p.radius for p in self.table.pockets
            )
        ]
        for tr in sorted(ghosts, key=lambda a: a.last_seen_t)[:surplus]:
            tr.status = "dead"
            self._end(tr, t, "ghost")

    def _update_rest(self, tr: Track, t: float, x: float, y: float) -> None:
        tr.recent.append((t, x, y))
        if tr.at_rest:
            ax, ay = tr.rest_anchor
            if math.hypot(x - ax, y - ay) > self.rest_leave:
                tr.at_rest, tr.rest_anchor = False, None
            else:
                tr.kf.hold_still()
                return
        window = [p for p in tr.recent if t - p[0] <= self.rest_window_s]
        if len(window) >= 4 and window[-1][0] - window[0][0] >= 0.8 * self.rest_window_s:
            xs, ys = np.array([p[1] for p in window]), np.array([p[2] for p in window])
            mx, my = float(xs.mean()), float(ys.mean())
            if np.max(np.hypot(xs - mx, ys - my)) <= self.rest_tol:
                tr.at_rest, tr.rest_anchor = True, (mx, my)
                tr.kf.hold_still()

    def _cap_speed(self, kf: BallKalman) -> None:
        sp = kf.speed
        if sp > MAX_SPEED:
            kf.x[2] *= MAX_SPEED / sp
            kf.x[3] *= MAX_SPEED / sp

    def _bound(self, kf: BallKalman) -> None:
        """A ball cannot leave the table: keep a (coasting) prediction on the cloth and bounce it off cushions.
        Inside a pocket zone it is let through, since that is where balls legitimately disappear."""
        x, y = kf.pos
        if self.table.pocket_at(x, y) is not None:
            return
        r, L, W = self.table.ball_radius, self.table.length, self.table.width
        nx, ny = min(max(x, r), L - r), min(max(y, r), W - r)
        if nx != x:
            kf.x[0], kf.x[2] = nx, -0.8 * kf.x[2]
        if ny != y:
            kf.x[1], kf.x[3] = ny, -0.8 * kf.x[3]

    def _heading_into_pocket(self, tr: Track) -> int | None:
        """Where the ball was last seen heading: a pocket zone it was already in, or one it would reach within
        a third of a second on its last measured course (with friction). None if it was not going into one."""
        if tr.last_meas is None:
            return None
        _, x, y, vx, vy = tr.last_meas
        pk = self.table.pocket_at(x, y)
        if pk is not None:
            return pk
        for p in self.table.pockets:
            if math.hypot(x - p.x, y - p.y) <= 1.4 * p.radius:
                return p.index
        sp = math.hypot(vx, vy)
        if sp < 15.0:
            return None
        for k in range(1, 40):  # step 8 ms along the course, slowing by rolling friction
            tt = k * 0.008
            travelled = max(0.0, sp * tt - 0.5 * tr.kf.friction * tt * tt)
            pk = self.table.pocket_at(x + vx / sp * travelled, y + vy / sp * travelled)
            if pk is not None:
                return pk
        return None

    def _inside_occluder(self, x: float, y: float, outlines: list[np.ndarray]) -> bool:
        margin = 2.0 * self.table.ball_radius
        return any(cv2.pointPolygonTest(o, (float(x), float(y)), True) >= -margin for o in outlines)

    def _apply_miss(self, tr: Track, t: float, dt: float, outlines: list[np.ndarray]) -> None:
        tr.consecutive_hits = 0
        if tr.unseen_since is None:
            tr.unseen_since = t
        x, y = tr.kf.pos
        if tr.status == "tentative":
            tr.status = "dead"  # a flicker that never became a ball
            return
        if self._inside_occluder(x, y, outlines):
            tr.occluded_since = tr.occluded_since if tr.occluded_since is not None else t
            tr.status = "occluded"
            if t - tr.occluded_since > self.occluded_max_s:
                tr.status = "dead"
                self._end(tr, t, "timeout")
            return
        tr.occluded_since = None
        tr.status = "coasting"
        gone = t - tr.unseen_since
        if not tr.at_rest and gone >= self.pocket_loss_s:
            pk = self._heading_into_pocket(tr)
            if pk is not None:
                tr.status = "dead"
                self._end(tr, t, "pocket", pk)
                if tr.last_seen_t - tr.born_t >= 1.0:  # an established ball left the table
                    self.balls_on_table = max(0, self.balls_on_table - 1)
                return
        limit = self.coast_rest_s if tr.at_rest or tr.kf.speed < 30 else self.coast_moving_s
        if gone > limit:
            tr.status = "dead"
            self._end(tr, t, "timeout")

    def _end(self, tr: Track, t: float, reason: str, pocket: int | None = None) -> None:
        ident = self._assigned.get(tr.id, (None, 0.0))[0]
        self.ended.append(
            EndedTrack(
                tr.id,
                t,
                reason,
                tr.last_meas[1:3] if tr.last_meas else tr.kf.pos,
                math.hypot(*tr.last_meas[3:5]) if tr.last_meas else tr.kf.speed,
                pocket,
                ident,
                np.array(tr.history, float).reshape(-1, 5),
                tr.last_seen_t,
            )
        )

    # ---------- birth and death ----------
    def _spawn(self, dets: list[Detection], t: float) -> None:
        """Start tracks for detections nothing claimed. A table holds at most `max_balls`, and only a confident
        detection may start a track: weak ones (smears, splits) are usually a known ball seen badly."""
        alive = [tr for tr in self.tracks.values() if tr.status != "dead"]
        r = self.table.ball_radius
        for d in sorted(dets, key=lambda d: -d.conf):
            if d.conf < self.spawn_conf:
                continue
            # right on top of an existing track: that ball again, not a new one
            if any(math.hypot(d.x_cm - a.kf.pos[0], d.y_cm - a.kf.pos[1]) < 1.2 * r for a in alive):
                continue
            cue_missing = (
                d.label is not None
                and d.label.kind == "cue"
                and not any(self._assigned.get(a.id, (None,))[0] == 0 for a in alive)
            )
            if len(alive) >= self.balls_on_table and not cue_missing:
                # The table is "full" of tracks, so one of them is stale (a ball that was lost and is now found
                # somewhere else). Hand the detection to the track that has gone unseen longest.
                stale = [a for a in alive if not a.measured and a.status in ("coasting", "occluded")]
                if not stale:
                    continue
                stale = [a for a in stale if d.source in QUIET_SOURCES and self._penalty(a, d) < 0.5]
                if not stale:
                    continue
                old = min(stale, key=lambda a: a.last_seen_t)
                self.relinks.append((t, old.id, old.kf.pos, (d.x_cm, d.y_cm)))
                old.kf = BallKalman(d.x_cm, d.y_cm, t)
                old.status, old.unseen_since, old.occluded_since = "confirmed", None, None
                old.at_rest, old.rest_anchor, old.last_seen_t, old.measured = False, None, t, True
                old.recent.clear()
                old.recent.append((t, d.x_cm, d.y_cm))
                old.last_meas = (t, d.x_cm, d.y_cm, 0.0, 0.0)
                old.evidence.add(d.label)
                continue
            tr = Track(self._next_id, BallKalman(d.x_cm, d.y_cm, t), t, last_seen_t=t)
            self._next_id += 1
            tr.last_kind, tr.last_conf = (d.label.kind if d.label else None), d.conf
            tr.last_meas = (t, d.x_cm, d.y_cm, 0.0, 0.0)
            tr.evidence.add(d.label)
            tr.recent.append((t, d.x_cm, d.y_cm))
            self.tracks[tr.id] = tr
            alive.append(tr)

    def _retire(self, t: float) -> None:
        for tid in [i for i, tr in self.tracks.items() if tr.status == "dead"]:
            del self.tracks[tid]
            self._assigned.pop(tid, None)

    # ---------- output ----------
    def _snapshot(self, t: float) -> list[TrackedBall]:
        shown = {i: tr for i, tr in self.tracks.items() if tr.status != "tentative"}
        self._assigned = (
            self.book.assign({i: tr.evidence for i, tr in shown.items()}, self.absent_identities)
            if shown
            else {}
        )
        out = []
        for i, tr in sorted(shown.items()):
            ident, conf = self._assigned.get(i, (None, 0.0))
            vx, vy = tr.kf.vel
            x, y = tr.kf.pos
            tr.history.append((t, x, y, vx, vy))
            out.append(
                TrackedBall(
                    i,
                    x,
                    y,
                    vx,
                    vy,
                    tr.kf.speed,
                    tr.at_rest,
                    tr.status,
                    tr.measured,
                    ident,
                    conf,
                    tr.last_kind,
                    tr.kf.pos_sigma,
                )
            )
        return out


class ByteTrackTracker:
    """Roboflow's ByteTrack (the `trackers` package, `pip install .[compare]`) behind the same interface, as a
    baseline to benchmark GatedTracker against.

    ByteTrack matches by box overlap (IoU). Boxes here are one ball wide, drawn in the top-down view, so a ball
    that moves more than a ball's width between frames has no overlap with its previous box."""

    def __init__(
        self,
        table: TableSpec,
        *,
        fps: float = 60.0,
        px_per_cm: float = 8.0,
        minimum_iou_threshold: float = 0.1,
        activation_threshold: float = 0.5,
        lost_buffer_s: float = 0.5,
        min_consecutive: int = 3,
    ):
        import supervision as sv
        from trackers import ByteTrackTracker as _ByteTrack

        self.table, self.px, self.sv = table, px_per_cm, sv
        self.bt = _ByteTrack(
            lost_track_buffer=max(1, int(lost_buffer_s * fps)),
            frame_rate=fps,
            track_activation_threshold=activation_threshold,
            minimum_consecutive_frames=min_consecutive,
            minimum_iou_threshold=minimum_iou_threshold,
            high_conf_det_threshold=0.6,
        )
        self.ended: list[EndedTrack] = []

    def update(self, t: float, detections: list[Detection]) -> list[TrackedBall]:
        balls = [d for d in detections if d.kind == "ball"]
        half = self.table.ball_radius * self.px
        xyxy = np.array(
            [
                [
                    d.x_cm * self.px - half,
                    d.y_cm * self.px - half,
                    d.x_cm * self.px + half,
                    d.y_cm * self.px + half,
                ]
                for d in balls
            ]
        ).reshape(-1, 4)
        det = self.sv.Detections(
            xyxy=xyxy, confidence=np.array([d.conf for d in balls]), class_id=np.zeros(len(balls), int)
        )
        res = self.bt.update(det, timestamp=t)
        out = []
        tid_arr = res.tracker_id if res.tracker_id is not None else []
        for box, tid in zip(res.xyxy, tid_arr, strict=True):
            if tid < 0:
                continue  # not (yet) a confirmed track
            x, y = (box[0] + box[2]) / 2 / self.px, (box[1] + box[3]) / 2 / self.px
            out.append(
                TrackedBall(
                    int(tid),
                    float(x),
                    float(y),
                    0.0,
                    0.0,
                    0.0,
                    False,
                    "confirmed",
                    True,
                    None,
                    0.0,
                    None,
                    0.0,
                )
            )
        return out
