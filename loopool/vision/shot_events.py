"""The physics events inside one shot, worked out from tracked ball positions (no learning, no LLM).

Pure functions over `frames`, a list of (t, [TrackedBall]) covering the shot. The segmenter (shots.py) calls them.

Why they are written the way they are (lessons from the demo video, see CHANGELOG.md Phase 3):
  * Track ids are NOT stable through a hard shot, but a ball sitting still keeps its identity. So "which ball was
    hit / potted" is read from the resting snapshots BEFORE the shot, never from a track in motion.
  * The tracker holds ghost tracks on the cue stick, hand and arm, which also skew its live ball count. So a shot
    is only believed when an established resting ball leaves its spot fast (shots.py), and a pot only with
    positive evidence: a pocket exit seen on its track, or a firmly read number.
  * Cushion hits use measured (detected) positions only: a coasting track is bounced off the cushion by the
    tracker's own bound, which is not evidence.
  * At a stop shot the cue ball's track can ride on with the ball it hit. So the ball that was hit is located from
    where the cue ball was just BEFORE anything moved, and cushion hits after the first contact are not attributed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import TableSpec
from .shotrecord import CushionHit, FirstContact, Pot, RestBall, SpinEstimate
from .tracker import EndedTrack, TrackedBall

Frames = Sequence[tuple[float, Sequence[TrackedBall]]]

DEPART_NEAR_CM = 0.9  # a ball is still "at its spot" while a resting track is this close
CONTACT_GAP_MAX_CM = (
    8.0  # how far the cue ball may be from a ball that starts moving and still be the one hit it
)
CUSHION_REACH_CM = 1.3  # a ball centre this close to the cushion line (beyond one radius) counts as touching
PATH_HZ = 20.0
HIT_SPEED_MIN = 50.0  # cm/s: a ball the cue ball struck leaves at least this fast


# ---------------------------------------------------------------- following the cue ball through the shot
@dataclass(frozen=True)
class CueSample:
    t: float
    x: float
    y: float
    vx: float
    vy: float
    speed: float
    measured: bool
    track_id: int


def follow_cue(frames: Frames, cue_track: int, seen_before: set[int]) -> list[CueSample | None]:
    """The cue ball's state in every frame, or None where it was lost.

    The tracker may lose a fast ball (blur, a collision) and start a NEW track for it. When the cue's own track is
    not being measured, a track that has never been seen before (not at rest before the shot, not seen earlier in
    it) and that is measured near where the cue ball should be takes over. A ball that was already on the table
    (the one the cue just hit) never takes over: it is a different ball even when it appears at the same spot."""
    seen = set(seen_before)
    cur = cue_track
    last: CueSample | None = None  # the last real measurement
    out: list[CueSample | None] = []
    for t, balls in frames:
        by_id = {b.track_id: b for b in balls}
        new_ids = [b for b in balls if b.track_id not in seen]
        cur_b = by_id.get(cur)
        chosen: TrackedBall | None = None
        if cur_b is not None and cur_b.measured:
            chosen = cur_b
        elif last is not None:
            dt = t - last.t
            sp = last.speed
            travel = max(0.0, sp * dt - 10.0 * dt * dt)
            ux, uy = (last.vx / sp, last.vy / sp) if sp > 1e-6 else (0.0, 0.0)
            px, py = last.x + ux * travel, last.y + uy * travel
            gate = min(60.0, 3.0 + 1.3 * sp * dt)
            near = [
                b for b in new_ids if b.measured and not b.at_rest and math.hypot(b.x - px, b.y - py) <= gate
            ]
            if near:
                chosen = min(near, key=lambda b: math.hypot(b.x - px, b.y - py))
                cur = chosen.track_id
            elif cur_b is not None:
                chosen = cur_b  # not measured right now: keep its coasting estimate
        elif cur_b is not None:
            chosen = cur_b
        if chosen is None:
            out.append(None)
        else:
            s = CueSample(
                t, chosen.x, chosen.y, chosen.vx, chosen.vy, chosen.speed, chosen.measured, chosen.track_id
            )
            out.append(s)
            if chosen.measured:
                last = s
        for b in balls:
            seen.add(b.track_id)
    return out


def cue_speed_stats(cue: Sequence[CueSample | None], start_t: float) -> tuple[float | None, float | None]:
    """(launch speed, peak speed) in cm/s from measured samples. Launch is the strongest reading in the first 0.3 s;
    both are taken after a 3-sample median so one noisy frame cannot set them."""
    pts = [(s.t, s.speed) for s in cue if s is not None and s.measured]
    if len(pts) < 3:
        return None, None
    sp = np.array([p[1] for p in pts])
    med = np.array([float(np.median(sp[max(0, i - 1) : i + 2])) for i in range(len(sp))])
    ts = np.array([p[0] for p in pts])
    early = med[ts <= start_t + 0.3]
    launch = float(early.max()) if len(early) else None
    return launch, float(med.max())


def cue_path_20hz(cue: Sequence[CueSample | None]) -> list[tuple[float, float, float]]:
    """(t, x, y) of the cue ball at about 20 samples a second (every sample is kept when the video is slower)."""
    out: list[tuple[float, float, float]] = []
    last_t = -math.inf
    for s in cue:
        if s is not None and s.t - last_t >= 1.0 / PATH_HZ - 1e-6:
            out.append((s.t, s.x, s.y))
            last_t = s.t
    return out


# ---------------------------------------------------------------- first contact
@dataclass(frozen=True)
class Departure:
    t: float  # when the ball left its spot
    peak_speed: (
        float | None
    )  # its fastest measured speed in the next 0.25 s (None: its track was not seen moving)


def departures(frames: Frames, balls: Sequence[RestBall], need: int = 2) -> list[Departure | None]:
    """For each resting ball, when it first left its spot (None: it never did) and how fast it went. It has left
    when no still track is left within DEPART_NEAR_CM of the spot for `need` frames in a row. A ball hidden under an
    arm keeps a coasting track at its spot (still), so being hidden does not count as leaving."""
    out: list[Departure | None] = []
    for rb in balls:
        run, first, dep = 0, None, None
        for t, bl in frames:
            there = any(
                math.hypot(b.x - rb.x, b.y - rb.y) <= DEPART_NEAR_CM and (b.at_rest or b.speed < 8.0)
                for b in bl
            )
            if there:
                run, first = 0, None
            else:
                if run == 0:
                    first = t
                run += 1
                if run >= need:
                    dep = first
                    break
        if dep is None:
            out.append(None)
            continue
        speeds = [
            b.speed
            for t, bl in frames
            if dep <= t <= dep + 0.25
            for b in bl
            if b.track_id == rb.track_id and b.measured
        ]
        out.append(Departure(dep, max(speeds) if speeds else None))
    return out


def _cue_at(cue: Sequence[CueSample | None], t: float, max_dt: float = 0.1) -> CueSample | None:
    """The cue ball at time t: the nearest sample within max_dt, or else the last measured one carried forward
    along its own velocity for up to 0.4 s (a fast ball is often not detected for a few frames)."""
    best, best_dt = None, max_dt
    for s in cue:
        if s is not None and abs(s.t - t) <= best_dt:
            best, best_dt = s, abs(s.t - t)
    if best is not None:
        return best
    before = [s for s in cue if s is not None and s.measured and s.t < t]
    if not before or t - before[-1].t > 0.4:
        return None
    s, dt = before[-1], t - before[-1].t
    return CueSample(t, s.x + s.vx * dt, s.y + s.vy * dt, s.vx, s.vy, s.speed, False, s.track_id)


def first_contact(
    frames: Frames,
    before: Sequence[RestBall],
    cue_index: int,
    cue: Sequence[CueSample | None],
    table: TableSpec,
    start_t: float,
) -> FirstContact | None:
    """Which ball the cue ball hit first: of the balls that were resting before the shot, the first one to be
    struck (it leaves its spot fast), and, when several start in the same instant (the break), the one the cue ball
    was heading for.

    The cue ball is located just BEFORE the first ball moves, never after: a collision lets the tracker's cue
    track ride on with the struck ball, so the "cue ball" seen after contact is the wrong ball."""
    others = [(i, rb) for i, rb in enumerate(before) if i != cue_index]
    deps = departures(frames, [rb for _, rb in others])
    frame_dt = _median_dt(frames)
    cands = []  # (departure time, ball)
    for (_, rb), dp in zip(others, deps, strict=True):
        if dp is None or dp.t < start_t - 0.02:
            continue
        if dp.peak_speed is not None and dp.peak_speed < HIT_SPEED_MIN:
            continue  # nudged, not struck: a hand or the stick brushing a ball leaves at 30-40 cm/s
        cands.append((dp.t, rb))
    # A ghost track beside the cue ball (the stick tip, say) would "depart" with the stroke and look like a ball
    # that was hit. Balls whose number the camera knows take precedence; an unnamed one is used only if no named
    # ball moved.
    cands = [c for c in cands if c[1].identity is not None] or cands
    if not cands:
        return None
    t_first = min(c[0] for c in cands)
    tied = [c for c in cands if c[0] <= t_first + 2.5 * frame_dt]
    t_ref = t_first - 1.5 * frame_dt
    ref = _cue_at(cue, t_ref)
    if ref is not None:
        # The ball the cue ball was heading for is the one nearest to it just before anything moved. The cue ball is
        # still a few cm short of touching then (it moves speed/60 cm a frame), so a true contact leaves a gap of up
        # to about speed/30 + a few cm of position noise.
        scored = sorted(
            ((math.hypot(ref.x - rb.x, ref.y - rb.y) - table.ball_diameter, d, rb) for d, rb in tied),
            key=lambda c: (
                c[0],
                c[1],
            ),  # nearest first; RestBalls themselves are not orderable (ties in a rack)
        )
        gap, d, rb = scored[0]
        allowed = ref.speed / 30.0 + CONTACT_GAP_MAX_CM / 2
        if gap <= allowed + CONTACT_GAP_MAX_CM:
            conf = 0.95 - 0.05 * max(0.0, gap - allowed)
            if len(scored) > 1 and scored[1][0] <= gap + 2.0:
                conf -= 0.1  # two balls equally close to where the cue ball was heading: a double hit, a tight cluster
            if rb.identity is None:
                conf *= 0.8
            return FirstContact(d, rb.identity, rb.x, rb.y, round(gap, 2), max(0.3, conf))
    # The cue ball was not seen heading for any of them (a fast, blurred ball). Of the balls that started first, take
    # the one nearest where the cue ball started: on the break that is the head ball of the rack.
    cx, cy = before[cue_index].x, before[cue_index].y
    d, rb = min(tied, key=lambda c: math.hypot(c[1].x - cx, c[1].y - cy))
    conf = 0.35 * (0.8 if rb.identity is None else 1.0)
    return FirstContact(d, rb.identity, rb.x, rb.y, None, conf)


def _median_dt(frames: Frames) -> float:
    ts = [t for t, _ in frames[:50]]
    d = np.diff(ts)
    return float(np.median(d)) if len(d) else 1 / 60


# ---------------------------------------------------------------- cushions
def cushion_hits(
    frames: Frames,
    table: TableSpec,
    cue_ids: set[int],
    contact_t: float | None = None,
    window_s: float = 0.1,
) -> list[CushionHit]:
    """Cushion contacts: a ball whose centre comes within one radius (+ a little) of a cushion line, having been
    approaching it, and then leaves it again. Measured positions only; contacts inside a pocket mouth ignored.

    Which ball it was: "cue" before the first contact (the cue ball is then the only ball moving). After it, "ball":
    a collision lets the cue ball's track ride on with the ball it hit, so who bounced is not known from the track.
    The rules only ask whether ANYTHING reached a cushion after contact."""
    series: dict[int, list[tuple[float, float, float, int | None]]] = {}
    for t, balls in frames:
        for b in balls:
            if b.measured:
                series.setdefault(b.track_id, []).append((t, b.x, b.y, b.identity))
    r = table.ball_radius
    reach = r + CUSHION_REACH_CM
    hits: list[CushionHit] = []
    for tid, rows in series.items():
        if len(rows) < 5:
            continue
        ts = np.array([q[0] for q in rows])
        for rail in table.rails:
            d = np.array([rail.distance(q[1], q[2]) for q in rows])
            for k in np.flatnonzero(d <= reach):
                win = np.flatnonzero(np.abs(ts - ts[k]) <= window_s)
                if d[k] > d[win].min() + 1e-9:
                    continue
                pre = win[ts[win] < ts[k] - 0.01]
                post = win[ts[win] > ts[k] + 0.01]
                if len(pre) == 0 or len(post) == 0:
                    continue
                approach = float(d[pre].max() - d[k])
                leave = float(d[post].max() - d[k])
                if approach < 0.8 or leave < 0.5:
                    continue
                x, y = rows[k][1], rows[k][2]
                if _near_pocket(table, x, y):
                    continue
                first = int(pre[0])
                vn = float((d[first] - d[k]) / max(1e-3, ts[k] - ts[first]))
                cue_alone = contact_t is None or ts[k] < contact_t - 0.02
                who = "cue" if tid in cue_ids and cue_alone else "ball"
                hits.append(CushionHit(float(ts[k]), rail.name, who, rows[k][3], x, y, vn))
    hits.sort(key=lambda h: h.t)
    out: list[CushionHit] = []
    for h in hits:  # the same bounce seen on two track ids (or on neighbouring samples) is one hit
        if any(
            o.rail == h.rail and abs(o.t - h.t) <= 0.1 and math.hypot(o.x - h.x, o.y - h.y) <= 6.0
            for o in out
        ):
            continue
        out.append(h)
    return out


def _near_pocket(table: TableSpec, x: float, y: float) -> bool:
    return any(math.hypot(x - p.x, y - p.y) <= 1.3 * p.radius for p in table.pockets)


# ---------------------------------------------------------------- spin (an estimate)
def spin_estimate(
    cue: Sequence[CueSample | None],
    frames: Frames,
    contact: FirstContact | None,
    struck_track: int | None,
) -> SpinEstimate:
    """Vertical spin from where the cue ball goes just after it hits a ball, compared with the struck ball's line.

    With no spin ("stun") the cue ball leaves along the tangent line, at 90 degrees to the struck ball's
    direction; top spin ("follow") bends it forward of that line, back spin ("draw") backward. The signed angle
    `deflection_deg` is the angle of the cue ball's path above the tangent line, positive toward the struck ball's
    direction: roughly +90 follow on a dead-straight shot, 0 stun, -90 draw. A cue ball that nearly stops is a
    stun. This is an estimate: confidence is capped at 0.6 and is low when the cue ball travelled only a few
    centimetres in the 0.2 s window (a few mm of position noise is then several degrees)."""
    if contact is None or struck_track is None:
        return SpinEstimate()
    tc = contact.t
    obj = [(t, b) for t, bl in frames for b in bl if b.track_id == struck_track and b.measured]
    if len(obj) < 3:
        return SpinEstimate()
    p0 = (contact.x, contact.y)
    after = [(t, b) for t, b in obj if tc + 0.1 <= t <= tc + 0.25]
    if len(after) < 2:
        return SpinEstimate()
    ox, oy = after[-1][1].x - p0[0], after[-1][1].y - p0[1]
    olen = math.hypot(ox, oy)
    if olen < 6.0:
        return SpinEstimate(note="estimate: the struck ball moved too little to give a direction")
    nx, ny = ox / olen, oy / olen
    pre = [s for s in cue if s is not None and s.measured and tc - 0.15 <= s.t <= tc - 0.02]
    post = [s for s in cue if s is not None and s.measured and tc + 0.08 <= s.t <= tc + 0.3]
    if len(pre) < 2 or len(post) < 3:
        return SpinEstimate(note="estimate: the cue ball was not followed through the hit")
    v_in = np.array([pre[-1].x - pre[0].x, pre[-1].y - pre[0].y]) / max(1e-3, pre[-1].t - pre[0].t)
    in_n = float(v_in @ np.array([nx, ny]))
    if in_n < 20.0:
        return SpinEstimate(note="estimate: too glancing a hit to read")
    ts = np.array([s.t for s in post])
    xs = np.array([s.x for s in post])
    ys = np.array([s.y for s in post])
    vx = float(np.polyfit(ts, xs, 1)[0])
    vy = float(np.polyfit(ts, ys, 1)[0])
    out_speed = math.hypot(vx, vy)
    out_n = vx * nx + vy * ny
    out_t = abs(-vx * ny + vy * nx)
    path_len = out_speed * (ts[-1] - ts[0])
    sigma = math.degrees(math.atan2(0.4, max(path_len, 0.5)))  # ~4 mm of noise over the path travelled
    if out_speed < 15.0:
        label, defl = "stun", 0.0
    else:
        defl = math.degrees(math.atan2(out_n, out_t))
        label = "follow" if defl > 8.0 else "draw" if defl < -8.0 else "stun"
    margin = min(abs(defl) / max(sigma, 1.0), 4.0) if label != "stun" else min(8.0 / max(sigma, 1.0), 4.0)
    conf = min(0.6, 0.15 * margin) * (1.0 if contact.confidence >= 0.6 else 0.6)
    return SpinEstimate(label, round(conf, 2), round(defl, 1))


# ---------------------------------------------------------------- matching the resting snapshots
UNMOVED_CM = (
    0.8  # a ball this close to where it was has not moved: it is the same ball whatever its label says
)
POT_IDENTITY_CONF_MIN = (
    0.2  # a vanished ball with no pocket exit is a pot only if its number is this well known
)


PATH_PAIR_CM = 3.5  # an exit track that passed this close to a ball's spot is taken to have carried that ball


def _pot_time(e: EndedTrack) -> float:
    """When the ball went in: the last frame it was seen. (The track only ends a moment later, once the tracker has
    waited to be sure it is not a flicker.)"""
    return e.last_seen_t if e.last_seen_t is not None else e.end_t


def _passes_over(e: EndedTrack, rb: RestBall) -> float:
    """How close the ended track's PATH (as a polyline: a fast ball is 10 cm between frames) came to where the
    resting ball sat; inf if it has no path."""
    h = e.history
    if len(h) == 0:
        return math.inf
    pts = h[:, 1:3]
    if len(pts) == 1:
        return float(math.hypot(pts[0, 0] - rb.x, pts[0, 1] - rb.y))
    a, b = pts[:-1], pts[1:]
    ab = b - a
    ap = np.array([rb.x, rb.y]) - a
    denom = np.maximum((ab * ab).sum(axis=1), 1e-9)
    u = np.clip((ap * ab).sum(axis=1) / denom, 0.0, 1.0)
    nearest = a + ab * u[:, None]
    return float(np.min(np.hypot(nearest[:, 0] - rb.x, nearest[:, 1] - rb.y)))


def _same_number(a: RestBall, b: RestBall) -> bool:
    return a.identity is not None and a.identity == b.identity


def _different_number(a: RestBall, b: RestBall) -> bool:
    return a.identity is not None and b.identity is not None and a.identity != b.identity


def match_rest(before: Sequence[RestBall], after: Sequence[RestBall]) -> list[tuple[int | None, float]]:
    """For each ball in `before`, the index of the ball in `after` that is the same ball and the match cost
    (None = it has no counterpart: it left the table). A ball that has not moved is matched on position, whatever
    its label now says (labels flicker). A ball that moved is matched on its number: the same number on both sides
    is a cheap match at any distance, a different number a dear one, an unknown number falls back to distance.
    The assignment is global (Hungarian), so with more balls before than after, the balls that find no partner are
    the ones that left."""
    if not before or not after:
        return [(None, 0.0)] * len(before)
    C = np.zeros((len(before), len(after)))
    for i, b in enumerate(before):
        for j, a in enumerate(after):
            d = math.hypot(a.x - b.x, a.y - b.y)
            unmoved = d <= UNMOVED_CM
            if unmoved:
                C[i, j] = (
                    0.0 if _same_number(b, a) else 0.5
                )  # it has not moved: the same ball, whatever the label
            elif _same_number(b, a):
                C[i, j] = 1.0 + 0.01 * d
            elif _different_number(b, a):
                C[i, j] = 15.0 + 0.05 * d
            else:
                C[i, j] = 4.0 + 0.1 * d
    rows, cols = linear_sum_assignment(C)
    out: list[tuple[int | None, float]] = [(None, 0.0)] * len(before)
    for r_, c_ in zip(rows, cols, strict=True):
        out[r_] = (int(c_), float(C[r_, c_]))
    return out


def resolve_pots(
    before: Sequence[RestBall],
    after: Sequence[RestBall],
    exits: Sequence[EndedTrack],
    cue_index: int | None = None,
) -> tuple[list[Pot], list[int], list[str]]:
    """Which balls were potted, into which pocket, and when. Returns (pots, indices into `before`, notes).

    A ball is potted when it was on the table before the shot and has no counterpart after it, or when its own
    track ran into a pocket (unless the same number is still on the table: tracks swap at a stop shot, and the
    exit then belongs to another ball). But a vanished ball only counts as potted on POSITIVE evidence: a pocket
    exit seen for it, or a number the camera knew well. A track that appears around the cue stick or an arm and
    vanishes again (a "ghost") has neither, so it is reported in the notes and not as a pot. The cue ball needs
    the exit: "not found after the shot" is not a scratch."""
    notes: list[str] = []
    matches = match_rest(before, after)
    exit_tracks = {e.track_id: e for e in exits}
    vanished = [i for i, (j, _) in enumerate(matches) if j is None]
    for i, (j, _) in enumerate(matches):
        if j is not None and before[i].track_id in exit_tracks and not _same_number(before[i], after[j]):
            vanished.append(i)
    vanished.sort()
    assigned: dict[int, EndedTrack] = {}
    used: set[int] = set()
    for i in vanished:
        e = exit_tracks.get(before[i].track_id)
        if e is not None:
            assigned[i] = e
            used.add(e.track_id)
    left_rows = [i for i in vanished if i not in assigned]
    left_exits = [e for e in exits if e.track_id not in used]
    for i in list(left_rows):  # an exit that carries the same number
        same = [e for e in left_exits if e.identity is not None and e.identity == before[i].identity]
        if len(same) == 1:
            assigned[i] = same[0]
            left_exits.remove(same[0])
            left_rows.remove(i)
    # At a stop shot the cue ball's track can carry straight on as the ball it hit and run into the pocket with it.
    # Such an exit belongs to the vanished ball whose spot the track passed over.
    pairs = sorted(
        ((_passes_over(e, before[i]), i, e) for i in left_rows for e in left_exits),
        key=lambda x: x[0],
    )
    for dist, i, e in pairs:
        if dist <= PATH_PAIR_CM and i in left_rows and e in left_exits:
            assigned[i] = e
            left_rows.remove(i)
            left_exits.remove(e)
    if len(left_rows) == 1 and len(left_exits) == 1:
        row, ex = left_rows[0], left_exits[0]
        clash = (
            ex.identity is not None
            and before[row].identity is not None
            and ex.identity != before[row].identity
        )
        if (
            not clash
        ):  # the one pot with no exit of its own and the one exit with no ball of its own go together
            assigned[row] = ex
            left_exits.remove(ex)
            left_rows.remove(row)
    pots: list[Pot] = []
    rows: list[int] = []
    for i in vanished:
        e = assigned.get(i)
        ident = before[i].identity
        known = ident is not None and before[i].identity_conf >= POT_IDENTITY_CONF_MIN
        if i == cue_index:
            credible = e is not None
        else:
            credible = e is not None or known
        if not credible:
            what = "the cue ball" if i == cue_index else f"a ball ({ident if ident else 'unnamed'})"
            notes.append(f"{what} vanished with no pocket exit and no firm identity: not counted as a pot")
            continue
        conf = 0.9 if (e is not None and ident is not None) else 0.7 if e is not None else 0.55
        if ident is not None:
            conf *= 0.75 + 0.25 * min(1.0, before[i].identity_conf)
        pots.append(
            Pot(
                ident,
                e.pocket if e else None,
                round(_pot_time(e), 3) if e else None,
                round(conf, 2),
                e is not None,
            )
        )
        rows.append(i)
    if left_exits:
        notes.append(f"{len(left_exits)} pocket exit(s) with no ball to belong to were ignored")
    order = sorted(range(len(pots)), key=lambda k: (pots[k].t is None, pots[k].t or 0.0))
    return [pots[k] for k in order], [rows[k] for k in order], notes
