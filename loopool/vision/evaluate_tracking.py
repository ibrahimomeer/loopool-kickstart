"""Score a tracker on a recording without hand-labelled trajectories.

There is no ground-truth trajectory file for the demo video, so the yardstick is built from what can be trusted:
the detector's output during QUIET moments (every ball a sharp blob, nothing over the table). From those it
derives, with no hand input:

  * how many balls are on the table at each quiet stretch (so how many were potted, and between when);
  * which balls sat still across a shot (same spot before and after).

and scores a tracker against them:

  conservation      at quiet moments, the tracker holds as many balls as the detector sees
  resting stability  a ball that did not move keeps the same track id from one quiet stretch to the next
  pot recall         every real pot has a pocket exit from an established track inside its window
  extra pot exits    pocket exits from established tracks outside any pot window (false pots)
  teleports          a measured ball jumping further in one frame than a hard break could carry it
  id fragmentation   track ids used per ball on the table at the start (1.0 is perfect)
  rest jitter        how much a resting ball's reported position wanders (mean std, cm)

    python -m loopool.vision.evaluate_tracking out/demo.detections.json.gz \
        --calibration test_videos/demo.calibration.json --tracker gated
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import Calibration
from .detections import FrameDetections, load_detections
from .tracker import ByteTrackTracker, GatedTracker, TrackedBall


@dataclass(frozen=True)
class QuietStretch:
    start: float
    end: float
    count: int
    index: int  # frame index in the recording where the stretch ends (a good "after the shot" frame)
    balls: tuple[tuple[float, float], ...]  # ball positions (cm) at the end of the stretch


def is_quiet(f: FrameDetections) -> bool:
    return all(d.source in ("blob", "rack") for d in f.detections if d.kind == "ball") and not any(
        d.kind == "occluder" for d in f.detections
    )


def quiet_stretches(frames: list[FrameDetections], min_s: float = 1.0) -> list[QuietStretch]:
    out: list[QuietStretch] = []
    cur: list | None = None  # [start, end, count, index, balls]
    for f in frames:
        balls = tuple((d.x_cm, d.y_cm) for d in f.detections if d.kind == "ball")
        if is_quiet(f):
            if cur and cur[2] == len(balls):
                cur[1], cur[3], cur[4] = f.t, f.index, balls
            else:
                if cur:
                    out.append(QuietStretch(*cur))
                cur = [f.t, f.t, len(balls), f.index, balls]
        elif cur:
            out.append(QuietStretch(*cur))
            cur = None
    if cur:
        out.append(QuietStretch(*cur))
    return [s for s in out if s.end - s.start >= min_s]


def pot_windows(stretches: list[QuietStretch]) -> list[tuple[float, float, int]]:
    """(start, end, balls_lost) between consecutive quiet stretches where the count dropped."""
    return [
        (a.end, b.start, a.count - b.count)
        for a, b in zip(stretches, stretches[1:], strict=False)
        if b.count < a.count
    ]


@dataclass
class TrackingReport:
    tracker: str
    frames: int
    ms_per_frame: float
    track_ids: int
    conservation: float
    resting_stability: float | None
    resting_pairs: int
    pots_true: int
    pots_found: int
    extra_pot_exits: int
    teleports: int
    relinks: int
    id_fragmentation: float
    rest_jitter_cm: float | None

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def run_tracker(tracker, frames: list[FrameDetections]) -> tuple[list[list[TrackedBall]], float]:
    t0 = time.perf_counter()
    out = [tracker.update(f.t, f.detections) for f in frames]
    return out, (time.perf_counter() - t0) / max(1, len(frames)) * 1000


def evaluate_tracker(
    name: str, tracker, frames: list[FrameDetections], *, established_s: float = 1.0
) -> TrackingReport:
    tracked, ms = run_tracker(tracker, frames)
    by_index = {f.index: i for i, f in enumerate(frames)}
    stretches = quiet_stretches(frames)
    ids = {b.track_id for fr in tracked for b in fr}

    # conservation: at the end of each quiet stretch the tracker holds the balls the detector sees
    ok = sum(len(tracked[by_index[s.index]]) == s.count for s in stretches)
    conservation = ok / len(stretches) if stretches else 1.0

    # resting stability: a ball at the same spot in consecutive quiet stretches keeps its id
    same = total = 0
    for a, b in zip(stretches, stretches[1:], strict=False):
        ta, tb = tracked[by_index[a.index]], tracked[by_index[b.index]]
        for pa in ta:
            near_b = [q for q in tb if math.hypot(q.x - pa.x, q.y - pa.y) < 0.4]
            if near_b and any(math.hypot(x - pa.x, y - pa.y) < 0.4 for x, y in a.balls):
                total += 1
                same += near_b[0].track_id == pa.track_id
    # pots: pocket exits from established tracks (ones that had been alive at least `established_s`)
    ended = getattr(tracker, "ended", [])
    first_seen: dict[int, float] = {}
    for f, fr in zip(frames, tracked, strict=True):
        for b in fr:
            first_seen.setdefault(b.track_id, f.t)
    exits = [
        e
        for e in ended
        if e.reason == "pocket" and e.end_t - first_seen.get(e.track_id, e.end_t) >= established_s
    ]
    windows = pot_windows(stretches)
    found = sum(any(a - 0.5 <= e.end_t <= b + 0.5 for e in exits) for a, b, _ in windows)
    extra = [e for e in exits if not any(a - 0.5 <= e.end_t <= b + 0.5 for a, b, _ in windows)]

    # teleports: measured balls that jump too far between consecutive frames
    jumps = 0
    relinked = {
        (round(t, 4), tid) for t, tid, _, _ in getattr(tracker, "relinks", [])
    }  # lost ball found again: by design
    last: dict[int, tuple[float, float, float]] = {}
    for f, fr in zip(frames, tracked, strict=True):
        for b in fr:
            if b.measured and b.track_id in last:
                t0, x0, y0 = last[b.track_id]
                if (
                    f.t > t0
                    and math.hypot(b.x - x0, b.y - y0) / (f.t - t0) > 1500
                    and (round(f.t, 4), b.track_id) not in relinked
                ):
                    jumps += 1
            if b.measured:
                last[b.track_id] = (f.t, b.x, b.y)

    # jitter of resting balls: std of reported position over each run of at-rest frames
    stds = []
    runs: dict[int, list[tuple[float, float]]] = {}
    for fr in tracked + [[]]:
        live = {b.track_id for b in fr if b.at_rest}
        for tid in list(runs):
            if tid not in live:
                pts = np.array(runs.pop(tid))
                if len(pts) >= 30:
                    stds.append(float(np.hypot(pts[:, 0].std(), pts[:, 1].std())))
        for b in fr:
            if b.at_rest:
                runs.setdefault(b.track_id, []).append((b.x, b.y))
    start_balls = stretches[0].count if stretches else 1
    return TrackingReport(
        name, len(frames), ms, len(ids), conservation, same / total if total else None, total,
        len(windows), found, len(extra), jumps, len(getattr(tracker, "relinks", [])), len(ids) / start_balls, float(np.mean(stds)) if stds else None,
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a tracker on cached detections.")
    ap.add_argument("detections", type=Path)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--tracker", choices=["gated", "bytetrack"], default="gated")
    ap.add_argument("--iou", type=float, default=0.1, help="ByteTrack minimum IoU to match")
    args = ap.parse_args(argv)
    try:
        cal = Calibration.load(args.calibration)
        frames, _ = load_detections(args.detections)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    tr = (
        GatedTracker(cal.table)
        if args.tracker == "gated"
        else ByteTrackTracker(cal.table, minimum_iou_threshold=args.iou)
    )
    print(json.dumps(evaluate_tracker(args.tracker, tr, frames).to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
