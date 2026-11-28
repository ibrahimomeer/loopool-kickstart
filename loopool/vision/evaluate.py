"""Score a ball detector against hand-verified ground truth.

    python -m loopool.vision.evaluate test_videos/demo.mp4 \
        --calibration test_videos/demo.calibration.json --truth test_videos/demo.balls.json --detector classical
    python -m loopool.vision.evaluate ... --detector yolo --weights models/my-finetuned.pt

Ground truth is a JSON file of frames: {"frames": [{"t": 90, "balls": [{"x_cm": 12.6, "y_cm": 91.0,
"kind": "solid"}, ...]}]}. A detection counts as correct when it is within `--tol` cm of an unmatched ground-truth
ball (best one-to-one match). Reported per frame and in total: precision, recall, mean position error, and, where
the truth gives a `kind`, how often the solid / stripe / cue / eight call was right.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .calibration import Calibration
from .detector import BallDetector, Detection, make_detector
from .source import read_frame_at


@dataclass
class FrameScore:
    t: float
    truth: int
    detected: int
    tp: int
    fp: int
    fn: int
    errors_cm: list[float] = field(default_factory=list)
    kind_right: int = 0
    kind_total: int = 0

    @property
    def recall(self) -> float:
        return self.tp / self.truth if self.truth else 1.0

    @property
    def precision(self) -> float:
        return self.tp / self.detected if self.detected else 1.0


def score_frame(dets: list[Detection], truth: list[dict], t: float, tol_cm: float = 2.0) -> FrameScore:
    balls = [d for d in dets if d.kind == "ball"]  # occluders are not balls
    fs = FrameScore(t, len(truth), len(balls), 0, 0, 0)
    if balls and truth:
        cost = np.array([[np.hypot(d.x_cm - g["x_cm"], d.y_cm - g["y_cm"]) for g in truth] for d in balls])
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols, strict=True):
            if cost[i, j] <= tol_cm:
                fs.tp += 1
                fs.errors_cm.append(float(cost[i, j]))
                want = truth[j].get("kind")
                if want:
                    fs.kind_total += 1
                    got = balls[i].label.kind if balls[i].label else "unknown"
                    fs.kind_right += int(got == want)
    fs.fp, fs.fn = fs.detected - fs.tp, fs.truth - fs.tp
    return fs


def evaluate(
    detector: BallDetector, video: str | Path, cal: Calibration, truth: dict, tol_cm: float = 2.0
) -> list[FrameScore]:
    out = []
    for fr in truth["frames"]:
        image = read_frame_at(video, fr["t"]).image
        out.append(score_frame(detector.detect(image, cal), fr["balls"], fr["t"], tol_cm))
    return out


def summarise(scores: list[FrameScore]) -> dict:
    tp, fp, fn = sum(s.tp for s in scores), sum(s.fp for s in scores), sum(s.fn for s in scores)
    errs = [e for s in scores for e in s.errors_cm]
    kt, kr = sum(s.kind_total for s in scores), sum(s.kind_right for s in scores)
    return {
        "frames": len(scores),
        "truth_balls": tp + fn,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "mean_error_cm": float(np.mean(errs)) if errs else None,
        "max_error_cm": float(np.max(errs)) if errs else None,
        "kind_accuracy": kr / kt if kt else None,
        "kind_checked": kt,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a ball detector against hand-verified ground truth.")
    ap.add_argument("video", type=Path)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--detector", choices=["classical", "yolo"], default="classical")
    ap.add_argument("--weights", type=Path, help="YOLO weights (for --detector yolo)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tol", type=float, default=2.0, help="match radius in cm")
    args = ap.parse_args(argv)
    try:
        cal = Calibration.load(args.calibration)
        truth = json.loads(args.truth.read_text())
        kw = (
            {"weights": args.weights, "imgsz": args.imgsz, "conf": args.conf}
            if args.detector == "yolo"
            else {}
        )
        scores = evaluate(make_detector(args.detector, **kw), args.video, cal, truth, args.tol)
    except (FileNotFoundError, ValueError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for s in scores:
        print(
            f"t={s.t:>6.1f}  truth {s.truth:2d}  detected {s.detected:2d}  recall {s.recall:5.0%}  precision {s.precision:5.0%}"
        )
    print(json.dumps(summarise(scores), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
