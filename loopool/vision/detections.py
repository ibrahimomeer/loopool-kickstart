"""Run a detector over a whole recording, in parallel, and keep the result on disk.

Detection is the slow stage (tens of ms per 1080p frame), while everything after it (tracking, shot events,
rules) is fast. Caching the detections lets those later stages be developed and tested in seconds, on every
frame of the real video, and keeps a replay deterministic.

    python -m loopool.vision.detections test_videos/demo.mp4 \
        --calibration test_videos/demo.calibration.json --out out/demo.detections.json.gz --workers 6

The cache is gzipped JSON (never pickle: a cache file is data, and loading it must not be able to run code).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .ballid import BallLabel
from .calibration import Calibration
from .detector import ClassicalDetector, Detection
from .source import VideoFileSource

FORMAT = 1


@dataclass(frozen=True)
class FrameDetections:
    index: int
    t: float  # seconds since the start of the video
    detections: list[Detection]


# ---------- JSON <-> objects ----------
def detection_to_dict(d: Detection) -> dict:
    out: dict = {
        "x_px": round(d.x_px, 2), "y_px": round(d.y_px, 2), "r_px": round(d.radius_px, 2),
        "x_cm": round(d.x_cm, 3), "y_cm": round(d.y_cm, 3), "conf": round(d.conf, 3),
        "kind": d.kind, "count": d.count, "source": d.source,
    }  # fmt: skip
    if d.label is not None:
        out["label"] = {
            "kind": d.label.kind, "number": d.label.number, "colour": d.label.colour,
            "conf": round(d.label.confidence, 3), "white": round(d.label.white_fraction, 3),
            "black": round(d.label.black_fraction, 3), "chroma": round(d.label.chroma_fraction, 3),
        }  # fmt: skip
    if d.extra:
        out["extra"] = d.extra
    return out


def detection_from_dict(o: dict) -> Detection:
    lab = o.get("label")
    label = (
        BallLabel(
            lab["kind"], lab["number"], lab["colour"], lab["conf"], lab["white"], lab["black"], lab["chroma"]
        )
        if lab
        else None
    )
    return Detection(
        o["x_px"], o["y_px"], o["r_px"], o["x_cm"], o["y_cm"], o["conf"], o["kind"], o["count"], label,
        o["source"], o.get("extra", {}),
    )  # fmt: skip


def save_detections(path: str | Path, frames: list[FrameDetections], meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "format": FORMAT,
        "meta": meta or {},
        "frames": [
            {"i": f.index, "t": round(f.t, 5), "d": [detection_to_dict(d) for d in f.detections]}
            for f in frames
        ],
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    tmp.replace(path)


def load_detections(path: str | Path) -> tuple[list[FrameDetections], dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("format") != FORMAT:
        raise ValueError(f"unsupported detections file format {doc.get('format')!r}")
    frames = [
        FrameDetections(f["i"], f["t"], [detection_from_dict(d) for d in f["d"]]) for f in doc["frames"]
    ]
    return frames, doc.get("meta", {})


# ---------- running a detector over a video ----------
def _detect_chunk(args: tuple) -> list[FrameDetections]:
    import cv2

    cv2.setNumThreads(1)  # one process per core: OpenCV's own threads would fight the others for them
    video, cal_dict, start_i, end_i, step, detector_kw = args
    cal = Calibration.from_dict(cal_dict)
    det = ClassicalDetector(**detector_kw)
    out: list[FrameDetections] = []
    with VideoFileSource(video, step=step) as src:
        fps = src.info.fps
    with VideoFileSource(video, step=step, start_s=start_i / fps, end_s=end_i / fps) as src:
        for fr in src.frames():
            out.append(FrameDetections(fr.index, fr.t, det.detect(fr.image, cal)))
    return out


def detect_video(
    video: str | Path,
    cal: Calibration,
    *,
    step: int = 1,
    start_s: float = 0.0,
    end_s: float | None = None,
    workers: int = 1,
    detector_kw: dict | None = None,
) -> list[FrameDetections]:
    """Detections for every `step`-th frame between `start_s` and `end_s`, in frame order."""
    kw = detector_kw or {}
    with VideoFileSource(video) as src:
        fps, total = src.info.fps, src.info.frame_count
    first = max(0, round(start_s * fps))
    last = total if end_s is None else min(total, round(end_s * fps))
    # chunks start on multiples of `step` so a chunked run keeps exactly the frames a single run would
    per = max(step, ((last - first) // max(1, workers * 4) // step) * step)
    bounds = [(a, min(a + per, last)) for a in range(first, last, per)]
    jobs = [(str(video), cal.to_dict(), a, b, step, kw) for a, b in bounds]
    if workers <= 1 or len(jobs) == 1:
        parts = [_detect_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_detect_chunk, jobs))
    return [f for part in parts for f in part]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Detect balls in every frame of a video and save the result.")
    ap.add_argument("video", type=Path)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ball-set", default="standard", choices=["standard", "pink"])
    args = ap.parse_args(argv)
    try:
        cal = Calibration.load(args.calibration)
        t0 = time.perf_counter()
        frames = detect_video(
            args.video, cal, step=args.step, start_s=args.start, end_s=args.end, workers=args.workers,
            detector_kw={"ball_set": args.ball_set},
        )  # fmt: skip
        dt = time.perf_counter() - t0
        save_detections(
            args.out, frames, {"video": str(args.video), "step": args.step, "ball_set": args.ball_set}
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"{len(frames)} frames in {dt:.0f} s ({len(frames) / dt:.0f} frames/s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
