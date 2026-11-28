"""Replay mode: run the pipeline on a recorded video, no live camera needed.

    python -m loopool.vision.replay test_videos/demo.mp4
    python -m loopool.vision.replay test_videos/demo.mp4 --step 6 --json

Phase 0: decode every frame and report on the stream. Later phases hang their stages (calibration,
detection, tracking, shot events, debug video) on this same loop, so the demo video is the first test
of every phase.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .source import VideoFileSource, VideoInfo


@dataclass(frozen=True)
class ReplayReport:
    info: VideoInfo
    frames_read: int
    first_t: float
    last_t: float
    monotonic: bool  # frame timestamps strictly increasing
    wall_seconds: float

    @property
    def decode_fps(self) -> float:
        return self.frames_read / self.wall_seconds if self.wall_seconds > 0 else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["info"]["duration_s"] = round(self.info.duration_s, 3)
        d["decode_fps"] = round(self.decode_fps, 1)
        return d


def run(path: str | Path, *, step: int = 1, start_s: float = 0.0, end_s: float | None = None) -> ReplayReport:
    """Decode the video and return a report. `step` keeps every Nth frame."""
    t0 = time.perf_counter()
    count, first_t, last_t, monotonic = 0, 0.0, 0.0, True
    with VideoFileSource(path, step=step, start_s=start_s, end_s=end_s) as src:
        info = src.info
        for frame in src.frames():
            if count == 0:
                first_t = frame.t
            elif frame.t <= last_t:
                monotonic = False
            last_t = frame.t
            count += 1
    return ReplayReport(info, count, first_t, last_t, monotonic, time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay a recorded video through the Loopool pipeline.")
    ap.add_argument("video", type=Path)
    ap.add_argument("--step", type=int, default=1, help="keep every Nth frame (default 1 = all)")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    try:
        report = run(args.video, step=args.step, start_s=args.start, end_s=args.end)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        i = report.info
        print(
            f"{i.path}: {i.width}x{i.height} @ {i.fps:.2f} fps, {i.frame_count} frames ({i.duration_s:.1f} s)"
        )
        print(
            f"read {report.frames_read} frames, t = {report.first_t:.3f} .. {report.last_t:.3f} s, "
            f"monotonic={report.monotonic}, decoded at {report.decode_fps:.0f} frames/s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
