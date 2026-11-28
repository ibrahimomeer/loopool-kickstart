"""Debug view: draw what the pipeline sees so a human can check it.

Left: the camera frame with the calibrated table outline, pocket zones and rails projected onto it.
Right: the top-down map in table cm (the warped frame behind a cm grid, pockets and rails).
Later phases add ball IDs, velocity arrows, trails and detected events to the same two panels.

    python -m loopool.vision.debug_view test_videos/demo.mp4 --calibration test_videos/demo.calibration.json \
        --t 30 --t 120 --out out/                      # PNGs at those times
    python -m loopool.vision.debug_view test_videos/demo.mp4 --calibration test_videos/demo.calibration.json \
        --video out/debug.mp4 --step 6                 # side-by-side video
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .calibration import Calibration
from .source import VideoFileSource, read_frame_at

# BGR colours, from the app's design tokens (brass, good green, foul red, blue)
BRASS, GOOD, FOUL, BLUE, CHALK = (
    (62, 173, 229),
    (148, 211, 103),
    (107, 122, 255),
    (232, 155, 91),
    (233, 239, 236),
)
FELT, RAIL_BG = (78, 96, 52), (40, 50, 44)


def _poly(img: np.ndarray, pts: np.ndarray, color: tuple, thickness: int = 2, closed: bool = False) -> None:
    cv2.polylines(
        img, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], closed, color, thickness, cv2.LINE_AA
    )


def draw_overlay(image: np.ndarray, cal: Calibration) -> np.ndarray:
    """The camera frame with the table outline, ball-centre limit, rails and pocket zones drawn on it."""
    cal = cal.scaled_to((image.shape[1], image.shape[0]))
    out = image.copy()
    t = cal.table
    thick = max(2, image.shape[1] // 700)
    _poly(out, np.asarray(cal.corners_px), GOOD, thick, closed=True)
    r = t.ball_radius  # where a ball's centre can be: the surface shrunk by one radius
    inner = np.array([[r, r], [t.length - r, r], [t.length - r, t.width - r], [r, t.width - r]])
    _poly(out, cal.to_image(inner), GOOD, 1, closed=True)
    for p in t.pockets:
        a = np.linspace(0, 2 * np.pi, 48)
        _poly(
            out,
            cal.to_image(np.c_[p.x + p.radius * np.cos(a), p.y + p.radius * np.sin(a)]),
            BRASS,
            thick,
            closed=True,
        )
    scale = image.shape[1] / 1920
    for name, (x, y) in zip(("TL", "TR", "BR", "BL"), cal.corners_px, strict=True):
        cv2.circle(out, (round(x), round(y)), max(4, int(8 * scale)), FOUL, -1, cv2.LINE_AA)
        cv2.putText(
            out,
            name,
            (round(x) + 12, round(y) - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9 * scale + 0.3,
            FOUL,
            2,
            cv2.LINE_AA,
        )
    return out


class TopDownView:
    """The top-down map in table cm. `p()` maps table cm to canvas pixels."""

    def __init__(self, cal: Calibration, px_per_cm: float = 6.0, margin_cm: float = 8.0):
        self.cal, self.s, self.m = cal, px_per_cm, margin_cm
        self.size = cal.warp_size(px_per_cm, margin_cm)

    def p(self, x_cm: float, y_cm: float) -> tuple[int, int]:
        return round((x_cm + self.m) * self.s), round((y_cm + self.m) * self.s)

    def canvas(self, frame: np.ndarray | None = None) -> np.ndarray:
        """A fresh canvas: the warped frame if given, otherwise a plain felt-coloured table."""
        t, cal = self.cal.table, self.cal
        if frame is not None:
            img = cal.scaled_to((frame.shape[1], frame.shape[0])).warp(frame, self.s, self.m)
        else:
            img = np.full((self.size[1], self.size[0], 3), RAIL_BG, np.uint8)
            cv2.rectangle(img, self.p(0, 0), self.p(t.length, t.width), FELT, -1)
        self.draw_geometry(img)
        return img

    def draw_geometry(self, img: np.ndarray) -> None:
        t = self.cal.table
        for x in range(0, int(t.length) + 1, 50):  # a grid line and label every 50 cm
            cv2.line(img, self.p(x, 0), self.p(x, t.width), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                img,
                str(x),
                (self.p(x, 0)[0] + 3, self.p(0, 0)[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                CHALK,
                1,
                cv2.LINE_AA,
            )
        for y in range(0, int(t.width) + 1, 50):
            cv2.line(img, self.p(0, y), self.p(t.length, y), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                img,
                str(y),
                (self.p(0, 0)[0] - 30, self.p(0, y)[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                CHALK,
                1,
                cv2.LINE_AA,
            )
        cv2.rectangle(img, self.p(0, 0), self.p(t.length, t.width), GOOD, 2, cv2.LINE_AA)
        r = t.ball_radius
        cv2.rectangle(img, self.p(r, r), self.p(t.length - r, t.width - r), GOOD, 1, cv2.LINE_AA)
        for pk in t.pockets:
            cv2.circle(img, self.p(pk.x, pk.y), round(pk.radius * self.s), BRASS, 2, cv2.LINE_AA)
        for rail in t.rails:
            mx, my = (rail.p0[0] + rail.p1[0]) / 2, (rail.p0[1] + rail.p1[1]) / 2
            ox, oy = mx - rail.normal[0] * 4, my - rail.normal[1] * 4
            cv2.putText(
                img,
                rail.name,
                (self.p(ox, oy)[0] - 14, self.p(ox, oy)[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                GOOD,
                1,
                cv2.LINE_AA,
            )


def side_by_side(frame: np.ndarray, cal: Calibration, *, height: int = 540, label: str = "") -> np.ndarray:
    """Overlay on the camera frame (left) next to the top-down map (right), both `height` px tall."""
    left = draw_overlay(frame, cal)
    left = cv2.resize(
        left, (round(left.shape[1] * height / left.shape[0]), height), interpolation=cv2.INTER_AREA
    )
    view = TopDownView(cal, px_per_cm=6.0)
    right = view.canvas(frame)
    right = cv2.resize(
        right, (round(right.shape[1] * height / right.shape[0]), height), interpolation=cv2.INTER_AREA
    )
    out = np.hstack([left, right])
    if label:
        cv2.putText(out, label, (12, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BRASS, 2, cv2.LINE_AA)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Draw the calibration (and later the pipeline output) over a video."
    )
    ap.add_argument("video", type=Path)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument(
        "--t", type=float, action="append", default=[], help="write a PNG at this time (repeatable)"
    )
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument(
        "--video-out", "--video", dest="video_out", type=Path, help="also write a side-by-side video"
    )
    ap.add_argument("--step", type=int, default=6, help="video: keep every Nth frame")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--height", type=int, default=540)
    args = ap.parse_args(argv)
    try:
        cal = Calibration.load(args.calibration)
        args.out.mkdir(parents=True, exist_ok=True)
        for t in args.t:
            f = read_frame_at(args.video, t)
            path = args.out / f"debug_t{t:07.2f}.png"
            cv2.imwrite(str(path), side_by_side(f.image, cal, height=args.height, label=f"t={f.t:.2f}s"))
            print(path)
        if args.video_out:
            args.video_out.parent.mkdir(parents=True, exist_ok=True)
            writer = None
            with VideoFileSource(args.video, step=args.step, start_s=args.start, end_s=args.end) as src:
                fps = src.info.fps / args.step
                for f in src.frames():
                    img = side_by_side(f.image, cal, height=args.height, label=f"t={f.t:.2f}s")
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(args.video_out),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (img.shape[1], img.shape[0]),
                        )
                    writer.write(img)
            if writer is not None:
                writer.release()
            print(args.video_out)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
