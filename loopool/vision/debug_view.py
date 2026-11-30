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
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .calibration import Calibration
from .detector import Detection, make_detector
from .geometry import POCKET_NAMES
from .source import VideoFileSource, read_frame_at
from .tracker import TrackedBall

# BGR colours, from the app's design tokens (brass, good green, foul red, blue)
BRASS, GOOD, FOUL, BLUE, CHALK = (
    (62, 173, 229),
    (148, 211, 103),
    (107, 122, 255),
    (232, 155, 91),
    (233, 239, 236),
)
FELT, RAIL_BG = (78, 96, 52), (40, 50, 44)
# one colour per way a ball was found, so a glance shows how much to trust it
SOURCE_COLOURS = {
    "blob": (0, 220, 0), "rack": (255, 200, 0), "split": (0, 200, 255), "kmeans": (0, 140, 255),
    "smear": (255, 0, 255), "yolo": (255, 255, 0), "occluder": (60, 60, 255),
}  # fmt: skip


def _label_text(d: Detection) -> str:
    return d.label.name if d.label else ("hand?" if d.kind == "occluder" else "?")


def draw_detections(image: np.ndarray, detections: list[Detection]) -> None:
    """Circles and identity labels on the camera frame (in place)."""
    scale = image.shape[1] / 1920
    for d in detections:
        col = SOURCE_COLOURS.get(d.source, (255, 255, 255))
        r = int(max(4, d.radius_px))
        if d.kind == "occluder":
            cv2.circle(
                image, (round(d.x_px), round(d.y_px)), int(r * 2.2), col, max(2, int(3 * scale)), cv2.LINE_AA
            )
        else:
            cv2.circle(image, (round(d.x_px), round(d.y_px)), r, col, max(2, int(3 * scale)), cv2.LINE_AA)
        cv2.putText(
            image,
            _label_text(d),
            (round(d.x_px) - r, round(d.y_px) - r - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9 * scale + 0.3,
            col,
            2,
            cv2.LINE_AA,
        )


def _poly(img: np.ndarray, pts: np.ndarray, color: tuple, thickness: int = 2, closed: bool = False) -> None:
    cv2.polylines(
        img, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], closed, color, thickness, cv2.LINE_AA
    )


def draw_overlay(
    image: np.ndarray,
    cal: Calibration,
    detections: list[Detection] | None = None,
    tracks: list[TrackedBall] | None = None,
    trails: dict[int, list[tuple[float, float]]] | None = None,
) -> np.ndarray:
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
    if detections:
        draw_detections(out, detections)
    if tracks:
        draw_tracks(out, cal, tracks, trails)
    return out


STATUS_COLOURS = {
    "confirmed": (0, 220, 0),
    "coasting": (0, 165, 255),
    "occluded": (255, 0, 200),
    "tentative": (160, 160, 160),
}
CUE_COLOUR = (255, 255, 255)


def identity_name(identity: int | None) -> str:
    return "?" if identity is None else ("cue" if identity == 0 else str(identity))


def draw_tracks(
    image: np.ndarray,
    cal: Calibration,
    tracks: list[TrackedBall],
    trails: dict[int, list[tuple[float, float]]] | None = None,
) -> None:
    """Track circles, `#id:identity` labels, velocity arrows (the next 0.25 s of travel) and trails (in place)."""
    cal = cal.scaled_to((image.shape[1], image.shape[0]))
    scale = image.shape[1] / 1920
    for tb in tracks:
        col = STATUS_COLOURS.get(tb.status, (200, 200, 200))
        (cx, cy), (hx, hy) = cal.to_image([[tb.x, tb.y], [tb.x + tb.vx * 0.25, tb.y + tb.vy * 0.25]])
        r = int(cal.px_per_cm_at(tb.x, tb.y) * cal.table.ball_radius)
        if trails and len(trails.get(tb.track_id, [])) > 1:
            pts = cal.to_image(np.array(trails[tb.track_id]))
            _poly(image, pts, col, max(1, int(2 * scale)))
        cv2.circle(image, (round(cx), round(cy)), r, col, max(2, int(3 * scale)), cv2.LINE_AA)
        if tb.speed > 8:
            cv2.arrowedLine(
                image,
                (round(cx), round(cy)),
                (round(hx), round(hy)),
                (0, 255, 255),
                max(2, int(3 * scale)),
                cv2.LINE_AA,
                tipLength=0.3,
            )
        cv2.putText(
            image,
            f"#{tb.track_id}:{identity_name(tb.identity)}",
            (round(cx) - r, round(cy) - r - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9 * scale + 0.3,
            col,
            2,
            cv2.LINE_AA,
        )


class TopDownView:
    """The top-down map in table cm. `p()` maps table cm to canvas pixels."""

    def __init__(self, cal: Calibration, px_per_cm: float = 6.0, margin_cm: float = 8.0):
        self.cal, self.s, self.m = cal, px_per_cm, margin_cm
        self.size = cal.warp_size(px_per_cm, margin_cm)

    def p(self, x_cm: float, y_cm: float) -> tuple[int, int]:
        return round((x_cm + self.m) * self.s), round((y_cm + self.m) * self.s)

    def canvas(
        self,
        frame: np.ndarray | None = None,
        detections: list[Detection] | None = None,
        tracks: list[TrackedBall] | None = None,
        trails: dict[int, list[tuple[float, float]]] | None = None,
    ) -> np.ndarray:
        """A fresh canvas: the warped frame if given, otherwise a plain felt-coloured table. Balls drawn in cm."""
        t, cal = self.cal.table, self.cal
        if frame is not None:
            img = cal.scaled_to((frame.shape[1], frame.shape[0])).warp(frame, self.s, self.m)
        else:
            img = np.full((self.size[1], self.size[0], 3), RAIL_BG, np.uint8)
            cv2.rectangle(img, self.p(0, 0), self.p(t.length, t.width), FELT, -1)
        self.draw_geometry(img)
        for d in detections or []:
            self.draw_ball(img, d)
        for tb in tracks or []:
            self.draw_track(img, tb, (trails or {}).get(tb.track_id))
        return img

    def draw_track(
        self, img: np.ndarray, tb: TrackedBall, trail: list[tuple[float, float]] | None = None
    ) -> None:
        col = STATUS_COLOURS.get(tb.status, (200, 200, 200))
        cx, cy = self.p(tb.x, tb.y)
        r = round(self.cal.table.ball_radius * self.s)
        if trail and len(trail) > 1:
            _poly(img, np.array([self.p(x, y) for x, y in trail], float), col, 1)
        cv2.circle(img, (cx, cy), r, col, 2, cv2.LINE_AA)
        if tb.speed > 8:
            hx, hy = self.p(tb.x + tb.vx * 0.25, tb.y + tb.vy * 0.25)
            cv2.arrowedLine(img, (cx, cy), (hx, hy), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
        cv2.putText(
            img,
            f"#{tb.track_id}:{identity_name(tb.identity)}",
            (cx - r, cy - r - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            col,
            1,
            cv2.LINE_AA,
        )

    def draw_ball(self, img: np.ndarray, d: Detection) -> None:
        col = SOURCE_COLOURS.get(d.source, (255, 255, 255))
        cx, cy = self.p(d.x_cm, d.y_cm)
        r = round(self.cal.table.ball_radius * self.s * (2.2 if d.kind == "occluder" else 1.0))
        cv2.circle(img, (cx, cy), r, col, 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 2, col, -1, cv2.LINE_AA)
        cv2.putText(
            img, _label_text(d), (cx - r, cy - r - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA
        )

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


def draw_shot_overlay(view: TopDownView, img: np.ndarray, shots: list[dict], t: float) -> None:
    """Draw the events of the shot in progress (or just finished) on the top-down map: the cue ball's path so far,
    a ring on the ball that was hit first, a dot at each cushion hit, a ring in the pocket for each pot, and a
    one-line summary. `shots` are ShotRecord.to_dict() dicts; nothing is drawn outside a shot's clip window."""
    s = next((s for s in shots if s["clip"][0] <= t <= s["clip"][1]), None)
    if s is None:
        return
    tab = view.cal.table
    r = round(tab.ball_radius * view.s)
    pts = [(x, y) for tt, x, y in s["cue_path"] if tt <= t]
    if len(pts) > 1:
        _poly(img, np.array([view.p(x, y) for x, y in pts], float), (255, 255, 255), 3)
    cv2.circle(img, view.p(*s["cue_start"]), r + 3, (255, 255, 255), 2, cv2.LINE_AA)
    fc = s["first_contact"]
    if fc and t >= fc["t"]:
        c = view.p(fc["x"], fc["y"])
        cv2.circle(img, c, round(r * 1.7), (0, 235, 255), 3, cv2.LINE_AA)
        who = "?" if fc["identity"] is None else str(fc["identity"])
        cv2.putText(
            img,
            f"hit {who}",
            (c[0] + r + 4, c[1] - r - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 235, 255),
            2,
            cv2.LINE_AA,
        )
    for cu in s["cushions"]:
        if t >= cu["t"]:
            cv2.circle(img, view.p(cu["x"], cu["y"]), 5, (255, 220, 0), -1, cv2.LINE_AA)
    pots = []
    for pt in s["potted"]:
        who = "?" if pt["identity"] is None else str(pt["identity"])
        pk = pt["pocket"]
        pots.append(f"{who}" + (f"->{POCKET_NAMES[pk]}" if pk is not None else ""))
        when = pt["t"] if pt["t"] is not None else s["end_t"]
        if t >= when and pk is not None:
            c = view.p(tab.pockets[pk].x, tab.pockets[pk].y)
            cv2.circle(img, c, round(tab.pocket_radius * view.s) + 6, FOUL, 4, cv2.LINE_AA)
            cv2.putText(
                img,
                f"POT {who}",
                (c[0] - 40, c[1] + (36 if tab.pockets[pk].y < 1 else -26)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                FOUL,
                3,
                cv2.LINE_AA,
            )
    hit = "nothing" if not fc else ("?" if fc["identity"] is None else str(fc["identity"]))
    speed = "?" if s["cue_launch_speed"] is None else f"{s['cue_launch_speed']:.0f}"
    line = f"SHOT {s['shot_id']}  cue {speed} cm/s  hit {hit}  potted [{', '.join(pots)}]" + (
        "  SCRATCH" if s["scratch"] else ""
    )
    (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(img, (6, 6), (tw + 18, th + 22), (20, 20, 20), -1)
    cv2.putText(img, line, (12, th + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, CHALK, 2, cv2.LINE_AA)


def side_by_side(
    frame: np.ndarray,
    cal: Calibration,
    *,
    height: int = 540,
    label: str = "",
    detections: list[Detection] | None = None,
    tracks: list[TrackedBall] | None = None,
    trails: dict[int, list[tuple[float, float]]] | None = None,
    shots: list[dict] | None = None,
    t: float = 0.0,
) -> np.ndarray:
    """Overlay on the camera frame (left) next to the top-down map (right), both `height` px tall."""
    left = draw_overlay(frame, cal, detections, tracks, trails)
    left = cv2.resize(
        left, (round(left.shape[1] * height / left.shape[0]), height), interpolation=cv2.INTER_AREA
    )
    view = TopDownView(cal, px_per_cm=6.0)
    right = view.canvas(frame, detections, tracks, trails)
    if shots:
        draw_shot_overlay(view, right, shots, t)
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
    ap.add_argument(
        "--detect", choices=["none", "classical", "yolo"], default="none", help="also draw ball detections"
    )
    ap.add_argument("--weights", type=Path, help="YOLO weights for --detect yolo")
    ap.add_argument("--ball-set", default="standard", choices=["standard", "pink"])
    ap.add_argument(
        "--cache",
        type=Path,
        help="cached detections (python -m loopool.vision.detections) to draw instead of detecting",
    )
    ap.add_argument(
        "--track",
        action="store_true",
        help="run the tracker over the cache and draw tracks, velocity arrows and trails",
    )
    ap.add_argument("--trail-s", type=float, default=1.5, help="seconds of trail to draw")
    ap.add_argument(
        "--shots",
        type=Path,
        help="shots JSON (python -m loopool.vision.evaluate_shots --out ...) to draw: cue path, first contact, pots",
    )
    ap.add_argument(
        "--only-shots", action="store_true", help="video: only the stretch around each shot, back to back"
    )
    args = ap.parse_args(argv)
    try:
        cal = Calibration.load(args.calibration)
        args.out.mkdir(parents=True, exist_ok=True)
        det = None
        if args.detect != "none":
            det = make_detector(
                args.detect,
                **({"weights": args.weights} if args.detect == "yolo" else {}),
                ball_set=args.ball_set,
            )
        cached, tracked, trail_of = {}, {}, {}
        if args.cache:
            from .detections import load_detections
            from .tracker import GatedTracker

            frames_c, _ = load_detections(args.cache)
            cached = {f.index: f.detections for f in frames_c}
            if args.track:
                tr = GatedTracker(cal.table)
                hist: dict[int, list[tuple[float, float, float]]] = {}
                for f in frames_c:
                    out = tr.update(f.t, f.detections)
                    tracked[f.index] = out
                    for tb in out:
                        hist.setdefault(tb.track_id, []).append((f.t, tb.x, tb.y))
                    trail_of[f.index] = {
                        tb.track_id: [(x, y) for t_, x, y in hist[tb.track_id] if f.t - t_ <= args.trail_s][
                            ::3
                        ]
                        for tb in out
                    }

        shots = json.loads(args.shots.read_text()) if args.shots else None

        def draw(img: np.ndarray, label: str, index: int | None = None, t: float = 0.0) -> np.ndarray:
            dets = (
                cached.get(index)
                if args.cache and not args.track
                else (det.detect(img, cal) if det else None)
            )
            return side_by_side(
                img, cal, height=args.height, label=label, detections=dets,
                tracks=tracked.get(index) if args.track else None, trails=trail_of.get(index) if args.track else None,
                shots=shots, t=t,
            )  # fmt: skip

        for t in args.t:
            f = read_frame_at(args.video, t)
            path = args.out / f"debug_t{t:07.2f}.png"
            cv2.imwrite(str(path), draw(f.image, f"t={f.t:.2f}s", f.index, f.t))
            print(path)
        if args.video_out:
            args.video_out.parent.mkdir(parents=True, exist_ok=True)
            writer = None
            windows = [(args.start, args.end)]
            if args.only_shots and shots:
                windows = [(max(0.0, sh["clip"][0]), sh["clip"][1] + 1.0) for sh in shots]
            for w0, w1 in windows:
                with VideoFileSource(args.video, step=args.step, start_s=w0, end_s=w1) as src:
                    fps = src.info.fps / args.step
                    for f in src.frames():
                        img = draw(f.image, f"t={f.t:.2f}s", f.index, f.t)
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
