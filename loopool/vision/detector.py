"""Ball detection. Every detector returns the same thing: balls with a position in the image and in table cm.

Two implementations behind one interface (`BallDetector`):

  ClassicalDetector  needs no training and no download. It uses what calibration already tells us: where the
                     playing surface is, what colour the felt is (the median of the surface) and how big a ball
                     must be in pixels at each spot. Anything on the surface that is not felt is a ball.
                     Touching balls are split (a rack by fitting the rack template), and each ball is labelled
                     from its colours (ballid.py).
  YoloDetector       wraps any Ultralytics weights file (set YOLO_MODEL_PATH), single-class or numbered, and
                     maps its boxes through the same homography. Swap in fine-tuned weights here.

Detection runs on the ORIGINAL frame and the centres are mapped through the homography afterwards, rather than
detecting on the warped top-down image: the warp stretches the far side of the table and smears the balls'
shape and markings, and the ball size in the original is what the colour classification needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from scipy.optimize import least_squares

from .ballid import BallLabel, classify_ball
from .calibration import Calibration
from .rack import RackFit, fit_rack
from .weights import scan_weights


@dataclass(frozen=True)
class Detection:
    x_px: float  # centre in the image
    y_px: float
    radius_px: float
    x_cm: float  # centre on the table (see geometry.py)
    y_cm: float
    conf: float  # 0-1
    kind: str = (
        "ball"  # "ball", or "occluder": a blob far bigger than a ball that is not a rack (a hand, arm or cue)
    )
    count: int = 1  # for an occluder: how many balls' worth of area it covers
    label: BallLabel | None = None
    source: str = ""  # which method produced it: "blob", "smear", "split", "rack", "yolo", ...
    extra: dict = field(default_factory=dict, compare=False)


class BallDetector(Protocol):
    def detect(self, image: np.ndarray, cal: Calibration) -> list[Detection]: ...


def _centre_cm(cal: Calibration, x: float, y: float) -> tuple[float, float]:
    ((cx, cy),) = cal.to_table([[x, y]])
    return float(cx), float(cy)


class ClassicalDetector:
    """Felt-colour segmentation with a calibration-derived ball size. No training, any felt colour."""

    def __init__(
        self,
        *,
        ball_set: str = "standard",
        de_threshold: float = 28.0,  # Lab distance from the felt that counts as "not felt"
        inset_cm: float = 0.9,  # shrink the surface by this much: keeps the cushion-edge shadow line out
        cup_v_max: int = 28,  # pixels this dark (0-255) inside a pocket zone are the cup. Demo: cups 11-26, the 8-ball 29-60
        scale: float = 0.5,  # run the segmentation at this fraction of the frame size (speed)
        classify: bool = True,
        rack_kinds: tuple[str, ...] = ("triangle15", "triangle10", "diamond9"),
        min_rack_iou: float = 0.75,
    ):
        self.ball_set, self.de_threshold, self.inset_cm, self.cup_v_max = (
            ball_set,
            de_threshold,
            inset_cm,
            cup_v_max,
        )
        self.scale, self.classify, self.rack_kinds, self.min_rack_iou = (
            scale,
            classify,
            rack_kinds,
            min_rack_iou,
        )
        self._rack_hint: RackFit | None = None
        self._felt_hsv: tuple[float, float, float] | None = None

    # ---- the foreground mask ----
    def foreground(self, image: np.ndarray, cal: Calibration) -> tuple[np.ndarray, Calibration, np.ndarray]:
        """(mask, calibration at mask resolution, surface mask). The mask is 1 where a pixel is not felt."""
        h, w = image.shape[:2]
        s = self.scale
        small = (
            cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s != 1 else image
        )
        cs = cal.scaled_to((small.shape[1], small.shape[0]))
        t = cs.table
        i = self.inset_cm
        poly = np.round(
            cs.to_image([[i, i], [t.length - i, i], [t.length - i, t.width - i], [i, t.width - i]])
        ).astype(np.int32)
        surface = np.zeros(small.shape[:2], np.uint8)
        cv2.fillPoly(surface, [poly], 1)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        felt = np.median(lab[surface > 0][::5], axis=0).astype(np.float32)  # balls are a few % of the surface
        de = np.linalg.norm(lab.astype(np.float32) - felt, axis=2)
        fg = ((de > self.de_threshold) & (surface > 0)).astype(np.uint8)
        # cushion tops and pocket jaws are the same cloth as the felt, only lighter: no ball is felt-coloured
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        fh, fs, fv = np.median(hsv[surface > 0][::5], axis=0)
        self._felt_hsv = (float(fh), float(fs), float(fv))
        dh = np.abs(hsv[..., 0].astype(np.float32) - fh)
        cloth = (np.minimum(dh, 180 - dh) <= 9) & (hsv[..., 1] >= 0.8 * fs) & (hsv[..., 2] >= 0.9 * fv)
        fg[cloth] = 0
        # the pocket cups are black holes that reach into the corners of the surface: remove them
        zones = np.zeros(small.shape[:2], np.uint8)
        for p in t.pockets:
            a = np.linspace(0, 2 * np.pi, 40)
            ring = cs.to_image(np.c_[p.x + 1.8 * p.radius * np.cos(a), p.y + 1.8 * p.radius * np.sin(a)])
            cv2.fillPoly(zones, [np.round(ring).astype(np.int32)], 1)
        r = cs.px_per_cm_at(t.length / 2, t.width / 2) * t.ball_radius
        dark = ((small.max(axis=2) <= self.cup_v_max) & (zones > 0)).astype(np.uint8)
        # only a LARGE dark region is a cup: the black 8-ball has a few scattered dark pixels, a cup is a big hole
        cup = cv2.morphologyEx(
            dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(r)) | 1,) * 2)
        )
        fg[cv2.dilate(cup, np.ones((3, 3), np.uint8)) > 0] = 0
        k = max(3, int(r * 0.5)) | 1
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return fg, cs, surface

    # ---- detection ----
    def detect(self, image: np.ndarray, cal: Calibration) -> list[Detection]:
        cal = cal.scaled_to((image.shape[1], image.shape[0]))
        fg, cs, surface = self.foreground(image, cal)
        dist_out = cv2.distanceTransform(
            surface, cv2.DIST_L2, 3
        )  # how far each pixel is inside the playing surface
        t = cs.table
        s = self.scale
        n, labels, stats, cents = cv2.connectedComponentsWithStats(fg)
        raw: list[tuple[float, float, float, float, str, int]] = []  # x, y, r (small px), conf, source, count
        # something big that is not a ball (a hand, arm or cue): centre, radius, balls' worth of area, outline
        occluders: list[tuple[float, float, float, int, np.ndarray]] = []
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i])
            cx, cy = float(cents[i][0]), float(cents[i][1])
            xc, yc = cs.to_table([[cx, cy]])[0]
            r = cs.px_per_cm_at(xc, yc) * t.ball_radius
            A, d = math.pi * r * r, 2 * r
            if area < 0.30 * A:
                continue
            near_pocket = any(math.hypot(xc - p.x, yc - p.y) <= 1.35 * p.radius for p in t.pockets)
            if near_pocket and area < 0.85 * A:  # a sliver of pocket cup, not a ball
                continue
            pad = 2
            sub = (labels[max(0, y - pad) : y + bh + pad, max(0, x - pad) : x + bw + pad] == i).astype(
                np.uint8
            )
            ox, oy = max(0, x - pad), max(0, y - pad)
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cnt = max(cnts, key=cv2.contourArea)
            (rcx, rcy), (rw, rh), _ang = cv2.minAreaRect(cnt)
            minor, major = sorted((rw, rh))
            if major <= 1.55 * d and minor <= 1.4 * d and area <= 2.0 * A:
                if len(cnt) >= 5:
                    (ex, ey), _axes, _ = cv2.fitEllipse(cnt)
                else:
                    ex, ey = rcx, rcy
                ex, ey = ox + ex, oy + ey
                ex, ey = self._unclip(cnt, (ox, oy), dist_out, r, (ex, ey))
                raw.append((ex, ey, r, 0.7 if near_pocket else 0.9, "blob", 1))
                continue
            dt = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
            if minor <= 1.3 * d and major <= 4.2 * d and self._is_smear(dt, (rcx, rcy), _ang, rw, rh, major):
                raw.append((cx, cy, r, 0.6, "smear", 1))  # a fast ball: one elongated blob
                continue
            n_est = max(2, round(area / (1.12 * A)))
            if n_est >= 8:  # only a rack is this big: fit the template, or admit we cannot separate them
                fit = fit_rack(sub, r, self.rack_kinds, hint=self._rack_hint)
                if fit is not None and fit.iou >= self.min_rack_iou:
                    self._rack_hint = fit
                    raw += [(ox + px, oy + py, r, 0.7, "rack", 1) for px, py in fit.sites]
                else:
                    hull = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float64) + np.array([ox, oy])
                    occluders.append((cx, cy, r, n_est, hull))
                continue
            for px, py, how in self._split(sub, dt, r, n_est):
                raw.append((ox + px, oy + py, r, 0.55, how, 1))
        out: list[Detection] = []
        for sx, sy, r, conf, source, count in raw:
            x_px, y_px, r_px = sx / s, sy / s, r / s
            xc, yc = _centre_cm(cal, x_px, y_px)
            label = (
                classify_ball(image, x_px, y_px, r_px, self.ball_set, self._felt_hsv)
                if self.classify
                else None
            )
            out.append(Detection(x_px, y_px, r_px, xc, yc, conf, "ball", count, label, source))
        for sx, sy, r, count, hull in occluders:
            x_px, y_px = sx / s, sy / s
            xc, yc = _centre_cm(cal, x_px, y_px)
            outline = cal.to_table(hull / s).round(2).tolist()  # where it covers the table, in cm
            out.append(
                Detection(
                    x_px,
                    y_px,
                    r / s,
                    xc,
                    yc,
                    0.3,
                    "occluder",
                    count,
                    None,
                    "occluder",
                    {"outline_cm": outline},
                )
            )
        return out

    @staticmethod
    def _is_smear(
        dt: np.ndarray, centre: tuple[float, float], angle: float, rw: float, rh: float, major: float
    ) -> bool:
        """One fast ball smeared along its path has an even-width ridge; two touching balls pinch in the middle."""
        theta = math.radians(angle if rw >= rh else angle + 90)
        ux, uy = math.cos(theta), math.sin(theta)
        ts = np.linspace(-0.35 * major, 0.35 * major, 15)
        xs = np.clip(np.round(centre[0] + ts * ux).astype(int), 0, dt.shape[1] - 1)
        ys = np.clip(np.round(centre[1] + ts * uy).astype(int), 0, dt.shape[0] - 1)
        v = dt[ys, xs]
        return bool(v.max() > 0 and v.min() >= 0.7 * v.max())

    @staticmethod
    def _unclip(
        cnt: np.ndarray, origin: tuple[int, int], dist_out: np.ndarray, r: float, centre: tuple[float, float]
    ) -> tuple[float, float]:
        """A ball pressed against a cushion is cut off by the edge of the playing surface, which biases its centre.
        Refit the circle (known radius) to the contour points that were NOT cut, to recover the true centre."""
        pts = cnt.reshape(-1, 2).astype(np.float64) + np.array(origin, np.float64)
        h, w = dist_out.shape
        depth = dist_out[np.clip(pts[:, 1].astype(int), 0, h - 1), np.clip(pts[:, 0].astype(int), 0, w - 1)]
        if not (depth <= 2.5).any():
            return centre  # not touching the edge: the plain ellipse centre is right
        free = pts[depth > 3.0]
        if len(free) < 12:
            return centre
        res = least_squares(
            lambda c: np.hypot(free[:, 0] - c[0], free[:, 1] - c[1]) - r * 1.05, np.array(centre)
        )
        c = res.x
        return (
            (float(c[0]), float(c[1]))
            if math.hypot(c[0] - centre[0], c[1] - centre[1]) <= 0.8 * r
            else centre
        )

    @staticmethod
    def _split(sub: np.ndarray, dt: np.ndarray, r: float, n_est: int) -> list[tuple[float, float, str]]:
        """Separate a small cluster of touching balls (or a ball plus a bit of pocket jaw).

        A ball is a thick disc, so the distance transform has a peak of about one radius at its centre; a thin
        spur of cushion or jaw never reaches that. If the peaks account for the blob, they are the balls. If a
        thick remainder is left over, balls are hidden between the peaks: split with k-means instead."""
        dil = cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.2 * r) | 1,) * 2))
        peaks = [(float(px), float(py)) for py, px in np.argwhere((dt == dil) & (dt >= 0.7 * r))]
        covered = np.zeros_like(sub)
        for px, py in peaks:
            cv2.circle(covered, (round(px), round(py)), round(1.1 * r), 1, -1)
        rest = cv2.morphologyEx(
            sub & (1 - covered),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.6 * r)) | 1,) * 2),
        )
        if rest.sum() < 0.5 * math.pi * r * r:
            return [(px, py, "split") for px, py in peaks]  # may be empty: nothing in this blob is a ball
        ys, xs = np.nonzero(sub)
        pts = np.c_[xs, ys].astype(np.float32)
        k = min(n_est, len(pts))
        _, _, centres = cv2.kmeans(
            pts,
            k,
            None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
            3,
            cv2.KMEANS_PP_CENTERS,
        )
        return [(float(px), float(py), "kmeans") for px, py in centres]


class YoloDetector:
    """Any Ultralytics weights: single-class ("ball") or numbered. Boxes are mapped through the homography.

    `topdown=True` (default) runs the model on the warped top-down view, where every ball is the same size;
    `False` runs it on the camera frame. A `.pt` file is safety-scanned before it is loaded (see weights.py).
    Measured on the demo video with the downloaded pool-ball model the two find the same balls (recall 52-56% either way) and the top-down view is a hair more accurate in
    position (0.28 cm vs 0.38 cm mean error). Use whichever your own weights were trained on.
    """

    def __init__(
        self,
        weights: str | Path,
        *,
        conf: float = 0.25,
        imgsz: int = 960,
        device: str | None = None,
        ball_set: str = "standard",
        classify: bool = True,
        topdown: bool = True,
        px_per_cm: float = 8.0,
        margin_cm: float = 6.0,
        trust_weights: bool = False,
    ):
        if Path(weights).suffix == ".pt" and not trust_weights:
            # a .pt file is a pickle and can run code when loaded: read its imports first (this never runs it)
            report = scan_weights(weights)
            if not report.ok:
                bad = sorted(set(report.denied + report.unknown + report.problems))
                raise ValueError(
                    f"refusing to load {weights}: its pickle imports {bad}. Review it, or pass trust_weights=True."
                )
        from ultralytics import (
            YOLO,
            settings,
        )  # imported here: torch is heavy and only needed for this detector

        settings.update({"sync": False})  # no anonymous usage analytics
        self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.device, self.ball_set, self.classify = (
            conf,
            imgsz,
            device,
            ball_set,
            classify,
        )
        self.topdown, self.px_per_cm, self.margin_cm = topdown, px_per_cm, margin_cm

    def detect(self, image: np.ndarray, cal: Calibration) -> list[Detection]:
        cal = cal.scaled_to((image.shape[1], image.shape[0]))
        src = cal.warp(image, self.px_per_cm, self.margin_cm) if self.topdown else image
        res = self.model.predict(src, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        names = res.names
        felt = _felt_hsv(image, cal) if self.classify else None
        out: list[Detection] = []
        boxes = zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy(),
            strict=True,
        )
        for (x1, y1, x2, y2), c, k in boxes:
            cx, cy, r = float((x1 + x2) / 2), float((y1 + y2) / 2), float((x2 - x1 + y2 - y1) / 4)
            if self.topdown:  # box is in the warped picture: go to cm, then back to the camera frame
                xc, yc = cx / self.px_per_cm - self.margin_cm, cy / self.px_per_cm - self.margin_cm
                ((cx, cy),) = cal.to_image([[xc, yc]])
                cx, cy = float(cx), float(cy)
                r = r / self.px_per_cm * cal.px_per_cm_at(xc, yc)
            else:
                xc, yc = _centre_cm(cal, cx, cy)
            if not cal.table.inside(
                xc, yc
            ):  # a ball's centre is on the cloth; pocket cups and the rail are not
                continue
            label = _label_from_name(str(names[int(k)]))
            if label is None and self.classify:
                label = classify_ball(image, cx, cy, r, self.ball_set, felt)
            out.append(Detection(cx, cy, r, xc, yc, float(c), "ball", 1, label, "yolo"))
        return out


def _felt_hsv(image: np.ndarray, cal: Calibration) -> tuple[float, float, float]:
    """The cloth colour (median HSV of the playing surface), for the identity classifier."""
    small = cv2.resize(image, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    cs = cal.scaled_to((small.shape[1], small.shape[0]))
    t = cs.table
    mask = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(cs.to_image(np.array(t.corners))).astype(np.int32)], 1)
    h, s, v = np.median(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[mask > 0][::3], axis=0)
    return float(h), float(s), float(v)


def _label_from_name(name: str) -> BallLabel | None:
    """A class name like 'cue', '8', '12', 'solid', 'stripe' -> a BallLabel; plain 'ball' -> None (classify it)."""
    n = name.strip().lower()
    if n in ("cue", "cueball", "cue_ball", "white"):
        return BallLabel("cue", None, "white", 0.9, 1.0, 0.0)
    if n in ("8", "eight", "black", "8ball"):
        return BallLabel("eight", 8, "black", 0.9, 0.0, 1.0)
    if n.isdigit() and 1 <= int(n) <= 15:
        v = int(n)
        return BallLabel("solid" if v < 8 else "stripe", v, None, 0.9, 0.0, 0.0)
    if n in ("solid", "stripe"):
        return BallLabel(n, None, None, 0.6, 0.0, 0.0)
    return None


def make_detector(name: str, **kw) -> BallDetector:
    """'classical' or 'yolo' (needs `weights=`)."""
    if name == "classical":
        return ClassicalDetector(**kw)
    if name == "yolo":
        return YoloDetector(**kw)
    raise ValueError(f"unknown detector {name!r}; choose 'classical' or 'yolo'")
