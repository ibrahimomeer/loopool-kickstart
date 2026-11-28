"""Fit a rack template to a blob of touching balls.

Racked balls touch, so they merge into one blob that edge or distance-transform methods cannot split.
But a rack has a known shape: balls on a triangular lattice with spacing 2R (triangle for 8-ball and
10-ball, diamond for 9-ball). So instead of finding the balls, fit the template (position + angle) so
its discs cover the blob, and read the ball centres off the template.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

RACK_ROWS: dict[str, list[int]] = {
    "triangle15": [1, 2, 3, 4, 5],  # 8-ball
    "triangle10": [1, 2, 3, 4],  # 10-ball
    "diamond9": [1, 2, 3, 2, 1],  # 9-ball
}


def template_sites(kind: str, radius: float) -> np.ndarray:
    """Ball centres of a rack in its own frame: the apex at the origin, rows running along +x. Shape (n, 2)."""
    rows = RACK_ROWS[kind]
    pts = []
    for k, count in enumerate(rows):
        for j in range(count):
            pts.append((k * math.sqrt(3) * radius, (j - (count - 1) / 2) * 2 * radius))
    pts = np.asarray(pts, np.float64)
    return pts - pts.mean(axis=0)  # centred on the middle of the rack so rotation is about its centre


@dataclass(frozen=True)
class RackFit:
    kind: str
    sites: np.ndarray  # (n, 2) ball centres in the image
    iou: float
    angle_deg: float


def _render(shape: tuple[int, int], sites: np.ndarray, radius: float) -> np.ndarray:
    canvas = np.zeros(shape, np.uint8)
    for x, y in sites:
        cv2.circle(canvas, (round(x), round(y)), round(radius), 1, -1)
    return canvas


def _iou(mask: np.ndarray, canvas: np.ndarray) -> float:
    inter = int(np.count_nonzero(mask & canvas))
    union = int(np.count_nonzero(mask | canvas))
    return inter / union if union else 0.0


def fit_rack(
    mask: np.ndarray,
    radius: float,
    kinds: tuple[str, ...] = ("triangle15", "triangle10", "diamond9"),
    *,
    hint: RackFit | None = None,
    disc_scale: float = 1.08,
) -> RackFit | None:
    """Best rack template for a binary blob mask (a single connected component's pixels), or None.

    `radius` is the ball radius in mask pixels. `hint` is the previous frame's fit: the rack is static, so
    a small local search around it replaces the full angle search.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    pad = int(radius * 3)
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    sub = mask[y0 : ys.max() + pad, x0 : xs.max() + pad].astype(np.uint8)
    centroid = np.array([xs.mean() - x0, ys.mean() - y0])
    best: RackFit | None = None
    area_balls = mask.sum() / (math.pi * radius**2 * disc_scale**2)

    for kind in kinds:
        n = sum(RACK_ROWS[kind])
        if not 0.6 * n <= area_balls <= 1.5 * n:  # the blob has to be about the right size for this rack
            continue
        base = template_sites(kind, radius)

        def place(theta: float, centre: np.ndarray, base: np.ndarray = base) -> np.ndarray:
            c, s = math.cos(theta), math.sin(theta)
            return base @ np.array([[c, s], [-s, c]]) + centre

        def score(theta: float, centre: np.ndarray, sub: np.ndarray = sub) -> float:
            return _iou(sub, _render(sub.shape, place(theta, centre), radius * disc_scale))

        if hint is not None and hint.kind == kind:
            thetas = [math.radians(hint.angle_deg) + math.radians(d) for d in (-2, -1, 0, 1, 2)]
        else:
            thetas = [math.radians(a) for a in range(0, 360, 4)]
        theta, ctr, top = max(((t, centroid, score(t, centroid)) for t in thetas), key=lambda z: z[2])
        step_a, step_p = math.radians(2.0), max(1.0, radius / 6)
        for _ in range(4):  # coordinate descent: angle, then x, then y, shrinking the step
            improved = True
            while improved:
                improved = False
                for dt, dx, dy in (
                    (step_a, 0, 0),
                    (-step_a, 0, 0),
                    (0, step_p, 0),
                    (0, -step_p, 0),
                    (0, 0, step_p),
                    (0, 0, -step_p),
                ):
                    cand = ctr + np.array([dx, dy])
                    v = score(theta + dt, cand)
                    if v > top + 1e-4:
                        theta, ctr, top, improved = theta + dt, cand, v, True
            step_a, step_p = step_a / 2, step_p / 2
        if best is None or top > best.iou:
            best = RackFit(kind, place(theta, ctr) + np.array([x0, y0]), top, math.degrees(theta) % 360)
    return best
