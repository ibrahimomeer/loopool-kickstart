"""A tiny billiards simulator with exact ground truth, to test tracking without any video.

Rolling friction, cushion bounces, equal-mass elastic ball-ball collisions, pockets. `emit` turns the true state
into the detections a camera pipeline would produce: noisy positions, a label per ball, occasional drop-outs and
(optionally) an arm covering part of the table."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from loopool.vision.ballid import BallLabel
from loopool.vision.detector import Detection
from loopool.vision.geometry import TableSpec

TABLE = TableSpec.from_preset("7ft")
DT = 1 / 60
R = TABLE.ball_radius

LABELS = {
    0: BallLabel("cue", None, "white", 0.85, 0.94, 0.0),
    1: BallLabel("solid", 1, "yellow", 0.9, 0.02, 0.0),
    2: BallLabel("solid", 2, "blue", 0.9, 0.04, 0.0),
    3: BallLabel("solid", 3, "red", 0.9, 0.06, 0.0),
    4: BallLabel("solid", 4, "purple", 0.9, 0.05, 0.0),
    5: BallLabel("solid", 5, "orange", 0.9, 0.03, 0.0),
    6: BallLabel("solid", 6, "green", 0.9, 0.04, 0.0),
    8: BallLabel("eight", 8, "black", 0.9, 0.1, 0.8),
    9: BallLabel("stripe", 9, "yellow", 0.85, 0.45, 0.0),
    10: BallLabel("stripe", 10, "blue", 0.85, 0.5, 0.0),
    11: BallLabel("stripe", 11, "red", 0.85, 0.5, 0.0),
    12: BallLabel("stripe", 12, "purple", 0.85, 0.45, 0.0),
}


@dataclass
class SimBall:
    ident: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    potted_at: float | None = None
    potted_in: int | None = None

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass
class Sim:
    balls: list[SimBall]
    friction: float = 40.0  # cm/s^2
    cushion_restitution: float = 0.8
    t: float = 0.0
    pocket_capture: float = 6.5  # cm from a pocket centre: the ball drops in
    log: list = field(default_factory=list)

    def step(self) -> None:
        for b in self.balls:
            if b.potted_at is not None:
                continue
            sp = b.speed
            if sp > 0:
                k = max(0.0, sp - self.friction * DT) / sp
                b.vx, b.vy = b.vx * k, b.vy * k
            b.x += b.vx * DT
            b.y += b.vy * DT
            for p in TABLE.pockets:
                if math.hypot(b.x - p.x, b.y - p.y) < self.pocket_capture:
                    b.potted_at, b.potted_in = self.t, p.index
                    b.vx = b.vy = 0.0
                    break
            if b.potted_at is None:
                if b.x < R or b.x > TABLE.length - R:
                    b.x = min(max(b.x, R), TABLE.length - R)
                    b.vx = -b.vx * self.cushion_restitution
                if b.y < R or b.y > TABLE.width - R:
                    b.y = min(max(b.y, R), TABLE.width - R)
                    b.vy = -b.vy * self.cushion_restitution
        live = [b for b in self.balls if b.potted_at is None]
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a, c = live[i], live[j]
                dx, dy = c.x - a.x, c.y - a.y
                d = math.hypot(dx, dy)
                if 0 < d < 2 * R:
                    nx, ny = dx / d, dy / d
                    rel = (a.vx - c.vx) * nx + (a.vy - c.vy) * ny
                    if rel > 0:  # approaching: equal masses swap their normal velocity components
                        a.vx, a.vy = a.vx - rel * nx, a.vy - rel * ny
                        c.vx, c.vy = c.vx + rel * nx, c.vy + rel * ny
                    overlap = 2 * R - d
                    a.x, a.y = a.x - nx * overlap / 2, a.y - ny * overlap / 2
                    c.x, c.y = c.x + nx * overlap / 2, c.y + ny * overlap / 2
        self.t += DT

    def run(self, seconds: float):
        for _ in range(round(seconds / DT)):
            self.step()
            yield self.t


def det(x: float, y: float, ident: int, speed: float, rng: np.random.Generator, noise: float) -> Detection:
    sharp = speed < 150
    sigma = noise if sharp else noise * 6
    return Detection(
        0, 0, 25, x + rng.normal(0, sigma), y + rng.normal(0, sigma), 0.9 if sharp else 0.6, "ball", 1,
        LABELS.get(ident), "blob" if sharp else "smear",
    )  # fmt: skip


def emit(
    sim: Sim,
    rng: np.random.Generator,
    *,
    noise: float = 0.05,
    hidden=lambda ball, t: False,
    arm: list[list[float]] | None = None,
) -> list[Detection]:
    """The detections for the current instant. `hidden(ball, t)` drops a ball; `arm` is an outline (cm) that hides
    whatever is under it and is itself reported as an occluder."""
    out = []
    poly = np.asarray(arm, np.float32) if arm else None
    for b in sim.balls:
        if b.potted_at is not None or hidden(b, sim.t):
            continue
        if poly is not None:
            import cv2

            if cv2.pointPolygonTest(poly, (float(b.x), float(b.y)), False) >= 0:
                continue
        out.append(det(b.x, b.y, b.ident, b.speed, rng, noise))
    if arm:
        cx, cy = np.mean(arm, axis=0)
        out.append(
            Detection(
                0, 0, 25, float(cx), float(cy), 0.3, "occluder", 9, None, "occluder", {"outline_cm": arm}
            )
        )
    return out
