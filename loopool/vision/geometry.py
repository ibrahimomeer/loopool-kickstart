"""Table geometry in real units (centimetres): the playing surface, six pocket zones and four rails.

Coordinates ("table cm"):
    origin (0, 0) = top-left corner of the playing surface as drawn on the bar TV
    x runs along the long side (0 .. length), y along the short side (0 .. width)
The playing surface is the rectangle bounded by the cushion noses. A ball centre can be anywhere inside it
inset by one ball radius. The cushion nose sits about as high above the cloth as a ball's centre, so a
homography fitted to the nose corners is also a good map for ball centres.

Pocket order matches the UI (`TABLE.pockets` in the old engine.js):
    0 top-left, 1 top-middle, 2 top-right, 3 bottom-left, 4 bottom-middle, 5 bottom-right
"""

from __future__ import annotations

import math
from dataclasses import dataclass

BALL_DIAMETER_CM = 5.715  # 2 1/4 in, the standard pool ball

# Playing surface, cushion nose to cushion nose, in cm (length, width). All editable per table.
TABLE_PRESETS: dict[str, tuple[float, float]] = {
    "7ft": (193.0, 96.5),
    "8ft": (224.0, 112.0),
    "9ft": (254.0, 127.0),
}

POCKET_NAMES = ("top-left", "top-middle", "top-right", "bottom-left", "bottom-middle", "bottom-right")
RAIL_NAMES = ("top", "right", "bottom", "left")

# The bar TV and phone UI draw the table on a 1000 x 500 canvas (old engine.js TABLE).
UI_WIDTH, UI_HEIGHT = 1000.0, 500.0


@dataclass(frozen=True)
class Rail:
    """A cushion, as the line along its nose. `normal` points from the cushion into the table."""

    name: str
    p0: tuple[float, float]
    p1: tuple[float, float]
    normal: tuple[float, float]

    def distance(self, x: float, y: float) -> float:
        """Perpendicular distance from a point to this rail's line (positive inside the table)."""
        return (x - self.p0[0]) * self.normal[0] + (y - self.p0[1]) * self.normal[1]


@dataclass(frozen=True)
class Pocket:
    index: int
    name: str
    x: float
    y: float
    radius: float  # capture zone: a ball that vanishes inside this circle was potted

    def contains(self, x: float, y: float) -> bool:
        return math.hypot(x - self.x, y - self.y) <= self.radius


@dataclass(frozen=True)
class TableSpec:
    length: float  # cm, along x
    width: float  # cm, along y
    ball_diameter: float = BALL_DIAMETER_CM
    pocket_radius: float = 9.0  # cm; about 1.6 ball diameters: the mouth plus a little slack

    def __post_init__(self) -> None:
        if self.length <= 0 or self.width <= 0 or self.ball_diameter <= 0 or self.pocket_radius <= 0:
            raise ValueError("table dimensions must be positive")
        if not 1.5 <= self.length / self.width <= 2.5:
            raise ValueError(f"a pool table is about 2:1, not {self.length} x {self.width} cm")

    @classmethod
    def from_preset(cls, name: str, **kw: float) -> TableSpec:
        try:
            length, width = TABLE_PRESETS[name]
        except KeyError:
            raise ValueError(f"unknown table size {name!r}; choose one of {sorted(TABLE_PRESETS)}") from None
        return cls(length, width, **kw)

    @property
    def ball_radius(self) -> float:
        return self.ball_diameter / 2

    @property
    def corners(self) -> tuple[tuple[float, float], ...]:
        """Table cm of the four playing-surface corners, in the order top-left, top-right, bottom-right, bottom-left."""
        return ((0.0, 0.0), (self.length, 0.0), (self.length, self.width), (0.0, self.width))

    @property
    def pockets(self) -> tuple[Pocket, ...]:
        L, W, r = self.length, self.width, self.pocket_radius
        centres = ((0, 0), (L / 2, 0), (L, 0), (0, W), (L / 2, W), (L, W))
        return tuple(Pocket(i, POCKET_NAMES[i], float(x), float(y), r) for i, (x, y) in enumerate(centres))

    @property
    def rails(self) -> tuple[Rail, ...]:
        L, W = self.length, self.width
        return (
            Rail("top", (0, 0), (L, 0), (0, 1)),
            Rail("right", (L, 0), (L, W), (-1, 0)),
            Rail("bottom", (L, W), (0, W), (0, -1)),
            Rail("left", (0, W), (0, 0), (1, 0)),
        )

    def pocket_at(self, x: float, y: float) -> int | None:
        """Index of the pocket zone containing the point (nearest if zones overlap), or None."""
        best, best_d = None, math.inf
        for p in self.pockets:
            d = math.hypot(x - p.x, y - p.y)
            if d <= p.radius and d < best_d:
                best, best_d = p.index, d
        return best

    def nearest_rail(self, x: float, y: float) -> tuple[Rail, float]:
        """The closest cushion and the distance from the point to its nose line."""
        rail = min(self.rails, key=lambda r: abs(r.distance(x, y)))
        return rail, rail.distance(x, y)

    def inside(self, x: float, y: float, *, inset: float = 0.0) -> bool:
        """Is the point inside the playing surface, shrunk by `inset` cm on every side?"""
        return inset <= x <= self.length - inset and inset <= y <= self.width - inset

    def to_ui(self, x: float, y: float) -> tuple[float, float]:
        """Table cm -> the UI's 1000 x 500 units (what `positions` in the public state use)."""
        return x * UI_WIDTH / self.length, y * UI_HEIGHT / self.width

    def from_ui(self, ux: float, uy: float) -> tuple[float, float]:
        return ux * self.length / UI_WIDTH, uy * self.width / UI_HEIGHT
