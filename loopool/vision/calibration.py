"""Table calibration: four clicked corners -> homography between the camera image and the table in cm.

The user clicks the four corners of the playing surface once (see geometry.py for exactly where that is).
`Calibration` then converts image pixels <-> table cm and warps a frame into a top-down view in real units.

Detection runs on the original frame and the box centres are mapped through the homography (see CHANGELOG.md
section 5); the warp here is for the debug view and the calibration preview.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from .geometry import TableSpec

SCHEMA_VERSION = 1
Point = tuple[float, float]


def order_corners(points: list[Point] | np.ndarray, rotate: int = 0) -> tuple[Point, ...]:
    """Put four clicked points in the order top-left, top-right, bottom-right, bottom-left (clockwise).

    The first point is the table's origin and the first side (towards the second point) runs along the
    long side of the table, so a camera mounted in portrait still gives table x along the long side.
    `rotate` turns the labels by that many quarter turns to pick a different origin (the same table
    seen from the other end), keeping the order clockwise.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    if len({tuple(p) for p in pts.tolist()}) != 4:
        raise ValueError("the four corners must be four different points")
    s, d = pts.sum(axis=1), pts[:, 0] - pts[:, 1]
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmax(d)], pts[np.argmin(d)]
    ordered = [tl, tr, br, bl]
    if (
        len({tuple(p) for p in ordered}) != 4
    ):  # a very rotated quad can fool the sum/diff trick: use the angle
        c = pts.mean(axis=0)
        by_angle = sorted(pts.tolist(), key=lambda p: math.atan2(p[1] - c[1], p[0] - c[0]))
        start = min(range(4), key=lambda i: by_angle[i][0] + by_angle[i][1])
        ordered = [np.array(by_angle[(start + i) % 4]) for i in range(4)]
    if np.linalg.norm(ordered[1] - ordered[0]) < np.linalg.norm(ordered[3] - ordered[0]):
        ordered = ordered[1:] + ordered[:1]  # portrait view: make the long side the x axis
    k = rotate % 4
    ordered = ordered[k:] + ordered[:k]
    return tuple((float(p[0]), float(p[1])) for p in ordered)


@dataclass(frozen=True)
class Calibration:
    table: TableSpec
    corners_px: tuple[Point, ...]  # image pixels of the table's (0,0), (L,0), (L,W), (0,W), clockwise
    image_size: tuple[int, int]  # (width, height) of the frame the corners were clicked on

    def __post_init__(self) -> None:
        if len(self.corners_px) != 4:
            raise ValueError("a calibration needs exactly four corners")

    # ---- homography ----
    @cached_property
    def H(self) -> np.ndarray:
        """3x3 homography: image pixels -> table cm."""
        src = np.asarray(self.corners_px, dtype=np.float32)
        dst = np.asarray(self.table.corners, dtype=np.float32)
        return cv2.getPerspectiveTransform(src, dst).astype(np.float64)

    @cached_property
    def H_inv(self) -> np.ndarray:
        """3x3 homography: table cm -> image pixels."""
        return np.linalg.inv(self.H)

    def to_table(self, points_px: np.ndarray | list) -> np.ndarray:
        """Image pixels (N, 2) -> table cm (N, 2)."""
        p = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H).reshape(-1, 2)

    def to_image(self, points_cm: np.ndarray | list) -> np.ndarray:
        """Table cm (N, 2) -> image pixels (N, 2)."""
        p = np.asarray(points_cm, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H_inv).reshape(-1, 2)

    def px_per_cm_at(self, x_cm: float, y_cm: float) -> float:
        """How many image pixels one cm of table covers near a point (used to sanity-check ball size)."""
        o, px, py = self.to_image([[x_cm, y_cm], [x_cm + 1.0, y_cm], [x_cm, y_cm + 1.0]])
        return float((np.linalg.norm(px - o) + np.linalg.norm(py - o)) / 2)

    def scaled_to(self, size: tuple[int, int]) -> Calibration:
        """The same calibration for frames of another resolution (e.g. calibrated on 1080p, running at 720p)."""
        sx, sy = size[0] / self.image_size[0], size[1] / self.image_size[1]
        return Calibration(self.table, tuple((x * sx, y * sy) for x, y in self.corners_px), size)

    # ---- top-down warp ----
    def warp_matrix(self, px_per_cm: float, margin_cm: float) -> np.ndarray:
        m = margin_cm
        S = np.array([[px_per_cm, 0, m * px_per_cm], [0, px_per_cm, m * px_per_cm], [0, 0, 1.0]])
        return S @ self.H

    def warp_size(self, px_per_cm: float, margin_cm: float) -> tuple[int, int]:
        return (
            int(round((self.table.length + 2 * margin_cm) * px_per_cm)),
            int(round((self.table.width + 2 * margin_cm) * px_per_cm)),
        )

    def warp(self, image: np.ndarray, px_per_cm: float = 8.0, margin_cm: float = 8.0) -> np.ndarray:
        """Top-down view of the playing surface, with `margin_cm` of rail and pocket around it."""
        return cv2.warpPerspective(
            image, self.warp_matrix(px_per_cm, margin_cm), self.warp_size(px_per_cm, margin_cm)
        )

    # ---- checks ----
    def problems(self) -> list[str]:
        """Reasons this calibration is probably wrong. Empty = looks fine."""
        out: list[str] = []
        pts = np.asarray(self.corners_px, dtype=np.float64)
        w, h = self.image_size
        cross = []
        for i in range(4):
            a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
            cross.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        if not (all(v > 0 for v in cross)):
            out.append(
                "The corners do not form a clockwise, convex four-sided shape. Check that each corner is on the right spot."
            )
            return out
        area = 0.5 * abs(
            sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))
        )
        if area < 0.15 * w * h:
            out.append("The table covers less than 15% of the picture. Move the camera closer or zoom in.")
        if (
            (pts[:, 0] < -0.1 * w).any()
            or (pts[:, 0] > 1.1 * w).any()
            or (pts[:, 1] < -0.1 * h).any()
            or (pts[:, 1] > 1.1 * h).any()
        ):
            out.append("A corner is far outside the picture.")

        def side(i: int, j: int) -> float:
            return float(np.linalg.norm(pts[i] - pts[j]))

        top, bottom, left, right = side(0, 1), side(3, 2), side(0, 3), side(1, 2)
        ratio = ((top + bottom) / 2) / ((left + right) / 2)
        want = self.table.length / self.table.width
        if not 0.75 * want <= ratio <= 1.25 * want:
            out.append(
                f"The shape is {ratio:.2f}:1 in the picture but a {self.table.length:.0f} x {self.table.width:.0f} cm table is "
                f"{want:.2f}:1. Pick the right table size, or the corners are in the wrong places."
            )
        if not 0.5 <= top / bottom <= 2 or not 0.5 <= left / right <= 2:
            out.append(
                "The picture is strongly tilted. Mount the camera looking straight down for accurate results."
            )
        return out

    # ---- storage ----
    def to_dict(self) -> dict:
        return {
            "version": SCHEMA_VERSION,
            "table": {
                "length_cm": self.table.length,
                "width_cm": self.table.width,
                "ball_diameter_cm": self.table.ball_diameter,
                "pocket_radius_cm": self.table.pocket_radius,
            },
            "corners_px": [[x, y] for x, y in self.corners_px],
            "image_size": list(self.image_size),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Calibration:
        if d.get("version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported calibration version {d.get('version')!r}")
        t = d["table"]
        table = TableSpec(t["length_cm"], t["width_cm"], t["ball_diameter_cm"], t["pocket_radius_cm"])
        return cls(
            table,
            tuple((float(x), float(y)) for x, y in d["corners_px"]),
            (int(d["image_size"][0]), int(d["image_size"][1])),
        )

    def save(self, path: str | Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        return cls.from_dict(json.loads(Path(path).read_text()))


def cushion_edge_offsets(
    cal: Calibration, image: np.ndarray, *, px_per_cm: float = 8.0, search_cm: float = 5.0
) -> dict[str, float]:
    """How far, in cm, the cushion edge in the picture is from where the calibration puts it, per rail.

    The inner edge of each cushion casts a thin dark line. In the top-down warp that line should sit exactly
    on the table's rectangle edge; this finds the darkest line within `search_cm` of each edge (skipping the
    pockets) and reports its offset, positive = outside the table. Near 0 means the corners are right; a few
    cm means a corner is misplaced, or the camera was bumped since calibrating.

    Needs the cushion edge to be visible as a darker line, which holds for the demo table but not for every
    cloth, so treat it as a check and a drift alarm, not as a requirement.
    """
    t = cal.table
    margin = search_cm + 1.0
    gray = cv2.cvtColor(cal.warp(image, px_per_cm, margin), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5)

    def at(v_cm: float) -> int:
        return round((v_cm + margin) * px_per_cm)

    r = round(search_cm * px_per_cm)
    along_x = np.r_[at(0.2 * t.length) : at(0.45 * t.length), at(0.55 * t.length) : at(0.8 * t.length)]
    along_y = np.arange(at(0.25 * t.width), at(0.75 * t.width))
    out: dict[str, float] = {}
    for name, y, sign in (("top", 0.0, -1), ("bottom", t.width, 1)):
        profile = gray[at(y) - r : at(y) + r + 1][:, along_x].mean(axis=1)
        out[name] = sign * (int(np.argmin(profile)) - r) / px_per_cm
    for name, x, sign in (("left", 0.0, -1), ("right", t.length, 1)):
        profile = gray[:, at(x) - r : at(x) + r + 1][along_y, :].mean(axis=0)
        out[name] = sign * (int(np.argmin(profile)) - r) / px_per_cm
    return {k: round(v, 3) for k, v in out.items()}


def write_json(path: str | Path, data: dict) -> None:
    """Write JSON atomically so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
