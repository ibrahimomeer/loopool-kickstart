"""Synthetic pool-table pictures with balls at known positions, for testing detection without any video."""

from __future__ import annotations

import cv2
import numpy as np

from loopool.vision.calibration import Calibration
from loopool.vision.geometry import TableSpec

SIZE = (1920, 1080)
CORNERS = ((210.0, 120.0), (1710.0, 150.0), (1650.0, 900.0), (170.0, 860.0))
CAL = Calibration(TableSpec.from_preset("7ft"), CORNERS, SIZE)


def hsv(h: int, s: int, v: int) -> tuple[int, int, int]:
    """OpenCV HSV (hue 0-179) -> BGR."""
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


FELT_BLUE = hsv(101, 254, 255)
FELT_GREEN = hsv(60, 200, 150)
# (hue, saturation, value) of each ball colour, as measured on the demo table (red = the bright pinkish-red 3/11,
# maroon = the darker 7/15: see RED_MAROON_V in vision/ballid.py)
COLOURS = {
    "yellow": hsv(27, 230, 245), "orange": hsv(12, 240, 240), "red": hsv(177, 170, 255), "maroon": hsv(3, 185, 205),
    "purple": hsv(135, 200, 140), "blue": hsv(118, 245, 170), "green": hsv(75, 220, 110), "black": hsv(100, 20, 30),
}  # fmt: skip
CREAM = hsv(25, 35, 240)
WHITE = (250, 250, 250)


def blank(felt: tuple[int, int, int] = FELT_BLUE, cal: Calibration = CAL) -> np.ndarray:
    """Felt inside the table corners, a plain brown 'wood' outside."""
    img = np.full((SIZE[1], SIZE[0], 3), (40, 70, 110), np.uint8)
    cv2.fillPoly(img, [np.round(np.asarray(cal.corners_px)).astype(np.int32)], felt)
    return img


def px_radius(cal: Calibration, x_cm: float, y_cm: float) -> float:
    return cal.px_per_cm_at(x_cm, y_cm) * cal.table.ball_radius


def draw_ball(
    img: np.ndarray, x_cm: float, y_cm: float, colour: str = "yellow", *, stripe: bool = False, cue: bool = False,
    cal: Calibration = CAL,
) -> None:  # fmt: skip
    """Paint a ball: solid colour with a white number disc, a stripe (white with a coloured band), the black 8 or the cue."""
    ((cx, cy),) = cal.to_image([[x_cm, y_cm]])
    r = px_radius(cal, x_cm, y_cm)
    c = (round(cx), round(cy))
    if cue:
        cv2.circle(img, c, round(r), CREAM, -1, cv2.LINE_AA)
        for dx, dy in ((0.45, -0.5), (-0.4, 0.45)):  # the two small red dots
            cv2.circle(
                img, (round(cx + dx * r), round(cy + dy * r)), max(2, round(r * 0.1)), COLOURS["red"], -1
            )
        return
    col = COLOURS[colour]
    if stripe:
        cv2.circle(img, c, round(r), WHITE, -1, cv2.LINE_AA)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.circle(mask, c, round(r), 255, -1)
        band = np.zeros_like(mask)
        cv2.rectangle(
            band, (round(cx - r), round(cy - r * 0.55)), (round(cx + r), round(cy + r * 0.55)), 255, -1
        )
        img[(mask > 0) & (band > 0)] = col
    else:
        cv2.circle(img, c, round(r), col, -1, cv2.LINE_AA)
        cv2.circle(img, c, round(r * 0.3), WHITE, -1, cv2.LINE_AA)  # the number disc
    cv2.circle(img, (round(cx - r * 0.25), round(cy - r * 0.25)), max(2, round(r * 0.12)), WHITE, -1)  # glare
