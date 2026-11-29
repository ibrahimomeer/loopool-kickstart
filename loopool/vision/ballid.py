"""Ball identity from appearance: cue / 8 / solid / stripe, and the number from the ball's colour.

Pool balls come in fixed pairs: a solid and a stripe share one colour (1 and 9 yellow, 2 and 10 blue, ...).
So the number is known from two cheap measurements on the ball's pixels:
  * how much of the ball is WHITE: stripes show a white band (a good share of the ball), solids only a
    small number disc; the cue ball is almost all white (cream);
  * the dominant COLOUR of the non-white part, mapped through the table's colour set.
The numbers themselves are too small to read, and need not be. A ball seen from one side can look
ambiguous, so the tracker (Phase 3) averages these per-frame guesses over time while the ball is at rest.
Every label carries a confidence and the raw measurements, so a caller can tell a sure call from a guess.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# Which number each colour is on a given table's ball set. The camera page of the old app offered these two.
BALL_SETS: dict[str, dict[str, int]] = {
    "standard": {"yellow": 1, "blue": 2, "red": 3, "purple": 4, "orange": 5, "green": 6, "maroon": 7},
    "pink": {"yellow": 1, "blue": 2, "red": 3, "pink": 4, "purple": 5, "green": 6, "orange": 7},
}

# OpenCV hue runs 0-179. Ranges were tuned on the demo table (see tests/replay/test_demo_ballid.py); the
# red-family colours are told apart by brightness and saturation.
# Red vs maroon: the demo table's bright pinkish-red balls (3, 11) have V 253-255, its dark red ones (7, 15) V 194-213.
# A better answer than a fixed cut is to learn each table's palette from the opening rack (see CHANGELOG.md, Phase 3).
RED_MAROON_V = 235
WHITE_S_MAX, WHITE_V_MIN = 75, 150  # white / cream: low saturation, bright
BLACK_V_MAX = 70
STRIPE_WHITE_SURE = 0.30  # this much white (of the ball's visible pixels) can only be a stripe
SOLID_WHITE_MAX = 0.06  # this little white is glare or the edge of a number disc: a solid
NUMBER_DISC_OFFSET = 0.45  # a number disc sits within this fraction of the radius of the ball's centre
RIM_WHITE_STRIPE_MIN = (
    0.145  # white only at the rim, this much or more: a stripe's cap (demo: 3-ball 0.12, 9-ball 0.17)
)
CUE_WHITE_MIN = (
    0.88  # the cue ball is uniformly cream; a stripe showing mostly its white band still has colour
)
CUE_CHROMA_MAX = 0.05  # the cue's few dots; a stripe's band is a crescent of several percent at least
EIGHT_BLACK_MIN = 0.40


@dataclass(frozen=True)
class BallLabel:
    kind: str  # "cue" | "eight" | "solid" | "stripe" | "unknown"
    number: int | None  # 1-15 for coloured balls, 8 for the eight, None for the cue ball / unknown
    colour: str | None
    confidence: float  # 0-1: how sure this single-frame call is
    white_fraction: float
    black_fraction: float
    chroma_fraction: float = 0.0

    @property
    def name(self) -> str:
        return {"cue": "cue", "eight": "8", "unknown": "?"}.get(
            self.kind, f"{self.kind[0]}{self.number}" if self.number else self.kind
        )


def _hue_colour(h: float, s: float, v: float, ball_set: str) -> tuple[str, float]:
    """Map a ball's dominant (hue, saturation, value) to a colour name of its set, with a 0-1 fit score."""
    pink = ball_set == "pink"
    if h < 8 or h >= 165:  # the red family: red, maroon, pink
        if v < RED_MAROON_V and not pink:
            return "maroon", 0.8
        if pink and s < 150 and v >= 150:
            return "pink", 0.7
        if pink and v < 135:
            return "pink", 0.5  # the pink-set 4 can look dark red or maroon
        return "red", 0.9
    if h < 19:
        return "orange", 0.9
    if h < 36:
        return "yellow", 0.9
    if h < 100:
        return "green", 0.85
    if h < 126:
        return "blue", 0.85
    return "purple", 0.8


def _white_is_a_number_disc(white2d: np.ndarray, r: int) -> bool:
    """Between "a little" and "a lot" of white: is it one compact patch near the middle (a solid's number circle,
    maybe plus its glare), or is it the white of a stripe (at the rim, or on both sides of the band)?"""
    merged = cv2.dilate(
        white2d.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(r * 0.3)) | 1,) * 2),
    )
    n, _, stats, cents = cv2.connectedComponentsWithStats(merged)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.02 * math.pi * r * r]
    if len(big) != 1:
        return False
    cx, cy = cents[big[0]]
    return math.hypot(cx - r, cy - r) <= NUMBER_DISC_OFFSET * r


def classify_ball(
    image: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    ball_set: str = "standard",
    felt_hsv: tuple[float, float, float] | None = None,
) -> BallLabel:
    """Label one ball from the pixels inside its circle (image is BGR; radius in pixels).

    `felt_hsv` is the table's cloth colour. Pixels that match it (background showing at the rim, or a ball
    pressed against a cushion) are left out, so they can't pass for the ball's blue.
    """
    r = max(4, int(round(radius * 0.85)))  # inside the ball: past this the rim shadow and the felt creep in
    x0, y0 = int(round(cx)) - r, int(round(cy)) - r
    if x0 < 0 or y0 < 0 or x0 + 2 * r + 1 > image.shape[1] or y0 + 2 * r + 1 > image.shape[0]:
        return BallLabel("unknown", None, None, 0.0, 0.0, 0.0)
    crop = image[y0 : y0 + 2 * r + 1, x0 : x0 + 2 * r + 1]
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    inside = (xx * xx + yy * yy) <= r * r
    hsv_img = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if felt_hsv is not None:
        fh, fs, fv = felt_hsv
        dh = np.abs(hsv_img[..., 0].astype(np.float32) - fh)
        cloth = (
            (np.minimum(dh, 180 - dh) <= 9) & (hsv_img[..., 1] >= 0.8 * fs) & (hsv_img[..., 2] >= 0.9 * fv)
        )
        inside = inside & ~cloth
    if inside.sum() < 0.35 * math.pi * r * r:
        return BallLabel("unknown", None, None, 0.0, 0.0, 0.0)
    hsv = hsv_img[inside].astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    n = float(len(h))
    white = (s <= WHITE_S_MAX) & (v >= WHITE_V_MIN)
    black = v <= BLACK_V_MAX
    chroma = ~white & ~black & (s >= 90) & (v >= 60)
    wf, bf, cf = float(white.sum() / n), float(black.sum() / n), float(chroma.sum() / n)
    white2d = np.zeros(inside.shape, bool)
    white2d[inside] = white

    if bf >= EIGHT_BLACK_MIN:
        return BallLabel("eight", 8, "black", min(1.0, 0.55 + bf / 2), wf, bf, cf)
    if wf >= CUE_WHITE_MIN and chroma.sum() <= CUE_CHROMA_MAX * n:
        return BallLabel("cue", None, "white", min(1.0, 0.5 + (wf - CUE_WHITE_MIN) * 2 + 0.2), wf, bf, cf)
    if chroma.sum() < 0.08 * n:
        return BallLabel("unknown", None, None, 0.1, wf, bf, cf)

    # dominant hue of the coloured part: the peak of a circular histogram, weighted by saturation
    hist = np.bincount(h[chroma].astype(int) % 180, weights=s[chroma], minlength=180)
    hist = np.convolve(np.r_[hist[-4:], hist, hist[:4]], np.ones(9) / 9, mode="same")[4:-4]
    peak = int(np.argmax(hist))
    near = chroma & (np.minimum(np.abs(h - peak), 180 - np.abs(h - peak)) <= 12)
    ph, ps, pv = float(np.median(h[near])), float(np.median(s[near])), float(np.median(v[near]))
    colour, fit = _hue_colour(ph, ps, pv, ball_set)
    number = BALL_SETS.get(ball_set, BALL_SETS["standard"]).get(colour)
    if wf >= STRIPE_WHITE_SURE:
        stripe, margin = True, wf - STRIPE_WHITE_SURE + 0.15
    elif wf <= SOLID_WHITE_MAX:
        stripe, margin = False, SOLID_WHITE_MAX - wf + 0.15
    else:
        # The grey zone. One compact patch near the middle is a solid's number circle (regulation sets have big
        # ones). Otherwise the white is at the rim, where a solid's foreshortened number and a stripe's cap look
        # alike, so fall back on how much there is. Either way this is a guess: the confidence is kept low so
        # that tracking over time (which sees the ball turn) outvotes it.
        centred = _white_is_a_number_disc(white2d, r)
        stripe = False if centred else wf >= RIM_WHITE_STRIPE_MIN
        margin = 0.05
    if number is None:
        return BallLabel("unknown", None, colour, 0.2, wf, bf, cf)
    conf = fit * min(1.0, 0.55 + margin * 3) * min(1.0, 0.5 + float(near.sum()) / n)
    return BallLabel(
        "stripe" if stripe else "solid",
        number + 8 if stripe else number,
        colour,
        float(min(1.0, conf)),
        wf,
        bf,
        cf,
    )
