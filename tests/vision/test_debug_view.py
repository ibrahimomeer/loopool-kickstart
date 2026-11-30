from __future__ import annotations

import numpy as np

from loopool.vision.ballid import BallLabel
from loopool.vision.debug_view import TopDownView, draw_overlay, side_by_side
from loopool.vision.detector import ClassicalDetector, Detection

from ..synth import CAL, blank, draw_ball


def test_overlay_draws_detections_without_changing_the_input():
    img = blank()
    draw_ball(img, 100, 50, "red")
    before = img.copy()
    dets = ClassicalDetector().detect(img, CAL)
    out = draw_overlay(img, CAL, dets)
    assert np.array_equal(img, before)
    assert not np.array_equal(out, draw_overlay(img, CAL))


def test_side_by_side_is_two_panels_of_the_requested_height():
    img = blank()
    out = side_by_side(img, CAL, height=300, label="t=1", detections=[])
    assert out.shape[0] == 300 and out.shape[1] > 600 and out.dtype == np.uint8


def test_topdown_draws_balls_in_cm_and_occluders():
    view = TopDownView(CAL, px_per_cm=6)
    base = view.canvas()
    lab = BallLabel("solid", 3, "red", 0.9, 0.0, 0.0)
    img = view.canvas(detections=[Detection(0, 0, 20, 100, 50, 0.9, "ball", 1, lab, "blob")])
    cx, cy = view.p(100, 50)
    assert not np.array_equal(
        img[cy - 30 : cy + 30, cx - 30 : cx + 30], base[cy - 30 : cy + 30, cx - 30 : cx + 30]
    )
    occ = view.canvas(detections=[Detection(0, 0, 20, 60, 30, 0.3, "occluder", 9, None, "occluder")])
    assert not np.array_equal(occ, base)
