from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from loopool.vision.rack import fit_rack, template_sites

R = 22.0


def blob(
    kind: str, centre=(260.0, 240.0), angle_deg=0.0, radius=R, shape=(480, 520)
) -> tuple[np.ndarray, np.ndarray]:
    """A binary mask made of touching balls in a rack, and the true ball centres."""
    th = math.radians(angle_deg)
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    sites = template_sites(kind, radius) @ rot + np.array(centre)
    mask = np.zeros(shape, np.uint8)
    for x, y in sites:
        cv2.circle(mask, (round(x), round(y)), round(radius * 1.04), 1, -1)
    return mask, sites


def match_error(found: np.ndarray, truth: np.ndarray) -> float:
    """Largest distance from a true centre to the nearest found centre."""
    return max(float(np.min(np.hypot(*(found - t).T))) for t in truth)


def test_templates_have_the_right_number_of_balls_and_touch():
    for kind, n in (("triangle15", 15), ("triangle10", 10), ("diamond9", 9)):
        s = template_sites(kind, R)
        assert len(s) == n
        d = np.hypot(*(s[:, None] - s[None]).transpose(2, 0, 1))
        assert np.min(d[d > 0]) == pytest.approx(2 * R)  # neighbours touch exactly
        assert s.mean(axis=0) == pytest.approx([0, 0], abs=1e-9)


@pytest.mark.parametrize("angle", [0, 17, 90, 133, 251])
def test_triangle15_is_found_at_any_angle(angle):
    mask, truth = blob("triangle15", angle_deg=angle)
    fit = fit_rack(mask, R)
    assert fit is not None and fit.kind == "triangle15"
    assert fit.iou > 0.9
    assert match_error(fit.sites, truth) < 3.0  # within about 3 px of every true ball centre


def test_each_rack_kind_is_recognised():
    for kind in ("triangle10", "diamond9", "triangle15"):
        mask, truth = blob(kind, angle_deg=40)
        fit = fit_rack(mask, R)
        assert fit is not None and fit.kind == kind, kind
        assert len(fit.sites) == len(truth)


def test_not_a_rack_gives_none():
    mask = np.zeros((300, 300), np.uint8)
    cv2.circle(mask, (150, 150), round(R), 1, -1)  # one ball
    assert fit_rack(mask, R) is None
    mask = np.zeros((300, 300), np.uint8)
    cv2.rectangle(mask, (20, 140), (280, 160), 1, -1)  # a long thin object (a cue)
    assert fit_rack(mask, R) is None
    assert fit_rack(np.zeros((50, 50), np.uint8), R) is None


def test_a_loose_blob_of_the_right_area_fits_badly():
    """Random blob with a rack's area but not a rack's shape must not be accepted at the detector's 0.75 IoU bar."""
    rng = np.random.default_rng(3)
    mask = np.zeros((480, 520), np.uint8)
    for _ in range(15):
        cv2.circle(mask, (int(rng.uniform(80, 440)), int(rng.uniform(80, 400))), round(R), 1, -1)
    fit = fit_rack(mask, R)
    assert fit is None or fit.iou < 0.75


def test_warm_start_from_the_previous_fit_is_enough():
    mask, truth = blob("triangle15", angle_deg=75)
    first = fit_rack(mask, R)
    again = fit_rack(mask, R, hint=first)
    assert again is not None and match_error(again.sites, truth) < 3.0
