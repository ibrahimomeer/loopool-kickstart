"""Phase 1 replay checks: the demo video's calibration (test_videos/demo.calibration.json) must put the
playing surface, the pockets and the ball scale where they really are in the footage."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from loopool.config import TEST_VIDEOS_DIR
from loopool.vision.calibration import Calibration, cushion_edge_offsets
from loopool.vision.source import read_frame_at

pytestmark = pytest.mark.replay

PX_PER_CM, MARGIN = 8.0, 8.0


@pytest.fixture(scope="module")
def cal() -> Calibration:
    path = TEST_VIDEOS_DIR / "demo.calibration.json"
    if not path.is_file():
        pytest.skip("demo.calibration.json is missing")
    return Calibration.load(path)


def warped(demo_video, cal, t):
    return cal.warp(read_frame_at(demo_video, t).image, PX_PER_CM, MARGIN)


def test_calibration_is_sane_for_a_7ft_table(cal):
    assert cal.problems() == []
    assert (cal.table.length, cal.table.width) == (193.0, 96.5)
    assert cal.image_size == (1920, 1080)


@pytest.mark.parametrize("t", [0, 30, 90, 150, 190])
def test_the_playing_surface_is_felt(demo_video, cal, t):
    """Inside the four corners there is blue cloth (plus a few balls and the corner pockets), nothing else."""
    hsv = cv2.cvtColor(warped(demo_video, cal, t), cv2.COLOR_BGR2HSV)
    x0, y0, x1, y1 = (int((v + MARGIN) * PX_PER_CM) for v in (0, 0, cal.table.length, cal.table.width))
    inner = hsv[y0:y1, x0:x1]
    felt = (inner[..., 0] >= 95) & (inner[..., 0] <= 125) & (inner[..., 1] > 120) & (inner[..., 2] > 120)
    assert felt.mean() >= 0.94, f"only {felt.mean():.1%} of the playing surface is felt at t={t}s"


def test_pocket_zones_sit_on_the_pocket_cups(demo_video, cal):
    """Each of the six zones is partly black (the cup), plain felt is not. t=0 is the racked table: no ball near a pocket."""
    gray = cv2.cvtColor(warped(demo_video, cal, 0), cv2.COLOR_BGR2GRAY)
    yy, xx = np.mgrid[0 : gray.shape[0], 0 : gray.shape[1]]

    def dark_fraction(x_cm, y_cm, r_cm):
        disc = (
            np.hypot(xx - (x_cm + MARGIN) * PX_PER_CM, yy - (y_cm + MARGIN) * PX_PER_CM) <= r_cm * PX_PER_CM
        )
        return float(((gray < 45) & disc).sum() / disc.sum())

    for p in cal.table.pockets:
        assert dark_fraction(p.x, p.y, p.radius) >= 0.15, f"pocket {p.name} is not on a pocket cup"
    for x, y in [(60, 25), (100, 70), (150, 30), (40, 80)]:
        assert dark_fraction(x, y, 9.0) <= 0.02, f"({x}, {y}) is plain felt but looks dark"


def test_ball_scale_matches_a_real_ball(demo_video, cal):
    """At t=0 the only ball on the right half of the table is the cue ball. Its size in the picture must be
    what the calibration predicts for a real 5.715 cm ball at that spot (the 7 ft table size is right)."""
    img = read_frame_at(demo_video, 0).image
    region = cal.to_image([[70, 3], [190, 3], [190, 93], [70, 93]])
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(region).astype(np.int32)], 255)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 90) & (hsv[..., 2] > 150) & (mask > 0)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(white)
    assert n > 1, "no cue ball found"
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    measured = max(stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT])
    x_cm, y_cm = cal.to_table([centroids[k]])[0]
    expected = cal.px_per_cm_at(x_cm, y_cm) * cal.table.ball_diameter
    assert measured == pytest.approx(expected, rel=0.12), (
        f"ball at ({x_cm:.0f}, {y_cm:.0f}) cm is {measured}px across, the calibration implies {expected:.1f}px"
    )


@pytest.mark.parametrize("t", [0, 30, 120])
def test_cushion_edges_sit_on_the_calibrated_rectangle(demo_video, cal, t):
    """The strictest check: the dark cushion-edge line in the picture lies on each side of the calibrated table.
    A corner 20 px (2 cm) off, or a bumped camera, shows up here; the felt and pocket checks above would not notice."""
    offsets = cushion_edge_offsets(cal, read_frame_at(demo_video, t).image)
    assert all(abs(v) <= 0.5 for v in offsets.values()), (
        f"cushion edges are off the calibration by (cm): {offsets}"
    )
