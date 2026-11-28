from __future__ import annotations

import itertools
import json

import cv2
import numpy as np
import pytest

from loopool.vision.calibration import Calibration, cushion_edge_offsets, order_corners
from loopool.vision.geometry import TableSpec
from loopool.vision.store import TableStore, normalise_table_id

TABLE = TableSpec.from_preset("7ft")
# A made-up camera view of a 7 ft table: slightly rotated and a little perspective, in a 1920x1080 frame.
CORNERS = ((210.0, 120.0), (1710.0, 150.0), (1650.0, 900.0), (170.0, 860.0))
SIZE = (1920, 1080)


@pytest.fixture
def cal() -> Calibration:
    return Calibration(TABLE, CORNERS, SIZE)


# ---------- homography ----------
def test_corners_map_to_table_corners_and_back(cal):
    assert cal.to_table(CORNERS) == pytest.approx(np.array(TABLE.corners), abs=1e-6)
    assert cal.to_image(TABLE.corners) == pytest.approx(np.array(CORNERS), abs=1e-6)


def test_round_trip_for_arbitrary_points(cal):
    rng = np.random.default_rng(7)
    cm = rng.uniform([0, 0], [TABLE.length, TABLE.width], size=(200, 2))
    assert cal.to_table(cal.to_image(cm)) == pytest.approx(cm, abs=1e-6)


def test_centre_of_the_table_is_inside_the_picture(cal):
    ((x, y),) = cal.to_image([[TABLE.length / 2, TABLE.width / 2]])
    assert 0 < x < SIZE[0] and 0 < y < SIZE[1]


def test_straight_on_camera_is_a_pure_scale():
    s = 10.0
    corners = tuple((100 + s * x, 50 + s * y) for x, y in TABLE.corners)
    cal = Calibration(TABLE, corners, (2200, 1100))
    assert cal.to_table([[100 + s * 40, 50 + s * 25]]) == pytest.approx(np.array([[40.0, 25.0]]))
    assert cal.px_per_cm_at(96.5, 48.25) == pytest.approx(s)


def test_scaled_to_another_resolution_keeps_the_same_table_mapping(cal):
    half = cal.scaled_to((960, 540))
    assert half.corners_px == tuple((x / 2, y / 2) for x, y in CORNERS)
    assert half.to_table(half.corners_px) == pytest.approx(np.array(TABLE.corners), abs=1e-6)
    assert half.px_per_cm_at(50, 50) == pytest.approx(cal.px_per_cm_at(50, 50) / 2)


def test_warp_recovers_a_known_top_down_picture(cal):
    """Draw a pattern in table space, photograph it through the camera model, warp it back."""
    s, margin = 4.0, 0.0
    w, h = cal.warp_size(s, margin)
    top_down = np.zeros((h, w, 3), np.uint8)
    top_down[:] = (40, 120, 40)
    for cx, cy, col in [(30, 20, (0, 0, 255)), (150, 70, (255, 0, 0)), (96, 48, (255, 255, 255))]:
        cv2.rectangle(
            top_down, (int((cx - 8) * s), int((cy - 8) * s)), (int((cx + 8) * s), int((cy + 8) * s)), col, -1
        )
    S = np.diag([s, s, 1.0])
    camera = cv2.warpPerspective(top_down, cal.H_inv @ np.linalg.inv(S), SIZE)  # table -> camera
    back = cal.warp(camera, s, margin)
    inner = (slice(6, h - 6), slice(6, w - 6))  # skip a thin border where resampling bleeds
    err = np.abs(back[inner].astype(int) - top_down[inner].astype(int)).mean()
    assert err < 6, f"warped picture differs from the original by {err:.1f}/255 on average"
    assert tuple(back[int(20 * s), int(30 * s)]) == pytest.approx(
        (0, 0, 255), abs=30
    )  # the red square is where it should be


def test_warp_size_includes_the_margin(cal):
    assert cal.warp_size(8.0, 8.0) == (round((193 + 16) * 8), round((96.5 + 16) * 8))


# ---------- ordering the clicks ----------
def test_any_click_order_gives_the_same_corners():
    results = {order_corners(list(p)) for p in itertools.permutations(CORNERS)}
    assert results == {CORNERS}


def test_portrait_view_puts_the_long_side_on_the_x_axis():
    # the same table, camera turned 90 degrees: the long side runs top to bottom in the picture
    portrait = [(100, 100), (600, 120), (590, 1100), (110, 1080)]
    tl, tr, br, bl = order_corners(portrait)
    long_side = np.hypot(tr[0] - tl[0], tr[1] - tl[1])
    short_side = np.hypot(bl[0] - tl[0], bl[1] - tl[1])
    assert long_side > short_side


def test_rotate_picks_another_origin_and_stays_clockwise():
    base = order_corners(CORNERS)
    turned = order_corners(CORNERS, rotate=2)
    assert turned == base[2:] + base[:2]  # seen from the other end
    assert order_corners(CORNERS, rotate=4) == base


def test_duplicate_points_are_rejected():
    with pytest.raises(ValueError, match="four different points"):
        order_corners([(0, 0), (0, 0), (10, 10), (0, 10)])


# ---------- sanity checks on a calibration ----------
def test_good_calibration_has_no_problems(cal):
    assert cal.problems() == []


def test_bowtie_order_is_flagged(cal):
    bowtie = Calibration(TABLE, (CORNERS[0], CORNERS[2], CORNERS[1], CORNERS[3]), SIZE)
    assert any("convex" in p for p in bowtie.problems())


def test_tiny_table_in_the_picture_is_flagged():
    small = tuple((x / 5, y / 5) for x, y in CORNERS)
    assert any("less than 15%" in p for p in Calibration(TABLE, small, SIZE).problems())


def test_wrong_table_size_is_flagged_by_aspect_ratio():
    square = ((400, 100), (1000, 100), (1000, 700), (400, 700))
    problems = Calibration(TABLE, square, SIZE).problems()
    assert any("table is" in p and ":1" in p for p in problems)


def test_strong_tilt_is_flagged():
    tilted = ((600, 100), (1300, 100), (1900, 900), (20, 900))
    assert any("tilted" in p for p in Calibration(TABLE, tilted, SIZE).problems())


def test_far_off_picture_is_flagged():
    off = ((-500, 100), (1500, 100), (1500, 800), (-500, 800))
    assert any("far outside" in p for p in Calibration(TABLE, off, SIZE).problems())


def test_needs_exactly_four_corners():
    with pytest.raises(ValueError, match="four corners"):
        Calibration(TABLE, CORNERS[:3], SIZE)


# ---------- saving ----------
def test_json_round_trip(cal, tmp_path):
    path = tmp_path / "sub" / "cal.json"
    cal.save(path)
    again = Calibration.load(path)
    assert again.corners_px == cal.corners_px and again.image_size == cal.image_size
    assert (again.table.length, again.table.width) == (TABLE.length, TABLE.width)
    assert again.H == pytest.approx(cal.H)
    assert not list(path.parent.glob("*.tmp")), "the temp file is cleaned up"


def test_unknown_schema_version_is_refused(cal):
    d = cal.to_dict() | {"version": 99}
    with pytest.raises(ValueError, match="version"):
        Calibration.from_dict(d)


def test_store_keeps_one_calibration_per_table(cal, tmp_path):
    store = TableStore(tmp_path)
    assert store.load_calibration("T1") is None
    store.save_calibration("t1", cal)  # ids are case-insensitive
    assert store.load_calibration("T1").corners_px == cal.corners_px
    assert store.load_calibration("T2") is None
    assert json.loads((tmp_path / "calibration" / "T1.json").read_text())["version"] == 1


@pytest.mark.parametrize("bad", ["", "../etc", "T1/x", "a b", "x" * 17, "T1;rm"])
def test_table_ids_cannot_escape_the_data_directory(bad):
    with pytest.raises(ValueError, match="bad table id"):
        normalise_table_id(bad)


# ---------- cushion-edge check ----------
def _camera_view_with_dark_cushion_edges(cal: Calibration) -> np.ndarray:
    """A table photographed through `cal`: green cloth, with a thin dark line right on each cushion edge."""
    s, margin = 8.0, 6.0
    w, h = cal.warp_size(s, margin)
    top_down = np.full((h, w, 3), (30, 110, 30), np.uint8)
    p = lambda x, y: (round((x + margin) * s), round((y + margin) * s))  # noqa: E731
    t = cal.table
    cv2.rectangle(top_down, p(0, 0), p(t.length, t.width), (5, 20, 5), 3)
    S = np.diag([s, s, 1.0]) @ np.array([[1, 0, margin], [0, 1, margin], [0, 0, 1.0]])
    return cv2.warpPerspective(
        top_down, cal.H_inv @ np.linalg.inv(S), cal.image_size, borderValue=(60, 60, 60)
    )


def test_cushion_edges_line_up_for_a_correct_calibration(cal):
    offsets = cushion_edge_offsets(cal, _camera_view_with_dark_cushion_edges(cal))
    assert set(offsets) == {"top", "right", "bottom", "left"}
    assert all(abs(v) <= 0.4 for v in offsets.values()), offsets


def test_cushion_edges_reveal_a_misplaced_corner(cal):
    photo = _camera_view_with_dark_cushion_edges(cal)
    moved = list(CORNERS)
    moved[2] = (CORNERS[2][0] + 50, CORNERS[2][1] + 40)  # bottom-right corner 50 px too far out
    offsets = cushion_edge_offsets(Calibration(TABLE, tuple(moved), SIZE), photo)
    assert offsets["bottom"] > 1.5 or offsets["right"] > 1.5, offsets
