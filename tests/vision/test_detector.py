from __future__ import annotations

import cv2
import numpy as np
import pytest

from loopool.vision.detector import (
    ClassicalDetector,
    Detection,
    YoloDetector,
    _label_from_name,
    make_detector,
)

from ..synth import CAL, FELT_BLUE, FELT_GREEN, blank, draw_ball, hsv

det = ClassicalDetector()


def detect(img, **kw):
    return ClassicalDetector(**kw).detect(img, CAL)


def closest(dets, x, y):
    return min(dets, key=lambda d: np.hypot(d.x_cm - x, d.y_cm - y))


def test_empty_table_has_no_balls():
    assert detect(blank()) == []


def test_balls_are_found_where_they_are_in_table_cm():
    img = blank()
    spots = [(30, 20, "yellow"), (100, 50, "red"), (160, 80, "green"), (60, 70, "purple"), (150, 15, "blue")]
    for x, y, c in spots:
        draw_ball(img, x, y, c)
    dets = detect(img)
    assert len(dets) == len(spots)
    for x, y, c in spots:
        d = closest(dets, x, y)
        assert np.hypot(d.x_cm - x, d.y_cm - y) < 0.4, (
            f"{c} ball is {np.hypot(d.x_cm - x, d.y_cm - y):.2f} cm off"
        )
        assert d.kind == "ball" and d.source == "blob" and d.conf >= 0.7
        assert d.label is not None and d.label.colour == c


def test_pixel_and_cm_positions_agree():
    img = blank()
    draw_ball(img, 90, 40, "orange")
    (d,) = detect(img)
    ((cx, cy),) = CAL.to_table([[d.x_px, d.y_px]])
    assert (cx, cy) == pytest.approx((d.x_cm, d.y_cm))
    assert d.radius_px == pytest.approx(CAL.px_per_cm_at(90, 40) * CAL.table.ball_radius, rel=0.12)


def test_any_felt_colour_works():
    img = blank(FELT_GREEN)
    draw_ball(img, 80, 40, "yellow")
    draw_ball(img, 120, 60, "red")
    assert len(detect(img)) == 2


def test_a_ball_touching_the_cushion_keeps_its_centre():
    img = blank()
    x, y = 3.2, 48.0  # centre 3.2 cm from the left cushion: the ball (radius 2.86) just touches it
    draw_ball(img, x, y, "red")
    (d,) = detect(img)
    assert np.hypot(d.x_cm - x, d.y_cm - y) < 0.7


def test_two_touching_balls_are_separated():
    img = blank()
    gap = CAL.table.ball_diameter  # exactly touching
    draw_ball(img, 90, 50, "red")
    draw_ball(img, 90 + gap, 50, "blue")
    dets = detect(img)
    assert len(dets) == 2
    xs = sorted(d.x_cm for d in dets)
    assert xs[0] == pytest.approx(90, abs=1.0) and xs[1] == pytest.approx(90 + gap, abs=1.0)


def test_a_standard_rack_is_resolved_into_fifteen_balls():
    from loopool.vision.rack import template_sites

    img = blank()
    r_cm = CAL.table.ball_radius
    apex = np.array([150.0, 48.25])
    sites = template_sites("triangle15", r_cm) + apex
    cols = list(("yellow", "blue", "red", "purple", "orange", "green", "maroon"))
    for i, (x, y) in enumerate(sites):
        draw_ball(img, float(x), float(y), cols[i % 7], stripe=i % 2 == 1)
    dets = detect(img)
    racked = [d for d in dets if d.source == "rack"]
    assert len(racked) == 15 and len(dets) == 15
    for sx, sy in sites:
        assert np.hypot(closest(dets, sx, sy).x_cm - sx, closest(dets, sx, sy).y_cm - sy) < 1.2


def test_a_hand_or_arm_is_an_occluder_not_balls():
    img = blank()
    (c1,), (c2,) = CAL.to_image([[120, 30]]), CAL.to_image([[190, 70]])
    cv2.line(
        img, (round(c1[0]), round(c1[1])), (round(c2[0]), round(c2[1])), (150, 170, 220), 150
    )  # a thick forearm
    draw_ball(img, 40, 50, "yellow")
    dets = detect(img)
    assert [d.kind for d in dets].count("ball") == 1
    occ = [d for d in dets if d.kind == "occluder"]
    assert len(occ) == 1 and occ[0].count >= 8 and occ[0].label is None


def test_a_motion_smeared_ball_is_one_ball():
    img = blank()
    (a,), (b,) = CAL.to_image([[100, 50]]), CAL.to_image([[110, 50]])
    r = round(CAL.px_per_cm_at(105, 50) * CAL.table.ball_radius)
    cv2.line(img, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])), hsv(2, 230, 225), 2 * r)
    cv2.circle(img, (round(a[0]), round(a[1])), r, hsv(2, 230, 225), -1)
    cv2.circle(img, (round(b[0]), round(b[1])), r, hsv(2, 230, 225), -1)
    dets = detect(img)
    assert len(dets) == 1 and dets[0].source in ("smear", "blob")


def test_the_pocket_cup_is_not_a_ball():
    img = blank()
    (c,) = CAL.to_image([[0.0, 0.0]])  # the top-left corner pocket
    cv2.circle(img, (round(c[0]) - 5, round(c[1]) - 5), 60, (15, 15, 15), -1)  # a big black hole
    draw_ball(img, 90, 50, "yellow")
    assert [round(d.x_cm) for d in detect(img)] == [90]


def test_cushion_cloth_the_same_colour_as_the_felt_is_not_a_ball():
    img = blank()
    (a,), (b,) = CAL.to_image([[192.0, 20.0]]), CAL.to_image([[192.0, 70.0]])
    cv2.line(
        img, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])), hsv(105, 255, 255), 14
    )  # lighter cushion strip
    assert detect(img) == []


def test_the_black_eight_next_to_a_pocket_is_still_found():
    img = blank()
    (c,) = CAL.to_image([[96.5, 96.5]])  # the bottom-middle pocket
    cv2.circle(img, (round(c[0]), round(c[1]) + 40), 50, (12, 12, 12), -1)  # the cup, darker than any ball
    draw_ball(img, 98.0, 93.0, "black")
    dets = detect(img)
    assert len(dets) == 1 and dets[0].label.kind == "eight"


def test_a_ball_off_the_cloth_is_ignored():
    img = blank()
    cv2.circle(img, (60, 500), 22, (80, 220, 240), -1)  # a ball on the wooden rail, outside the table corners
    assert detect(img) == []


def test_classification_can_be_switched_off():
    img = blank()
    draw_ball(img, 100, 50, "yellow")
    (d,) = ClassicalDetector(classify=False).detect(img, CAL)
    assert d.label is None


def test_works_on_a_smaller_frame_with_the_same_calibration():
    img = cv2.resize(blank(), (960, 540), interpolation=cv2.INTER_AREA)
    big = blank()
    draw_ball(big, 100, 50, "red")
    img = cv2.resize(big, (960, 540), interpolation=cv2.INTER_AREA)
    (d,) = detect(img)  # detect() scales the calibration to the frame size
    assert np.hypot(d.x_cm - 100, d.y_cm - 50) < 0.8


# ---------- the YOLO wrapper, with a stand-in model (no weights, no download) ----------
class _Boxes:
    def __init__(self, rows):
        import torch

        self.xyxy = torch.tensor([r[:4] for r in rows], dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor([r[4] for r in rows], dtype=torch.float32)
        self.cls = torch.tensor([r[5] for r in rows], dtype=torch.float32)


class _FakeYolo:
    def __init__(self, rows, names):
        self.rows, self.names, self.seen = rows, names, []

    def predict(self, src, **kw):
        self.seen.append(src.shape)

        class R:
            pass

        r = R()
        r.names, r.boxes = self.names, _Boxes(self.rows)
        return [r]


def _yolo(monkeypatch, rows, names, **kw):
    import ultralytics

    fake = _FakeYolo(rows, names)
    monkeypatch.setattr(ultralytics, "YOLO", lambda path: fake)
    return YoloDetector("whatever.pt", trust_weights=True, **kw), fake


def test_yolo_boxes_in_the_camera_frame_become_table_cm(monkeypatch):
    img = blank()
    draw_ball(img, 100, 50, "red")
    ((cx, cy),) = CAL.to_image([[100, 50]])
    r = CAL.px_per_cm_at(100, 50) * CAL.table.ball_radius
    d, fake = _yolo(monkeypatch, [(cx - r, cy - r, cx + r, cy + r, 0.9, 0)], {0: "ball"}, topdown=False)
    (got,) = d.detect(img, CAL)
    assert (got.x_cm, got.y_cm) == pytest.approx((100, 50), abs=0.05)
    assert got.source == "yolo" and got.conf == pytest.approx(0.9) and got.label.colour == "red"
    assert fake.seen[0] == img.shape


def test_yolo_on_the_topdown_view_maps_back_to_the_same_place(monkeypatch):
    img = blank()
    draw_ball(img, 100, 50, "red")
    s, m = 8.0, 6.0
    cx, cy, r = (100 + m) * s, (50 + m) * s, CAL.table.ball_radius * s
    d, fake = _yolo(monkeypatch, [(cx - r, cy - r, cx + r, cy + r, 0.8, 0)], {0: "ball"}, topdown=True)
    (got,) = d.detect(img, CAL)
    assert (got.x_cm, got.y_cm) == pytest.approx((100, 50), abs=0.05)
    ((px, py),) = CAL.to_image([[100, 50]])
    assert (got.x_px, got.y_px) == pytest.approx((px, py), abs=0.5)
    assert fake.seen[0][:2] == CAL.warp_size(s, m)[::-1]


def test_yolo_detections_outside_the_cloth_are_dropped(monkeypatch):
    img = blank()
    ((cx, cy),) = CAL.to_image([[96.5, -6.0]])  # a pocket cup: outside the surface
    d, _ = _yolo(monkeypatch, [(cx - 30, cy - 30, cx + 30, cy + 30, 0.9, 0)], {0: "ball"}, topdown=False)
    assert d.detect(img, CAL) == []


def test_yolo_class_names_become_labels(monkeypatch):
    img = blank()
    ((cx, cy),) = CAL.to_image([[100, 50]])
    row = (cx - 20, cy - 20, cx + 20, cy + 20, 0.9, 0)
    for name, kind, number in (
        ("cue", "cue", None),
        ("8", "eight", 8),
        ("12", "stripe", 12),
        ("3", "solid", 3),
    ):
        d, _ = _yolo(monkeypatch, [row], {0: name}, topdown=False)
        (got,) = d.detect(img, CAL)
        assert (got.label.kind, got.label.number) == (kind, number), name


def test_label_from_name():
    assert _label_from_name("ball") is None
    assert _label_from_name("Cue_Ball").kind == "cue"
    assert _label_from_name("15").number == 15 and _label_from_name("15").kind == "stripe"
    assert _label_from_name("16") is None
    assert _label_from_name("solid").kind == "solid"


def test_make_detector():
    assert isinstance(make_detector("classical", ball_set="pink"), ClassicalDetector)
    with pytest.raises(ValueError, match="unknown detector"):
        make_detector("magic")


def test_detection_is_a_plain_value():
    d = Detection(1, 2, 3, 4, 5, 0.5)
    assert d.kind == "ball" and d.label is None and d.count == 1
    assert FELT_BLUE


def test_yolo_refuses_weights_whose_pickle_runs_code(tmp_path, monkeypatch):
    import pickle
    import zipfile

    class Evil:
        def __reduce__(self):
            import os

            return (os.system, ("echo pwned",))

    bad = tmp_path / "bad.pt"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("a/data.pkl", pickle.dumps(Evil(), protocol=2))
    import ultralytics

    loaded = []
    monkeypatch.setattr(ultralytics, "YOLO", lambda path: loaded.append(path))
    with pytest.raises(ValueError, match="refusing to load"):
        YoloDetector(bad)
    assert loaded == [], "the weights must not reach the loader"


def test_yolo_scans_even_a_missing_file_before_loading(tmp_path):
    with pytest.raises(FileNotFoundError):
        YoloDetector(tmp_path / "nope.pt")
