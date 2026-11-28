from __future__ import annotations

import json

import pytest

from loopool.vision.detector import Detection
from loopool.vision.evaluate import evaluate, main, score_frame, summarise

from ..conftest import write_synthetic_video  # noqa: F401


def det(x, y, kind="ball", label=None):
    return Detection(0, 0, 0, x, y, 0.9, kind, 1, label)


def test_perfect_match():
    s = score_frame([det(10, 10), det(50, 20)], [{"x_cm": 10.2, "y_cm": 10}, {"x_cm": 50, "y_cm": 20.3}], 0)
    assert (s.tp, s.fp, s.fn) == (2, 0, 0) and s.recall == 1 and s.precision == 1
    assert s.errors_cm == pytest.approx([0.2, 0.3])


def test_misses_and_phantoms():
    s = score_frame([det(10, 10), det(90, 90)], [{"x_cm": 10, "y_cm": 10}, {"x_cm": 50, "y_cm": 20}], 0)
    assert (s.tp, s.fp, s.fn) == (1, 1, 1)
    assert s.recall == 0.5 and s.precision == 0.5


def test_one_detection_cannot_match_two_balls():
    s = score_frame([det(10, 10)], [{"x_cm": 10, "y_cm": 10}, {"x_cm": 11, "y_cm": 10}], 0)
    assert (s.tp, s.fn) == (1, 1)


def test_the_tolerance_decides_what_counts():
    truth = [{"x_cm": 10, "y_cm": 10}]
    assert score_frame([det(13, 10)], truth, 0, tol_cm=2.0).tp == 0
    assert score_frame([det(13, 10)], truth, 0, tol_cm=4.0).tp == 1


def test_occluders_are_not_balls():
    s = score_frame([det(10, 10), det(30, 30, kind="occluder")], [{"x_cm": 10, "y_cm": 10}], 0)
    assert s.detected == 1 and s.fp == 0


def test_empty_cases():
    assert score_frame([], [], 0).recall == 1.0 and score_frame([], [], 0).precision == 1.0
    assert score_frame([det(1, 1)], [], 0).fp == 1
    assert score_frame([], [{"x_cm": 1, "y_cm": 1}], 0).fn == 1


def test_kind_accuracy_uses_the_truth_kind():
    from loopool.vision.ballid import BallLabel

    right = BallLabel("stripe", 9, "yellow", 0.8, 0.3, 0.0)
    wrong = BallLabel("cue", None, "white", 0.8, 0.9, 0.0)
    truth = [
        {"x_cm": 10, "y_cm": 10, "kind": "stripe"},
        {"x_cm": 50, "y_cm": 20, "kind": "stripe"},
        {"x_cm": 80, "y_cm": 20},
    ]
    s = score_frame([det(10, 10, label=right), det(50, 20, label=wrong), det(80, 20)], truth, 0)
    assert (s.kind_right, s.kind_total) == (1, 2)
    assert summarise([s])["kind_accuracy"] == 0.5


def test_summary_pools_frames():
    a = score_frame([det(10, 10)], [{"x_cm": 10, "y_cm": 10}], 0)
    b = score_frame([], [{"x_cm": 10, "y_cm": 10}, {"x_cm": 30, "y_cm": 10}], 1)
    s = summarise([a, b])
    assert s["truth_balls"] == 3 and s["recall"] == pytest.approx(1 / 3) and s["precision"] == 1.0
    assert s["kind_accuracy"] is None


def test_evaluate_runs_a_detector_over_the_truth_frames(synthetic_video):
    class Fixed:
        def detect(self, image, cal):
            return [det(10, 10)]

    truth = {
        "frames": [
            {"t": 0.0, "balls": [{"x_cm": 10, "y_cm": 10}]},
            {"t": 0.5, "balls": [{"x_cm": 10, "y_cm": 10}]},
        ]
    }
    from ..synth import CAL

    scores = evaluate(Fixed(), synthetic_video, CAL, truth)
    assert [s.tp for s in scores] == [1, 1]


def test_cli_reports_missing_files(tmp_path, capsys):
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"frames": []}))
    assert main([str(tmp_path / "no.mp4"), "--calibration", str(tmp_path / "c.json"), "--truth", str(t)]) == 2
