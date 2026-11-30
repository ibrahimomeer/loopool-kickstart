from __future__ import annotations

import pytest

from loopool.vision.replay import run
from loopool.vision.source import VideoFileSource


def test_info(synthetic_video):
    with VideoFileSource(synthetic_video) as src:
        assert (src.info.width, src.info.height) == (64, 48)
        assert src.info.fps == pytest.approx(30.0)
        assert src.info.frame_count == 30
        assert src.info.duration_s == pytest.approx(1.0)


def test_frames_are_timestamped_from_the_stream_not_the_clock(synthetic_video):
    with VideoFileSource(synthetic_video) as src:
        frames = list(src.frames())
    assert [f.index for f in frames] == list(range(30))
    assert [f.t for f in frames] == pytest.approx([i / 30 for i in range(30)])
    assert frames[0].image.shape == (48, 64, 3)
    # frame i is brighter than frame i-1 (MJPG is lossy, so compare ordering rather than exact values)
    means = [float(f.image.mean()) for f in frames]
    assert means == sorted(means)


def test_step_keeps_true_indices_and_times(synthetic_video):
    with VideoFileSource(synthetic_video, step=5) as src:
        frames = list(src.frames())
    assert [f.index for f in frames] == [0, 5, 10, 15, 20, 25]
    assert frames[-1].t == pytest.approx(25 / 30)


def test_start_and_end_window(synthetic_video):
    with VideoFileSource(synthetic_video, start_s=0.5, end_s=0.8) as src:
        frames = list(src.frames())
    assert [f.index for f in frames] == list(range(15, 24))
    assert frames[0].t == pytest.approx(0.5)


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="video not found"):
        VideoFileSource(tmp_path / "nope.mp4")


def test_not_a_video_is_a_clear_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(ValueError):
        VideoFileSource(bad)


def test_step_must_be_positive(synthetic_video):
    with pytest.raises(ValueError):
        VideoFileSource(synthetic_video, step=0)


def test_replay_report(synthetic_video):
    report = run(synthetic_video)
    assert report.frames_read == 30
    assert report.monotonic
    assert report.first_t == 0.0
    assert report.last_t == pytest.approx(29 / 30)
    assert report.to_dict()["info"]["duration_s"] == pytest.approx(1.0)
