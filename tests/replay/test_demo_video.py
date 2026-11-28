"""Replay tests on the demo video: the first test of every phase. Later phases add their assertions here."""

from __future__ import annotations

import pytest

from loopool.vision.replay import run
from loopool.vision.source import VideoFileSource

pytestmark = pytest.mark.replay


def test_demo_video_stream_properties(demo_video):
    with VideoFileSource(demo_video) as src:
        info = src.info
    assert (info.width, info.height) == (1920, 1080)
    assert info.fps == pytest.approx(59.94, abs=0.05)
    assert info.duration_s == pytest.approx(203.6, abs=1.0)


def test_demo_video_decodes_end_to_end_with_stream_time(demo_video):
    """Every frame decodes, in order, with timestamps that run the full length of the clip."""
    report = run(demo_video)
    assert report.monotonic
    assert report.frames_read == pytest.approx(report.info.frame_count, abs=5)
    assert report.first_t == 0.0
    assert report.last_t == pytest.approx(report.info.duration_s, abs=0.2)
