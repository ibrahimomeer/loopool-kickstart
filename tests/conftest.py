from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from loopool.config import DEMO_VIDEO


@pytest.fixture
def demo_video() -> Path:
    """The recorded demo video. Replay tests skip (not fail) when it is not on this machine."""
    if not DEMO_VIDEO.is_file():
        pytest.skip(
            f"demo video not found at {DEMO_VIDEO} (test videos are not committed, see test_videos/README.md)"
        )
    return DEMO_VIDEO


def write_synthetic_video(
    path: Path, *, frames: int = 30, fps: float = 30.0, size: tuple[int, int] = (64, 48)
) -> Path:
    """A tiny video whose frame i has brightness 8*i, so tests can tell frames apart. Lossless-ish codec."""
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened(), "OpenCV could not open a VideoWriter in this environment"
    for i in range(frames):
        writer.write(np.full((h, w, 3), min(255, 8 * i), np.uint8))
    writer.release()
    return path


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    return write_synthetic_video(tmp_path / "synthetic.avi")
