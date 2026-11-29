"""Where a camera worker's detections come from.

A feed yields `FeedItem`s: a time, the detections in that frame and, when asked, the picture itself (for the snapshot
the screens show after a shot). Two kinds:

  VideoFeed    reads a recording and detects balls in every frame (the real path: slow, about 40 ms a frame)
  CachedFeed   replays detections already made (`python -m loopool.vision.detections`): fast, for tests and demos
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..vision.calibration import Calibration
from ..vision.detections import FrameDetections
from ..vision.detector import BallDetector, Detection
from ..vision.source import VideoFileSource, read_frame_at


@dataclass
class FeedItem:
    t: float
    detections: list[Detection]
    image: Callable[[], np.ndarray | None]  # the picture of this frame (may read it from disk when called)


class Feed:
    """What a worker iterates. `close()` releases the source."""

    def __iter__(self) -> Iterator[FeedItem]:
        raise NotImplementedError

    def picture_at(self, t: float) -> np.ndarray | None:
        """The picture at (about) video time `t`, for a snapshot; None if there is none to show."""
        return None

    def close(self) -> None:
        pass


class CachedFeed(Feed):
    def __init__(self, frames: list[FrameDetections], video: str | Path | None = None):
        self.frames, self.video = frames, Path(video) if video else None

    def __iter__(self) -> Iterator[FeedItem]:
        for f in self.frames:
            yield FeedItem(f.t, f.detections, lambda t=f.t: self.picture_at(t))

    def picture_at(self, t: float) -> np.ndarray | None:
        if self.video is None or not self.video.is_file():
            return None
        try:
            return read_frame_at(self.video, t).image
        except ValueError:
            return None


class VideoFeed(Feed):
    def __init__(self, path: str | Path, calibration: Calibration, detector: BallDetector, *, step: int = 1):
        self.path, self.cal, self.detector = Path(path), calibration, detector
        self.source = VideoFileSource(path, step=step)
        self._last: tuple[float, np.ndarray] | None = None

    def __iter__(self) -> Iterator[FeedItem]:
        for frame in self.source.frames():
            self._last = (frame.t, frame.image)
            yield FeedItem(frame.t, self.detector.detect(frame.image, self.cal), lambda img=frame.image: img)

    def picture_at(self, t: float) -> np.ndarray | None:
        if self._last is not None and abs(self._last[0] - t) < 0.05:
            return self._last[1]
        try:
            return read_frame_at(self.path, t).image
        except ValueError:
            return None

    def close(self) -> None:
        self.source.close()
