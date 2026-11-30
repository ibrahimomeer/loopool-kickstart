"""Frame sources: where the pipeline gets its pictures.

Every pipeline stage works from `Frame.t` (seconds since the start of the stream), never from the wall
clock. That makes a replay of a recorded video behave exactly like the live camera, and tests deterministic.

Phase 0 has the file source. A live device / RTSP source plugs into the same `FrameSource` protocol later.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int  # as declared by the container; the decoded count can differ by a frame or two

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


@dataclass(frozen=True)
class Frame:
    index: int  # 0-based position in the source stream
    t: float  # seconds since the start of the stream
    image: np.ndarray  # BGR, uint8, shape (height, width, 3)


class FrameSource(Protocol):
    @property
    def info(self) -> VideoInfo: ...

    def frames(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class SourceSpec:
    """Where a table's pictures come from. Phase 1 has only recorded files; device / RTSP arrive in Phase 9."""

    kind: str  # "file"
    path: str = ""

    def __post_init__(self) -> None:
        if self.kind != "file":
            raise ValueError(f"unsupported source kind {self.kind!r} (only 'file' for now)")
        if not self.path:
            raise ValueError("a file source needs a path")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "path": self.path}

    @classmethod
    def from_dict(cls, d: dict) -> SourceSpec:
        return cls(kind=str(d.get("kind", "")), path=str(d.get("path", "")))


def open_source(spec: SourceSpec, **kw) -> VideoFileSource:
    return VideoFileSource(spec.path, **kw)


def read_frame_at(path: str | Path, t_s: float) -> Frame:
    """One frame of a recording at (about) `t_s` seconds. Raises ValueError if the time is past the end."""
    with VideoFileSource(path, start_s=max(0.0, t_s)) as src:
        for frame in src.frames():
            return frame
    raise ValueError(f"no frame at t={t_s:.2f}s (the video is shorter than that)")


class VideoFileSource:
    """Reads a video file frame by frame.

    Timestamps are `index / fps`, which is exact for constant-frame-rate video (the demo footage and
    every camera stream we target). `step=N` keeps every Nth frame but leaves `index` and `t` true to
    the original stream; skipped frames are only grabbed, not decoded to an image, which saves time.
    """

    def __init__(self, path: str | Path, *, step: int = 1, start_s: float = 0.0, end_s: float | None = None):
        if step < 1:
            raise ValueError("step must be >= 1")
        self._path = Path(path)
        if not self._path.is_file():
            raise FileNotFoundError(f"video not found: {self._path}")
        self._cap = cv2.VideoCapture(str(self._path))
        if not self._cap.isOpened():
            raise ValueError(f"OpenCV could not open the video: {self._path}")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 0.0
        if fps <= 0:
            self._cap.release()
            raise ValueError(f"video reports no frame rate: {self._path}")
        self._info = VideoInfo(
            path=str(self._path),
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=fps,
            frame_count=int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        self._step = step
        self._start = max(0, round(start_s * fps))
        self._end = None if end_s is None else round(end_s * fps)

    @property
    def info(self) -> VideoInfo:
        return self._info

    def frames(self) -> Iterator[Frame]:
        cap, fps = self._cap, self._info.fps
        if self._start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self._start)
        index = self._start
        while self._end is None or index < self._end:
            if not cap.grab():
                return
            if (index - self._start) % self._step == 0:
                ok, image = cap.retrieve()
                if not ok:
                    return
                yield Frame(index=index, t=index / fps, image=image)
            index += 1

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoFileSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
