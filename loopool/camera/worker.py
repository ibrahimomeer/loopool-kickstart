"""One camera worker per table, and the registry that starts and stops them.

A worker runs a feed through the whole pipeline (tracker, shot segmenter) on a thread of its own and hands every
finished shot to `apply_shot_record`. It reports itself (running, finished, stopped, failed) so the API can show the
"Watching / Paused" state, and the table counts as refereed while its worker is alive.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from ..api.runtime import Runtime
from ..vision.calibration import Calibration
from ..vision.shots import ShotPipeline
from ..vision.tracker import GatedTracker
from .apply import apply_shot_record
from .feeds import Feed

log = logging.getLogger("loopool.camera")


class TableCamera:
    def __init__(
        self,
        table_id: str,
        rt: Runtime,
        feed: Feed,
        cal: Calibration,
        *,
        game_type: str = "8-ball",
        speed: float | None = None,
    ):
        self.table_id, self.rt, self.feed, self.cal = table_id, rt, feed, cal
        self.game_type, self.speed = (
            game_type,
            speed,
        )  # speed: 1.0 = as fast as the video plays; None = flat out
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"camera-{table_id}", daemon=True)
        self.state = "idle"
        self.t = 0.0
        self.shots = 0
        self.error: str | None = None

    # ------------------------------------------------------------------ control
    def start(self) -> TableCamera:
        self.state = "running"
        self._thread.start()
        self.rt.hub.publish()  # the table is now watched
        return self

    def stop(self, wait: float = 5.0) -> None:
        self._stop.set()
        self._thread.join(wait)

    def join(self, timeout: float | None = None) -> bool:
        self._thread.join(timeout)
        return not self._thread.is_alive()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def status(self) -> dict[str, Any]:
        return {
            "table": self.table_id,
            "state": self.state,
            "videoTime": round(self.t, 2),
            "shots": self.shots,
            "error": self.error,
        }

    # ------------------------------------------------------------------ the loop
    def _run(self) -> None:
        wall0 = time.monotonic()
        t0: float | None = None
        try:
            pipe = ShotPipeline(
                GatedTracker(self.cal.table, game_type=self.game_type, ball_set=self.rt.settings.ball_set)
            )
            for item in self.feed:
                if self._stop.is_set():
                    self.state = "stopped"
                    break
                t0 = item.t if t0 is None else t0
                self.t = item.t
                _, done = pipe.update(item.t, item.detections)
                for rec in done:
                    self._deliver(rec)
                if self.speed:
                    ahead = (item.t - t0) / self.speed - (time.monotonic() - wall0)
                    if ahead > 0:
                        self._stop.wait(ahead)
            else:
                for rec in pipe.flush():
                    self._deliver(rec)
                self.state = "finished"
        except Exception as e:  # a camera must never take the server down
            log.exception("camera %s failed", self.table_id)
            self.state, self.error = "failed", f"{type(e).__name__}: {e}"
        finally:
            self.feed.close()
            self.rt.hub.publish()  # the table is no longer watched

    def _deliver(self, rec: Any) -> None:
        self.shots += 1
        try:
            apply_shot_record(self.rt, self.table_id, rec, self.cal, self.feed.picture_at(rec.settled_t))
        except Exception:
            log.exception("could not apply a shot on %s", self.table_id)


class CameraRegistry:
    """The cameras running now, one per table."""

    def __init__(self, rt: Runtime):
        self.rt = rt
        self._cams: dict[str, TableCamera] = {}
        self._lock = threading.Lock()

    def start(
        self, table_id: str, feed: Feed, cal: Calibration, *, speed: float | None = None
    ) -> TableCamera:
        with self._lock:
            old = self._cams.get(table_id)
            if old and old.alive:
                raise RuntimeError(f"the camera on {table_id} is already running")
            venue = self.rt.store.read()
            table = venue.table(table_id)
            if table is None:
                raise KeyError(table_id)
            cam = TableCamera(table_id, self.rt, feed, cal, game_type=table.game_type, speed=speed)
            self._cams[table_id] = cam
        return cam.start()

    def stop(self, table_id: str) -> bool:
        cam = self._cams.get(table_id)
        if cam is None or not cam.alive:
            return False
        cam.stop()
        return True

    def running_tables(self) -> set[str]:
        return {tid for tid, cam in list(self._cams.items()) if cam.alive}

    def status(self, table_id: str) -> dict[str, Any]:
        cam = self._cams.get(table_id)
        return (
            cam.status()
            if cam
            else {"table": table_id, "state": "off", "videoTime": 0, "shots": 0, "error": None}
        )

    def stop_all(self) -> None:
        for tid in list(self._cams):
            self.stop(tid)
