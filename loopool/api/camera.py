"""Starting and stopping a table's camera.

GET  /api/tables/{id}/camera          what the camera is doing (off, running, finished, stopped, failed)
POST /api/tables/{id}/camera          {"action": "start" | "stop", "speed": 1.0, "step": 1, "detections": "<cache file>"}

Starting uses the table's saved calibration and picture source (set on the calibration page). A recorded file is the only
source for now (live cameras come in Phase 9). `speed` 1.0 plays the recording as fast as it was shot; leave it out to
go flat out. `detections` replays a cache made with `python -m loopool.vision.detections` instead of detecting again.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from ..camera.feeds import CachedFeed, VideoFeed
from ..camera.worker import CameraRegistry
from ..vision.detections import load_detections
from ..vision.detector import make_detector
from ..vision.store import TableStore, normalise_table_id
from .deps import resolve_video_path
from .runtime import Runtime

router = APIRouter(prefix="/api")


class CameraBody(BaseModel):
    action: str = Field(pattern="^(start|stop)$")
    speed: float | None = Field(default=None, gt=0, le=60)
    step: int = Field(default=1, ge=1, le=10)
    detections: str | None = None


def _rt(request: Request) -> Runtime:
    return request.app.state.runtime


def _registry(rt: Runtime) -> CameraRegistry:
    if rt.cameras is None:
        rt.cameras = CameraRegistry(rt)
    return rt.cameras


def _table(table_id: str) -> str:
    try:
        return normalise_table_id(table_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None


@router.get("/tables/{table_id}/camera")
def camera_status(request: Request, table_id: str) -> dict[str, Any]:
    return _registry(_rt(request)).status(_table(table_id))


@router.post("/tables/{table_id}/camera")
async def camera_control(request: Request, table_id: str, body: CameraBody) -> dict[str, Any]:
    rt, tid = _rt(request), _table(table_id)
    if not rt.staff_allowed(request.headers.get("x-staff-pin")):
        raise HTTPException(status_code=401, detail="Staff PIN required")
    reg = _registry(rt)
    if body.action == "stop":
        reg.stop(tid)
        return reg.status(tid)
    return await run_in_threadpool(_start, rt, reg, tid, body)


def _start(rt: Runtime, reg: CameraRegistry, tid: str, body: CameraBody) -> dict[str, Any]:
    store = TableStore(rt.settings.data_path)
    cal, source = store.load_calibration(tid), store.load_source(tid)
    if cal is None:
        raise HTTPException(status_code=409, detail=f"{tid} has no calibration yet: open /calibrate first")
    if source is None:
        raise HTTPException(status_code=409, detail=f"{tid} has no picture source yet")
    path = resolve_video_path(rt.settings, source.path)
    try:
        if body.detections:
            frames, _ = load_detections(resolve_video_path(rt.settings, body.detections))
            feed = CachedFeed(frames, video=path)
        else:
            feed = VideoFeed(
                path, cal, make_detector(rt.settings.detector, ball_set=rt.settings.ball_set), step=body.step
            )
        reg.start(tid, feed, cal, speed=body.speed)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no table {tid}") from None
    except (ValueError, FileNotFoundError, OSError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from None
    return reg.status(tid)
