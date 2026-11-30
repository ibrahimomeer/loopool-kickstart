"""Calibration and camera-source routes (Phase 1).

GET  /api/table-sizes
GET  /api/tables/{id}/source            PUT /api/tables/{id}/source
GET  /api/tables/{id}/calibration       PUT /api/tables/{id}/calibration
GET  /api/tables/{id}/calibration/frame.jpg?t=12.5
POST /api/tables/{id}/calibration/preview  -> JPEG of the top-down view for corners that are not saved yet
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field

from ..config import REPO_ROOT, Settings, get_settings
from ..vision.calibration import Calibration, order_corners
from ..vision.debug_view import TopDownView
from ..vision.geometry import TABLE_PRESETS, TableSpec
from ..vision.source import SourceSpec, VideoFileSource, read_frame_at
from ..vision.store import TableStore, normalise_table_id
from .deps import get_store, require_staff, resolve_video_path

router = APIRouter(prefix="/api")


class TableDims(BaseModel):
    length_cm: float = Field(gt=0)
    width_cm: float = Field(gt=0)


class CalibrationBody(BaseModel):
    corners: list[tuple[float, float]] = Field(
        min_length=4, max_length=4, description="four corner points in image pixels, any order"
    )
    table_size: str | TableDims = "7ft"
    image_size: tuple[int, int]
    rotate: int = Field(default=0, description="quarter turns: pick a different corner as the table's origin")
    keep_order: bool = Field(
        default=False, description="corners are already top-left, top-right, bottom-right, bottom-left"
    )
    t: float = Field(default=0.0, description="preview only: which moment of the video to draw")


class SourceBody(BaseModel):
    kind: str = "file"
    path: str


def _table_id(table_id: str) -> str:
    try:
        return normalise_table_id(table_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None


def _build(body: CalibrationBody) -> Calibration:
    try:
        if isinstance(body.table_size, str):
            spec = TableSpec.from_preset(body.table_size)
        else:
            spec = TableSpec(body.table_size.length_cm, body.table_size.width_cm)
        corners = tuple(body.corners) if body.keep_order else order_corners(body.corners, body.rotate)
        cal = Calibration(spec, corners, body.image_size)
    except ValueError as e:
        raise HTTPException(status_code=422, detail={"problems": [str(e)]}) from None
    problems = cal.problems()
    if problems:
        raise HTTPException(status_code=422, detail={"problems": problems})
    return cal


def _size_label(spec: TableSpec) -> str:
    for name, (length, width) in TABLE_PRESETS.items():
        if (spec.length, spec.width) == (length, width):
            return name
    return "custom"


def _calibration_payload(cal: Calibration | None) -> dict:
    if cal is None:
        return {"calibrated": False, "calibration": None, "table_size": None, "problems": []}
    return {
        "calibrated": True,
        "calibration": cal.to_dict(),
        "table_size": _size_label(cal.table),
        "problems": cal.problems(),
    }


def _source_for(table_id: str, store: TableStore, settings: Settings) -> SourceSpec:
    spec = store.load_source(table_id)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"No camera source is set for {table_id}. Set one first.")
    resolve_video_path(settings, spec.path)  # still allowed and still there?
    return spec


@router.get("/table-sizes")
def table_sizes() -> dict:
    return {name: {"length_cm": length, "width_cm": width} for name, (length, width) in TABLE_PRESETS.items()}


def _saved_detections(video: Path) -> str | None:
    """The ball detections saved beside a recording (`name.detections.json.gz`), if there are any: replaying from them
    is much faster than detecting again. Returns the path as a request would name it."""
    cache = video.with_name(video.stem + ".detections.json.gz")
    if not cache.is_file():
        return None
    try:
        return str(cache.relative_to(REPO_ROOT))
    except ValueError:
        return str(cache)


@router.get("/tables/{table_id}/source")
def get_source(
    table_id: str, store: TableStore = Depends(get_store), settings: Settings = Depends(get_settings)
) -> dict:
    table_id = _table_id(table_id)
    spec = store.load_source(table_id)
    if spec is None:
        return {"source": None, "info": None}
    try:
        with VideoFileSource(resolve_video_path(settings, spec.path)) as src:
            i = src.info
    except HTTPException:
        return {"source": spec.to_dict(), "info": None}
    return {
        "source": spec.to_dict(),
        "info": {"width": i.width, "height": i.height, "fps": i.fps, "duration_s": i.duration_s},
        "detections": _saved_detections(resolve_video_path(settings, spec.path)),
    }


@router.put("/tables/{table_id}/source", dependencies=[Depends(require_staff)])
def put_source(
    table_id: str,
    body: SourceBody,
    store: TableStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> dict:
    table_id = _table_id(table_id)
    path = resolve_video_path(settings, body.path)
    try:
        spec = SourceSpec(kind=body.kind, path=str(path))
        VideoFileSource(path).close()  # does OpenCV open it?
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from None
    store.save_source(table_id, spec)
    return get_source(table_id, store, settings)


@router.get("/tables/{table_id}/calibration")
def get_calibration(table_id: str, store: TableStore = Depends(get_store)) -> dict:
    return _calibration_payload(store.load_calibration(_table_id(table_id)))


@router.put("/tables/{table_id}/calibration", dependencies=[Depends(require_staff)])
def put_calibration(table_id: str, body: CalibrationBody, store: TableStore = Depends(get_store)) -> dict:
    table_id = _table_id(table_id)
    cal = _build(body)
    store.save_calibration(table_id, cal)
    return _calibration_payload(cal)


def _jpeg(img, quality: int = 85, headers: dict[str, str] | None = None) -> Response:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(status_code=500, detail="could not encode the image")
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store", **(headers or {})},
    )


def _frame(table_id: str, t: float, store: TableStore, settings: Settings):
    spec = _source_for(table_id, store, settings)
    try:
        return read_frame_at(spec.path, t).image
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from None


@router.get("/tables/{table_id}/calibration/frame.jpg")
def calibration_frame(
    table_id: str,
    t: float = Query(default=0.0, ge=0),
    store: TableStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> Response:
    """A still from the table's camera, at its original size, to click the corners on."""
    return _jpeg(_frame(_table_id(table_id), t, store, settings), 88)


@router.post("/tables/{table_id}/calibration/preview", dependencies=[Depends(require_staff)])
def calibration_preview(
    table_id: str,
    body: CalibrationBody,
    store: TableStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Top-down view (with cm grid, rails and pocket zones) for corners the user has not saved yet."""
    table_id = _table_id(table_id)
    cal = _build(body)
    frame = _frame(table_id, body.t, store, settings)
    # X-Corners tells the page which of its points the server took as top-left, top-right, bottom-right, bottom-left
    return _jpeg(
        TopDownView(cal, px_per_cm=4.0).canvas(frame),
        80,
        {"X-Corners": json.dumps([list(c) for c in cal.corners_px])},
    )
