"""Shared FastAPI dependencies."""

from __future__ import annotations

import hmac
from pathlib import Path

from fastapi import Depends, Header, HTTPException

from ..config import REPO_ROOT, TEST_VIDEOS_DIR, Settings, get_settings
from ..vision.store import TableStore


def get_store(settings: Settings = Depends(get_settings)) -> TableStore:
    return TableStore(settings.data_dir)


def require_staff(
    x_staff_pin: str | None = Header(default=None), settings: Settings = Depends(get_settings)
) -> None:
    """Guard for staff-only actions. With STAFF_PIN unset the server is in open dev mode (a warning is logged at start-up)."""
    if settings.staff_pin and not hmac.compare_digest(
        (x_staff_pin or "").encode(), settings.staff_pin.encode()
    ):
        raise HTTPException(status_code=401, detail="Staff PIN required")


def resolve_video_path(settings: Settings, raw: str) -> Path:
    """A recording path from a request, only if it is a real file inside test_videos/ or the data directory.

    Stops a request from pointing the server at arbitrary files on disk.
    """
    p = Path(raw)
    p = (p if p.is_absolute() else REPO_ROOT / p).resolve()
    roots = [
        TEST_VIDEOS_DIR.resolve(),
        (settings.data_dir if settings.data_dir.is_absolute() else REPO_ROOT / settings.data_dir).resolve(),
    ]
    if not any(p.is_relative_to(r) for r in roots):
        raise HTTPException(
            status_code=400, detail="Video files must be inside test_videos/ or the data directory"
        )
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"No such video file: {raw}")
    return p
