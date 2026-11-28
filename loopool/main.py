"""FastAPI application.

Run:  uvicorn loopool.main:app --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse

from . import __version__
from .api import calibration
from .config import REPO_ROOT, get_settings

log = logging.getLogger("loopool")
WEB_DIR = REPO_ROOT / "web"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not get_settings().staff_pin:
        log.warning(
            "STAFF_PIN is empty: staff actions are open to anyone who can reach this server. Set it in .env."
        )
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Loopool", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"ok": True, "version": __version__}

    @app.get("/calibrate", include_in_schema=False)
    def calibrate_page() -> FileResponse:
        return FileResponse(WEB_DIR / "calibrate.html")

    app.include_router(calibration.router)
    return app


app = create_app()
