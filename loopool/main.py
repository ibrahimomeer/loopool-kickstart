"""FastAPI application.

Run:  uvicorn loopool.main:app --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api import calibration, pool
from .api import camera as camera_api
from .api.runtime import Runtime, build_runtime
from .config import REPO_ROOT, get_settings

log = logging.getLogger("loopool")
WEB_DIR = REPO_ROOT / "web"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not get_settings().staff_pin:
        log.warning(
            "STAFF_PIN is empty: staff actions are open to anyone who can reach this server. Set it in .env."
        )
    if not hasattr(app.state, "runtime"):
        app.state.runtime = build_runtime()
    rt = app.state.runtime
    if rt.cameras is None:
        from .camera.worker import CameraRegistry

        rt.cameras = CameraRegistry(rt)
    yield
    rt.cameras.stop_all()
    if rt.words is not None:
        rt.words.close()
    if rt.mailer is not None:
        rt.mailer.close()


def create_app(runtime: Runtime | None = None) -> FastAPI:
    """The app. Tests pass their own `runtime` (fake clock, in-memory database); otherwise it is built from the settings."""
    app = FastAPI(title="Loopool", version=__version__, lifespan=lifespan)
    if runtime is not None:
        app.state.runtime = runtime
    # the old workflow answered every request with `Access-Control-Allow-Origin: *`; staff and bar actions are guarded by the PIN
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"]
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"ok": True, "version": __version__}

    @app.get("/calibrate", include_in_schema=False)
    def calibrate_page() -> FileResponse:
        return FileResponse(WEB_DIR / "calibrate.html")

    app.include_router(calibration.router)
    app.include_router(pool.router)
    app.include_router(camera_api.router)
    # the app's own stylesheet and scripts (web/index.html is served at / and /pool-app)
    app.mount("/css", StaticFiles(directory=WEB_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=WEB_DIR / "js"), name="js")
    return app


app = create_app()
