"""FastAPI application. Phase 0: just a health check; routes arrive with the later phases.

Run:  uvicorn loopool.main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI

from . import __version__


def create_app() -> FastAPI:
    app = FastAPI(title="Loopool", version=__version__)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"ok": True, "version": __version__}

    return app


app = create_app()
