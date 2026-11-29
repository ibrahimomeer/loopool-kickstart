"""The venue API: the actions every screen sends, the state they poll, the push channel and the camera frame.

    GET  /pool?action=join&name=...        the old UI's endpoint, unchanged (the compatibility shim)
    POST /api/pool/{action}                the same actions with a JSON body
    GET  /api/state?ticket=&player=        the public state
    GET  /api/ask?q=&ticket=               "Ask the referee": {ok, answer} (also /pool-ask, the old path)
    GET  /act?a=checkin&t=A102&k=...       the buttons in players' emails (answers with a small page)
    WS   /ws?ticket=&player=               the public state, pushed whenever something changes
    GET  /api/tables/{id}/frame.jpg        the latest camera snapshot (also /pool-frame?table=T1)
    GET  /pool-app                         the app itself

Every reply to an action is the full public state with `ok`, and `error` and `code` when the request was refused, as the
old workflow answered (HTTP 200 either way: the screens read `ok`).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from ..config import REPO_ROOT
from ..llm.ask import answer
from .pages import result_page
from .runtime import Runtime

router = APIRouter()
EMAIL_ACTIONS = ("checkin", "vote", "confirm", "leave")
NO_STORE = {"Cache-Control": "no-store"}


def runtime_of(request: Request | WebSocket) -> Runtime:
    return request.app.state.runtime


def _pin(request: Request, params: dict[str, Any]) -> str | None:
    return request.headers.get("x-staff-pin") or params.pop("pin", None)


def _reply(out: Any) -> JSONResponse:
    return JSONResponse(out.response, headers=NO_STORE)


@router.get("/pool")
def pool(request: Request) -> JSONResponse:
    """Every action as the old UI sends it: `?action=...&ticket=...`. Parameters that are objects arrive as JSON text."""
    params: dict[str, Any] = dict(request.query_params)
    action = str(params.pop("action", "state"))
    pin = _pin(request, params)
    return _reply(runtime_of(request).perform(action, params, pin=pin))


@router.post("/api/pool/{action}")
async def pool_action(action: str, request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="The request body must be a JSON object")
    params = {
        k: (json.dumps(v) if isinstance(v, dict | list) and k in ("event", "profile") else v)
        for k, v in body.items()
    }
    pin = _pin(request, params)
    out = await run_in_threadpool(runtime_of(request).perform, action, params, pin=pin)
    return _reply(out)


ASK_OFF = "The AI referee is switched off at this venue. Ask the staff at the counter."
ASK_BUSY = "The referee can't answer right now. Ask the staff at the counter."
ASK_SLOW_DOWN = "That's a lot of questions at once. Try again in a minute."


@router.get("/api/ask")
@router.get("/pool-ask", include_in_schema=False)
def ask_the_referee(request: Request, q: str = "", ticket: str | None = None) -> JSONResponse:
    """A player's question, answered in words from the house rules and the live board (the model decides nothing)."""
    rt = runtime_of(request)

    def reply(ok: bool, key: str, text: str, code: int = 200) -> JSONResponse:
        return JSONResponse({"ok": ok, key: text}, status_code=code, headers=NO_STORE)

    if rt.llm is None or not rt.llm.enabled:
        return reply(False, "error", ASK_OFF, 503)
    who = request.client.host if request.client else "unknown"
    if rt.ask_limits is not None and not rt.ask_limits.allow(who):
        return reply(False, "error", ASK_SLOW_DOWN, 429)
    text = answer(rt.llm, q, rt.state(ticket), rt.options)
    if text is None:
        return reply(False, "error", ASK_BUSY, 503)
    return reply(True, "answer", text)


@router.get("/api/state")
def state(request: Request, ticket: str | None = None, player: str | None = None) -> JSONResponse:
    return JSONResponse(runtime_of(request).state(ticket, player), headers=NO_STORE)


@router.get("/act", response_class=HTMLResponse)
def email_button(
    request: Request, a: str = "state", t: str = "", k: str = "missing", v: str = "accept"
) -> HTMLResponse:
    """A tap on a button in a player's email. Only these four actions, and only with the ticket's own key."""
    rt = runtime_of(request)
    action = a if a in EMAIL_ACTIONS else "state"
    params = {"ticket": t, "k": k, "vote": "dispute" if v == "dispute" else "accept"}
    out = rt.perform(action, params)
    return HTMLResponse(
        result_page(out.response, action, rt.settings.public_base_url.rstrip("/")), headers=NO_STORE
    )


# ------------------------------------------------------------------ the camera frame
@router.get("/api/tables/{table_id}/frame.jpg")
def frame(request: Request, table_id: str) -> FileResponse:
    path = runtime_of(request).frame_path(table_id.upper())
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No camera frame for this table yet")
    return FileResponse(path, media_type="image/jpeg", headers=NO_STORE)


@router.get("/pool-frame")
def pool_frame(request: Request, table: str = "T1") -> FileResponse:
    """The old UI's image address (`/pool-frame?table=T1&at=...`; `at` only defeats the browser cache)."""
    return frame(request, table)


# ------------------------------------------------------------------ the app
@router.get("/pool-app", include_in_schema=False)
@router.get("/pool-app/", include_in_schema=False)
def app_page() -> FileResponse:
    page = REPO_ROOT / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="index.html is missing")
    return FileResponse(page, media_type="text/html")


# ------------------------------------------------------------------ push
PING_EVERY_S = 15.0


@router.websocket("/ws")
async def push(ws: WebSocket) -> None:
    """The public state for this viewer, sent now and again whenever anything changes (and every few seconds, because
    some of it moves with time: a check-in countdown, minutes played). Camera events arrive as `{"type": "shot"}`."""
    rt = runtime_of(ws)
    ticket, player = ws.query_params.get("ticket"), ws.query_params.get("player")
    await ws.accept()
    seen_version, seen_event = -1, rt.hub.event_seq
    try:
        while True:
            version = rt.hub.version
            if version != seen_version:
                seen_version = version
                await ws.send_json(
                    {"type": "state", "state": await run_in_threadpool(rt.state, ticket, player)}
                )
            seq, events = rt.hub.events_after(seen_event)
            for e in events:
                await ws.send_json(e)
            seen_event = seq
            await rt.hub.wait_changed(seen_version, PING_EVERY_S)
            if rt.hub.version == seen_version and not rt.hub.events_after(seen_event)[1]:
                seen_version = -1  # nothing happened: send the state again, so the clocks in it move
    except (WebSocketDisconnect, asyncio.CancelledError):
        return
