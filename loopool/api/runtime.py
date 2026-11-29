"""What the API needs to run: settings, the database, the update hub, a clock, and the cameras.

One `Runtime` lives for the life of the app (see main.py). Tests build their own with a fake clock and an in-memory
database. Every request goes through `Runtime.perform`, which is the one place that opens a transaction, runs the
action, saves, sends the players their messages and tells the screens to refresh.
"""

from __future__ import annotations

import hmac
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT, Settings, get_settings
from ..db.store import Store
from ..domain.actions import BAR_ACTIONS, STAFF_ACTIONS, Outcome, handle
from ..domain.public_state import public_state
from ..domain.rules.types import DEFAULT_OPTIONS, RuleOptions
from ..ratelimit import RateLimiter
from ..ratings.glicko2 import GlickoConfig
from ..ratings.system import Glicko2System
from .hub import Hub

log = logging.getLogger("loopool")

# Actions only staff (or the camera service) may take. Everything else is open to players.
STAFF_ONLY = frozenset(STAFF_ACTIONS) | frozenset(BAR_ACTIONS) | {"shot", "staff"}


def _is_password_try(action: str, params: dict[str, Any]) -> bool:
    """A request that checks a password, which is what someone guessing would send: a few a minute per email is plenty."""
    return action in ("account_login", "account_create") or (
        action == "join" and bool(params.get("password"))
    )


def wall_clock_ms() -> int:
    return int(time.time() * 1000)


def log_messages(notes: list[dict[str, Any]]) -> None:
    """The default way to 'send' players' messages until email is wired in (Phase 9): say so in the log, without the text."""
    for n in notes:
        log.info(
            "message for %s (email not sent: no mail server configured): %s",
            n.get("ticket"),
            n.get("subject"),
        )


@dataclass
class Runtime:
    settings: Settings
    store: Store
    hub: Hub = field(default_factory=Hub)
    clock: Callable[[], int] = wall_clock_ms
    options: RuleOptions = DEFAULT_OPTIONS
    send_messages: Callable[[list[dict[str, Any]]], None] = log_messages
    frames_dir: Path = Path("data/frames")
    cameras: Any = None  # the camera registry (loopool.camera); None until a camera is configured
    llm: Any = (
        None  # the OpenRouter client (loopool.llm); None = no language model, no words, nothing else changes
    )
    words: Any = None  # background tips and commentary for each shot (loopool.llm.words.Words)
    ask_limits: Any = None  # who may ask the referee how often (loopool.ratelimit.RateLimiter)
    mailer: Any = None  # sends emails by SMTP (loopool.notify.email.Mailer); None = no mail server configured
    auth_limits: RateLimiter = field(default_factory=lambda: RateLimiter(limit=10, window=60.0, total=300))

    def running_cameras(self) -> set[str]:
        return set(self.cameras.running_tables()) if self.cameras else set()

    # ------------------------------------------------------------------ authorisation
    def staff_allowed(self, pin: str | None) -> bool:
        """With no STAFF_PIN configured the server is in open dev mode (a warning is logged at start-up)."""
        if not self.settings.staff_pin:
            return True
        return hmac.compare_digest((pin or "").encode(), self.settings.staff_pin.encode())

    # ------------------------------------------------------------------ one request
    def perform(self, action: str, params: dict[str, Any], *, pin: str | None = None) -> Outcome:
        """Run an action in a transaction. Staff and bar actions need the PIN (when one is set)."""
        if action in STAFF_ONLY and not self.staff_allowed(pin):
            return self.refuse("Staff PIN required", 401, params)
        if _is_password_try(action, params) and not self.auth_limits.allow(
            str(params.get("email") or "").lower()
        ):
            return self.refuse("Too many tries for that email. Wait a minute and try again.", 429, params)
        now = self.clock()
        live = self.running_cameras()
        with self.store.transaction() as venue:
            venue.base = self.settings.public_base_url.rstrip("/")
            for t in venue.tables:
                t.camera_on = t.id in live
            out = handle(venue, action, params, now, self.options)
        if out.notify:
            self.send_messages(out.notify)
        if action != "state":
            self.hub.publish()
        return out

    def refuse(self, message: str, code: int, params: dict[str, Any]) -> Outcome:
        venue = self.store.read()
        venue.ratings = self.options.ratings
        live = self.running_cameras()
        for t in venue.tables:
            t.camera_on = t.id in live
        response = public_state(venue, self.clock(), params.get("ticket"), params.get("player"))
        return Outcome({**response, "ok": False, "error": message, "code": code})

    def state(self, ticket: str | None = None, player: str | None = None) -> dict[str, Any]:
        """The public state for one viewer, without changing anything."""
        venue = self.store.read()
        venue.ratings = (
            self.options.ratings
        )  # how this venue shows ratings (the stored venue holds only the numbers)
        live = self.running_cameras()
        for t in venue.tables:
            t.camera_on = t.id in live
        return public_state(venue, self.clock(), ticket, player)

    def frame_path(self, table_id: str) -> Path:
        return self.frames_dir / f"{table_id}.jpg"


def build_runtime(settings: Settings | None = None, **overrides: Any) -> Runtime:
    settings = settings or get_settings()
    url = settings.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////") and not url.endswith(":memory:"):
        url = f"sqlite:///{REPO_ROOT / url.removeprefix('sqlite:///')}"  # relative paths are from the repository
    store = overrides.pop("store", None) or Store(url)
    overrides.setdefault("options", RuleOptions(ratings=ratings_from(settings)))
    rt = Runtime(settings=settings, store=store, frames_dir=settings.data_path / "frames", **overrides)
    if rt.llm is None and settings.llm_enabled:
        attach_llm(rt)
    if rt.mailer is None and settings.email_enabled and "send_messages" not in overrides:
        from ..notify.email import Mailer

        rt.mailer = Mailer(settings)
        rt.send_messages = rt.mailer.send
    return rt


def ratings_from(settings: Settings) -> Glicko2System:
    return Glicko2System(
        GlickoConfig(
            tau=settings.rating_tau,
            provisional_rd=settings.rating_provisional_rd,
            period_days=settings.rating_period_days,
        )
    )


def attach_llm(rt: Runtime, client: Any = None) -> Runtime:
    """Give the runtime a language model (from the settings, or the `client` a test passes): tips, commentary, asking."""
    from ..llm.ask import RateLimiter
    from ..llm.openrouter import OpenRouterClient
    from ..llm.words import Words

    s = rt.settings
    rt.llm = client or OpenRouterClient(
        s.openrouter_api_key, s.openrouter_model, base_url=s.openrouter_base_url, timeout=s.llm_timeout
    )
    rt.words = Words(rt.llm, rt.store, rt.hub.publish, lambda: rt.clock())
    rt.ask_limits = RateLimiter()
    return rt
