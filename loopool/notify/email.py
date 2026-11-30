"""Emails to players: the text, buttons that link back to this server (`/act`), and a link to their ticket page.

The venue's actions produce messages (`Outcome.notify`) for players who gave an email address; this module turns each one
into an email and sends it through the SMTP server named in `.env`. With no `SMTP_HOST` nothing is sent and the in-app
messages are all there is. Sending happens on a background thread, so a slow or broken mail server can never hold up a
request or a camera, and a message that cannot be sent is logged (without the address or the text) and forgotten: the
player still has it in the app.
"""

from __future__ import annotations

import logging
import queue
import smtplib
import ssl
import threading
from collections.abc import Callable
from email.message import EmailMessage
from email.utils import formataddr, parseaddr
from html import escape
from typing import Any

from ..config import Settings

log = logging.getLogger("loopool.mail")

BUTTON_COLOURS = {"foul": "#ff7a6b"}  # the "foul" button is red, the rest blue, as in the app
DEFAULT_BUTTON = "#5b9be8"
QUEUE_SIZE = 200  # messages waiting to go; beyond that new ones are dropped rather than piling up


def _clean(text: Any) -> str:
    """One line, no control characters: safe for a header."""
    return " ".join("".join(c if c.isprintable() else " " for c in str(text or "")).split())


def render(note: dict[str, Any], sender: str) -> EmailMessage:
    """One message from the venue's note: {email, name, subject, text, buttons: [{label, url, style}], page, ticket}."""
    name, text, page, ticket = (
        _clean(note.get("name")),
        _clean(note.get("text")),
        note.get("page", ""),
        note.get("ticket", ""),
    )
    buttons = [b for b in note.get("buttons", []) if b.get("url")]
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = _clean(note["email"])
    msg["Subject"] = _clean(note.get("subject") or text)[:150]
    plain = [f"Hi {name},", "", text, ""]
    plain += [f"{_clean(b.get('label'))}: {b['url']}" for b in buttons]
    plain += ["", f"Open my ticket: {page} (ticket {ticket})"]
    msg.set_content("\n".join(plain))
    tap = "".join(
        f'<a href="{escape(b["url"])}" style="display:inline-block;margin:0 8px 8px 0;padding:13px 20px;border-radius:8px;'
        f"background:{BUTTON_COLOURS.get(b.get('style'), DEFAULT_BUTTON)};color:#0e1714;font-weight:700;font-size:16px;"
        f'text-decoration:none">{escape(_clean(b.get("label")))}</a>'
        for b in buttons
    )
    msg.add_alternative(
        '<div style="font-family:Arial,Helvetica,sans-serif;max-width:480px;color:#1c2723">'
        '<p style="margin:0 0 6px;color:#9a6b12;letter-spacing:.12em;font-size:12px;font-weight:700">LOOPOOL</p>'
        f'<p style="margin:0 0 4px;font-size:15px">Hi {escape(name)},</p>'
        f'<p style="margin:0 0 18px;font-size:17px;line-height:1.45">{escape(text)}</p>'
        + (f'<div style="margin:0 0 14px">{tap}</div>' if tap else "")
        + f'<p style="margin:0;font-size:14px"><a href="{escape(page)}" style="color:#1f6b47">Open my ticket</a>'
        f" · ticket {escape(str(ticket))}</p></div>",
        subtype="html",
    )
    return msg


class Mailer:
    """Sends the venue's messages by SMTP on a background thread. `send(notes)` never blocks and never raises."""

    def __init__(
        self,
        settings: Settings,
        *,
        smtp_factory: Callable[..., smtplib.SMTP] | None = None,
        timeout: float = 10.0,
    ):
        self.settings, self.timeout = settings, timeout
        self._factory = smtp_factory
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(QUEUE_SIZE)
        self.sent = self.failed = self.dropped = 0
        self._idle = threading.Condition()
        self._pending = 0
        self._thread = threading.Thread(target=self._run, name="mailer", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ what the app calls
    def send(self, notes: list[dict[str, Any]]) -> None:
        for note in notes:
            if not note.get("email"):
                continue
            with self._idle:
                self._pending += 1
            try:
                self._queue.put_nowait(note)
            except queue.Full:
                self.dropped += 1
                self._done()

    def drain(self, timeout: float = 10.0) -> bool:
        """Wait until everything queued has been tried (for tests and for shutting down)."""
        with self._idle:
            return self._idle.wait_for(lambda: self._pending == 0, timeout)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(2.0)

    def status(self) -> dict[str, Any]:
        return {"enabled": True, "sent": self.sent, "failed": self.failed, "dropped": self.dropped}

    # ------------------------------------------------------------------ the thread
    def _run(self) -> None:
        while True:
            note = self._queue.get()
            if note is None:
                return
            try:
                self._deliver(note)
                self.sent += 1
            except Exception as e:  # noqa: BLE001 - a mail problem must never reach the game
                self.failed += 1
                log.warning("an email could not be sent (%s)", type(e).__name__)
            finally:
                self._done()

    def _done(self) -> None:
        with self._idle:
            self._pending -= 1
            self._idle.notify_all()

    def _connect(self) -> smtplib.SMTP:
        s = self.settings
        factory = self._factory
        if s.smtp_security == "ssl":
            return (factory or smtplib.SMTP_SSL)(
                s.smtp_host, s.smtp_port, timeout=self.timeout, context=ssl.create_default_context()
            )
        server = (factory or smtplib.SMTP)(s.smtp_host, s.smtp_port, timeout=self.timeout)
        if s.smtp_security == "starttls":
            server.starttls(context=ssl.create_default_context())
        return server

    def _deliver(self, note: dict[str, Any]) -> None:
        s = self.settings
        msg = render(note, s.smtp_from)
        _, from_addr = parseaddr(s.smtp_from)
        with self._connect() as server:
            if s.smtp_user:
                server.login(s.smtp_user, s.smtp_password)
            server.send_message(msg, from_addr=from_addr or s.smtp_from, to_addrs=[note["email"]])


def sender_name(display: str, address: str) -> str:
    return formataddr((display, address))
