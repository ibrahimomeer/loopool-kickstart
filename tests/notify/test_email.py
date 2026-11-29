"""Emails: what a message looks like, that it is sent only when a mail server is set up, and that a broken mail server
can never get in the way of a game."""

from __future__ import annotations

import re
import socketserver
import threading
import time
from email import message_from_bytes, policy
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from loopool.api.runtime import Runtime, build_runtime
from loopool.config import Settings
from loopool.db.store import Store
from loopool.main import create_app
from loopool.notify.email import Mailer, render

from ..camera.test_camera import Clock

NOTE = {
    "at": 1,
    "ticket": "A102",
    "name": "Ann",
    "email": "ann@example.com",
    "subject": "Your table is ready: Table 1 vs Bob",
    "text": "It's your turn! Go to Table 1 to play Bob. Check in within 3 minutes.",
    "buttons": [
        {"label": "I'm at the table", "url": "http://loopool.test/act?a=checkin&t=A102&k=KEY", "style": ""}
    ],
    "page": "http://loopool.test/pool-app#mobile&t=A102",
}
FROM = "Loopool <no-reply@bar.example>"


def settings(**kw):
    return Settings(_env_file=None, smtp_host="mail.test", smtp_from=FROM, smtp_security="none", **kw)


class FakeSMTP:
    """An SMTP connection that records what it is asked to do."""

    log: list = []
    fail: Exception | None = None
    delay = 0.0

    def __init__(self, host, port, timeout=None, context=None):
        self.host, self.port = host, port
        FakeSMTP.log.append(("connect", host, port, timeout))
        if FakeSMTP.fail:
            raise FakeSMTP.fail

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self, context=None):
        FakeSMTP.log.append(("starttls",))

    def login(self, user, password):
        FakeSMTP.log.append(("login", user, password))

    def send_message(self, msg, from_addr=None, to_addrs=None):
        time.sleep(FakeSMTP.delay)
        FakeSMTP.log.append(("send", msg, from_addr, to_addrs))


@pytest.fixture(autouse=True)
def fresh_fake():
    FakeSMTP.log, FakeSMTP.fail, FakeSMTP.delay = [], None, 0.0


def sent():
    return [e for e in FakeSMTP.log if e[0] == "send"]


# ------------------------------------------------------------------ what a message looks like
def test_a_message_has_the_text_the_buttons_and_a_link_to_the_ticket_in_both_html_and_plain_text():
    m = render(NOTE, FROM)
    assert (m["To"], m["From"], m["Subject"]) == ("ann@example.com", FROM, NOTE["subject"])
    plain = m.get_body(("plain",)).get_content()
    html = m.get_body(("html",)).get_content()
    assert "Hi Ann," in plain and "It's your turn!" in plain
    assert "I'm at the table: http://loopool.test/act?a=checkin&t=A102&k=KEY" in plain
    assert "Open my ticket: http://loopool.test/pool-app#mobile&t=A102 (ticket A102)" in plain
    assert "Hi Ann," in html and 'href="http://loopool.test/act?a=checkin&amp;t=A102&amp;k=KEY"' in html
    assert "I&#x27;m at the table" in html and "ticket A102" in html and "background:#5b9be8" in html


def test_a_foul_vote_button_is_red_like_in_the_app():
    note = {
        **NOTE,
        "buttons": [
            {"label": "Foul", "url": "http://x/act?v=dispute", "style": "foul"},
            {"label": "No foul", "url": "http://x/act?v=accept", "style": ""},
        ],
    }
    html = render(note, FROM).get_body(("html",)).get_content()
    assert html.count("background:#ff7a6b") == 1 and html.count("background:#5b9be8") == 1


def test_a_message_with_no_buttons_is_still_a_message():
    html = render({**NOTE, "buttons": []}, FROM).get_body(("html",)).get_content()
    assert "Open my ticket" in html and '<a href="http://loopool.test/act' not in html


def test_nothing_a_player_typed_can_inject_html_or_a_header():
    evil = {
        **NOTE,
        "name": "<script>alert(1)</script>",
        "text": 'x" onmouseover="alert(2)<b>',
        "subject": "Hi\r\nBcc: victim@example.com\r\nX: y",
    }
    m = render(evil, FROM)
    html = m.get_body(("html",)).get_content()
    assert "<script>" not in html and "&lt;script&gt;" in html and "<b>" not in html
    assert m["Bcc"] is None and "\n" not in m["Subject"] and "\r" not in m["Subject"]
    assert m["Subject"] == "Hi Bcc: victim@example.com X: y"


def test_a_very_long_subject_is_cut():
    assert len(render({**NOTE, "subject": "s" * 500}, FROM)["Subject"]) == 150


# ------------------------------------------------------------------ sending
def test_a_message_is_sent_to_the_players_address_from_the_venues_address():
    mailer = Mailer(settings(), smtp_factory=FakeSMTP)
    mailer.send([NOTE])
    assert mailer.drain(5)
    ((_, msg, from_addr, to_addrs),) = sent()
    assert (
        from_addr == "no-reply@bar.example"
        and to_addrs == ["ann@example.com"]
        and msg["To"] == "ann@example.com"
    )
    assert mailer.status() == {"enabled": True, "sent": 1, "failed": 0, "dropped": 0}
    assert ("connect", "mail.test", 587, 10.0) in FakeSMTP.log


def test_starttls_login_and_implicit_ssl_follow_the_settings():
    Mailer(settings(), smtp_factory=FakeSMTP).send([NOTE])
    s2 = Settings(
        _env_file=None, smtp_host="mail.test", smtp_security="starttls", smtp_user="me", smtp_password="pw"
    )
    m2 = Mailer(s2, smtp_factory=FakeSMTP)
    m2.send([NOTE])
    assert m2.drain(5)
    assert ("starttls",) in FakeSMTP.log and ("login", "me", "pw") in FakeSMTP.log
    FakeSMTP.log.clear()
    s3 = Settings(_env_file=None, smtp_host="mail.test", smtp_port=465, smtp_security="ssl")
    m3 = Mailer(s3, smtp_factory=FakeSMTP)
    m3.send([NOTE])
    assert m3.drain(5) and ("starttls",) not in FakeSMTP.log and sent()


def test_no_login_when_no_user_is_configured():
    m = Mailer(settings(), smtp_factory=FakeSMTP)
    m.send([NOTE])
    assert m.drain(5) and not [e for e in FakeSMTP.log if e[0] == "login"]


def test_players_without_an_email_address_get_nothing_sent():
    m = Mailer(settings(), smtp_factory=FakeSMTP)
    m.send([{**NOTE, "email": ""}, {k: v for k, v in NOTE.items() if k != "email"}])
    assert m.drain(5) and sent() == [] and m.status()["sent"] == 0


def test_a_mail_server_that_is_down_is_counted_logged_without_the_address_and_never_raised(caplog):
    FakeSMTP.fail = ConnectionRefusedError("nobody home")
    m = Mailer(settings(), smtp_factory=FakeSMTP)
    with caplog.at_level("DEBUG"):
        m.send([NOTE, NOTE])
        assert m.drain(5)
    assert m.status() == {"enabled": True, "sent": 0, "failed": 2, "dropped": 0}
    assert (
        "ann@example.com" not in caplog.text
        and "your turn" not in caplog.text
        and "ConnectionRefusedError" in caplog.text
    )
    FakeSMTP.fail = None
    m.send([NOTE])  # and it recovers: the next message goes
    assert m.drain(5) and m.status()["sent"] == 1


def test_a_slow_mail_server_does_not_hold_up_the_caller():
    FakeSMTP.delay = 0.5
    m = Mailer(settings(), smtp_factory=FakeSMTP)
    t0 = time.monotonic()
    m.send([NOTE] * 4)
    assert time.monotonic() - t0 < 0.2  # queued, not sent
    assert m.drain(10) and len(sent()) == 4


def test_a_backlog_beyond_the_queue_is_dropped_instead_of_growing_without_end(monkeypatch):
    monkeypatch.setattr("loopool.notify.email.QUEUE_SIZE", 5)
    FakeSMTP.delay = 0.05
    m = Mailer(settings(), smtp_factory=FakeSMTP)
    m.send([NOTE] * 40)
    assert m.dropped > 0 and m.drain(30)
    assert m.status()["sent"] + m.status()["dropped"] == 40


def test_closing_stops_the_thread():
    m = Mailer(settings(), smtp_factory=FakeSMTP)
    m.close()
    assert not m._thread.is_alive()


# ------------------------------------------------------------------ over a real socket
class _Handler(socketserver.StreamRequestHandler):
    received: list = []

    def handle(self):
        w = lambda s: self.wfile.write((s + "\r\n").encode())  # noqa: E731
        w("220 test ESMTP")
        data, in_data = [], False
        for raw in self.rfile:
            line = raw.decode(errors="replace").rstrip("\r\n")
            if in_data:
                if line == ".":
                    in_data = False
                    _Handler.received.append("\r\n".join(data).encode())
                    w("250 queued")
                else:
                    data.append(line[1:] if line.startswith("..") else line)
                continue
            cmd = line.split(" ")[0].upper()
            if cmd in ("EHLO", "HELO"):
                w("250 test")
            elif cmd in ("MAIL", "RCPT", "RSET"):
                w("250 ok")
            elif cmd == "DATA":
                w("354 go ahead")
                in_data = True
            elif cmd == "QUIT":
                w("221 bye")
                return
            else:
                w("250 ok")


def test_a_real_smtp_conversation_delivers_a_readable_message():
    _Handler.received = []
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        s = Settings(
            _env_file=None,
            smtp_host="127.0.0.1",
            smtp_port=srv.server_address[1],
            smtp_security="none",
            smtp_from=FROM,
        )
        m = Mailer(s)
        m.send([NOTE])
        assert m.drain(10) and m.status()["sent"] == 1
        srv.shutdown()
    msg = message_from_bytes(_Handler.received[0], policy=policy.default)
    assert msg["To"] == "ann@example.com" and msg["Subject"] == NOTE["subject"]
    assert "It's your turn!" in msg.get_body(("plain",)).get_content()


# ------------------------------------------------------------------ in the app
def test_no_mail_server_means_no_mailer_and_the_log_only_default():
    rt = build_runtime(Settings(_env_file=None), store=Store("sqlite://"))
    assert rt.mailer is None and rt.send_messages.__name__ == "log_messages"


def test_a_configured_mail_server_makes_the_app_send_its_messages_by_email():
    rt = build_runtime(settings(), store=Store("sqlite://"))
    assert rt.mailer is not None and rt.send_messages == rt.mailer.send
    rt.mailer.close()


def test_the_link_in_the_email_a_player_gets_really_checks_them_in(tmp_path):
    rt = Runtime(
        settings=settings(public_base_url="http://loopool.test"), store=Store("sqlite://"), clock=Clock()
    )
    rt.mailer = Mailer(rt.settings, smtp_factory=FakeSMTP)
    rt.send_messages = rt.mailer.send
    with TestClient(create_app(rt)) as client:
        post = lambda a, **b: client.post(f"/api/pool/{a}", json=b).json()  # noqa: E731
        post("join", name="Ann", email="ann@example.com", gameType="8-ball", refOnly=True)
        post("join", name="Bob", email="bob@example.com", gameType="8-ball", refOnly=True)
        assert rt.mailer.drain(5)
        to_ann = [e[1] for e in sent() if e[1]["To"] == "ann@example.com"]
        assert [m["Subject"] for m in to_ann] == [
            "You're on the board: ticket A102",
            "Your table is ready: Table 1",
        ]
        link = re.search(r"I'm at the table: (\S+)", to_ann[1].get_body(("plain",)).get_content()).group(1)
        assert urlparse(link).path == "/act" and parse_qs(urlparse(link).query)["a"] == ["checkin"]
        page = client.get(link.replace("http://loopool.test", ""))
        assert page.status_code == 200 and "checked in" in page.text.lower()
        t1 = next(t for t in client.get("/api/state").json()["tables"] if t["id"] == "T1")
        assert any(s and s["name"] == "Ann" and s["present"] for s in (t1["champ"], t1["challenger"]))
    rt.mailer.close()
