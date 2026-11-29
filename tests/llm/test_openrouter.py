"""The OpenRouter client: it returns text or None, never raises, never leaks the key, and stops hammering a dead model."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from loopool.llm.openrouter import OpenRouterClient

from .helpers import KEY, FakeModel, client, reply


def test_a_good_answer_comes_back_and_the_request_is_what_openrouter_expects():
    m = FakeModel("  Nice pot.  ")
    c = client(m, timeout=3)
    assert c.complete("be brief", "the facts", max_tokens=77) == "Nice pot."
    req = m.requests[0]
    assert str(req.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(req.content)
    assert body["model"] == "test/model" and body["max_tokens"] == 77
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "the facts"},
    ]
    assert KEY not in req.content.decode()  # the key travels in the header only


def test_with_no_key_nothing_is_sent_and_nothing_is_returned():
    m = FakeModel()
    c = OpenRouterClient("", "test/model", transport=httpx.MockTransport(m))
    assert not c.enabled and not c.available
    assert c.complete("s", "u") is None and m.requests == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="oops"),
        httpx.Response(401, json={"error": "bad key"}),
        httpx.Response(429, json={"error": "slow down"}),
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": 42}}]}),
        httpx.Response(200, json=["a", "list"]),
        httpx.Response(200, json={"choices": "nope"}),
    ],
)
def test_garbage_and_errors_are_none_not_exceptions(response):
    c = client(lambda request: response)
    assert c.complete("s", "u") is None


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadTimeout("slow"),
        httpx.ConnectTimeout("slow"),
        httpx.ConnectError("no network"),
        httpx.RemoteProtocolError("hung up"),
        OSError("socket"),
        RuntimeError("something unexpected inside the transport"),
    ],
)
def test_timeouts_network_errors_and_surprises_are_none(exc):
    def boom(request):
        raise exc

    assert client(boom).complete("s", "u") is None


def test_an_answer_in_parts_is_joined():
    c = client(lambda r: reply([{"type": "text", "text": "Good "}, {"type": "text", "text": "shot."}]))
    assert c.complete("s", "u") == "Good shot."


def test_failures_never_put_the_key_or_the_prompt_in_the_log(caplog):
    c = client(lambda r: httpx.Response(500, text=f"echo {KEY}"))
    with caplog.at_level(logging.DEBUG):
        c.complete("SECRET-SYSTEM", "SECRET-USER-FACTS")
    assert caplog.text and KEY not in caplog.text and "SECRET" not in caplog.text


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_three_failures_in_a_row_stop_the_calls_until_the_cooldown_then_one_probe_decides():
    ok = [False]
    m = FakeModel(lambda body: reply("back") if ok[0] else httpx.Response(503))
    clock = Clock()
    c = client(m, clock=clock, failures_to_open=3, cooldown_s=60)
    for _ in range(3):
        assert c.complete("s", "u") is None
    assert len(m.requests) == 3 and not c.available and c.status()["breakerOpen"]
    for _ in range(5):  # sitting it out costs nothing
        assert c.complete("s", "u") is None
    assert len(m.requests) == 3
    clock.t += 61  # cooldown over: one request is let through, and it fails again
    assert c.available and c.complete("s", "u") is None
    assert len(m.requests) == 4 and not c.available  # the breaker is shut again at once
    clock.t += 61
    ok[0] = True
    assert c.complete("s", "u") == "back"  # the probe worked: everything flows again
    assert c.available and c.complete("s", "u") == "back" and len(m.requests) == 6


def test_a_success_resets_the_run_of_failures():
    flaky = iter([False, False, True, False, False, True])
    m = FakeModel(lambda body: reply("ok") if next(flaky) else httpx.Response(500))
    c = client(m, failures_to_open=3)
    results = [c.complete("s", "u") for _ in range(6)]
    assert results == [None, None, "ok", None, None, "ok"] and c.available  # never three in a row


def test_status_reports_calls_and_failures_without_secrets():
    c = client(FakeModel(lambda body: httpx.Response(500)))
    c.complete("s", "u")
    st = c.status()
    assert st == {"enabled": True, "model": "test/model", "breakerOpen": False, "calls": 1, "failed": 1}
    assert KEY not in json.dumps(st)


# ------------------------------------------------------------------ over a real socket (no mock transport)
class _Server:
    """A local stand-in for OpenRouter: answers every request after `delay` seconds."""

    def __init__(self, delay: float = 0.0, status: int = 200):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        outer = self
        self.seen: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("content-length", 0))
                outer.seen.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("authorization"),
                        "body": json.loads(self.rfile.read(n)),
                    }
                )
                import time

                time.sleep(delay)
                body = json.dumps({"choices": [{"message": {"content": "Over the wire."}}]}).encode()
                try:
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:  # the client gave up first
                    pass

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/api/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_the_real_client_talks_to_a_real_server_with_the_key_in_the_header():
    srv = _Server()
    try:
        c = OpenRouterClient(KEY, "some/model", base_url=srv.url, timeout=3)
        assert c.complete("sys", "user") == "Over the wire."
    finally:
        srv.close()
    assert srv.seen[0]["path"] == "/api/v1/chat/completions"
    assert srv.seen[0]["auth"] == f"Bearer {KEY}" and KEY not in json.dumps(srv.seen[0]["body"])


def test_a_model_that_is_too_slow_is_given_up_on_at_the_timeout():
    import time

    srv = _Server(delay=2.0)
    try:
        c = OpenRouterClient(KEY, "some/model", base_url=srv.url, timeout=0.3)
        t0 = time.monotonic()
        assert c.complete("sys", "user") is None
        assert time.monotonic() - t0 < 1.5  # it did not wait the two seconds
    finally:
        srv.close()


def test_a_server_that_is_not_there_is_none():
    c = OpenRouterClient(KEY, "some/model", base_url="http://127.0.0.1:9/api/v1", timeout=1)
    assert c.complete("sys", "user") is None
