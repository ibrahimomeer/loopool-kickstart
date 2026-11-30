"""Fakes for the language model: an OpenRouter that answers (or fails) the way a test says, with no network."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

from loopool.llm.openrouter import OpenRouterClient
from loopool.llm.words import Words

KEY = "sk-or-test-secret-key"


def reply(text: Any) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}]})


class FakeModel:
    """Records every request and answers with `answer(request_json)`, which may return a Response or raise."""

    def __init__(self, answer: Callable[[dict[str, Any]], httpx.Response | str] | str = "A fine shot."):
        self.answer = answer
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        out = self.answer(body) if callable(self.answer) else self.answer
        return reply(out) if isinstance(out, str) else out

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]

    def users(self) -> list[str]:
        return [b["messages"][-1]["content"] for b in self.bodies()]

    def systems(self) -> list[str]:
        return [b["messages"][0]["content"] for b in self.bodies()]


def client(model: Callable[[httpx.Request], httpx.Response], **kw: Any) -> OpenRouterClient:
    return OpenRouterClient(KEY, "test/model", transport=httpx.MockTransport(model), **kw)


def say(text: str = "A fine shot.") -> tuple[FakeModel, OpenRouterClient]:
    m = FakeModel(text)
    return m, client(m)


def down(**kw: Any) -> OpenRouterClient:
    """A model that is down: every call times out."""

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    return client(boom, **kw)


def give_words(rt: Any, c: OpenRouterClient, **kw: Any) -> Words:
    """Attach a language model to a test runtime. Its own clock, so the words never tick the test's fake clock."""
    rt.llm = c
    rt.words = Words(c, rt.store, rt.hub.publish, lambda: 1_700_000_000_000, **kw)
    return rt.words
