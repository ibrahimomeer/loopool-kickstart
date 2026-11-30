"""A small OpenRouter client that never raises into the rest of the system.

    client = OpenRouterClient(api_key, model)
    text = client.complete(system, user, max_tokens=120)    # a string, or None for ANY failure

Every failure (no key, no network, a timeout, an HTTP error, a body that is not what was expected, an empty answer)
comes back as None and is logged without the text of the request. After a few failures in a row the client stops
trying for a while (a circuit breaker), so a model that is down costs one quick check a minute, not a timeout per
shot. The key is only ever sent in the Authorization header of the request.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx

log = logging.getLogger("loopool.llm")

FAILURES_TO_OPEN = 3  # this many failures in a row open the breaker ...
COOLDOWN_S = 60.0  # ... for this long; then one request is let through to see if the model is back


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 8.0,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        failures_to_open: int = FAILURES_TO_OPEN,
        cooldown_s: float = COOLDOWN_S,
    ):
        self.api_key, self.model, self.timeout = api_key, model, timeout
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._http = httpx.Client(transport=transport, timeout=timeout)
        self._clock = clock
        self._failures_to_open, self._cooldown = failures_to_open, cooldown_s
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until = 0.0
        self.calls = self.failed = 0  # for the health report

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    @property
    def available(self) -> bool:
        """Configured and not currently sitting out a run of failures."""
        return self.enabled and self._clock() >= self._open_until

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "model": self.model if self.enabled else None,
            "breakerOpen": self.enabled and not self.available,
            "calls": self.calls,
            "failed": self.failed,
        }

    def close(self) -> None:
        self._http.close()

    # ------------------------------------------------------------------ the one call
    def complete(
        self, system: str, user: str, *, max_tokens: int = 150, temperature: float = 0.4
    ) -> str | None:
        if not self.enabled:
            return None
        with self._lock:
            now = self._clock()
            if now < self._open_until:
                return None
            if self._failures >= self._failures_to_open:
                self._open_until = now + self._cooldown  # half-open: this one request tests the water
            self.calls += 1
        text = self._request(system, user, max_tokens, temperature)
        with self._lock:
            if text is None:
                self.failed += 1
                self._failures += 1
                if self._failures >= self._failures_to_open:
                    self._open_until = self._clock() + self._cooldown
            else:
                self._failures, self._open_until = 0, 0.0
        return text

    def _request(self, system: str, user: str, max_tokens: int, temperature: float) -> str | None:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "X-Title": "Loopool"}
        try:
            r = self._http.post(self._url, json=body, headers=headers)
            if r.status_code != 200:
                log.warning("the language model answered HTTP %s", r.status_code)
                return None
            return _content(r.json())
        except (httpx.HTTPError, ValueError, OSError) as e:  # a timeout, no network, a body that is not JSON
            log.warning("the language model could not be reached: %s", type(e).__name__)
            return None
        except Exception:  # noqa: BLE001 - nothing the model's side does may break the pipeline
            log.exception("unexpected error calling the language model")
            return None


def _content(data: Any) -> str | None:
    """The reply text from a chat-completions body, or None if it is not there in a usable shape."""
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(content, list):  # some providers answer in parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if not isinstance(content, str):
        return None
    content = content.strip()
    return content or None
