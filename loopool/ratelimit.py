"""A small in-memory rate limiter: so many tries a minute for each key, and so many for everybody."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """At most `limit` tries per `window` seconds for each key, and `total` for everyone."""

    def __init__(
        self,
        limit: int = 6,
        window: float = 60.0,
        total: int = 40,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.limit, self.window, self.total, self._clock = limit, window, total, clock
        self._by_key: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            while self._all and now - self._all[0] > self.window:
                self._all.popleft()
            q = self._by_key.setdefault(key, deque())
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit or len(self._all) >= self.total:
                return False
            q.append(now)
            self._all.append(now)
            for k in [k for k, v in self._by_key.items() if not v]:
                del self._by_key[k]
            return True
