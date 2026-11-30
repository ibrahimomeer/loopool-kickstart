"""Pushing changes to the screens: a version counter and a short log of events that connections wait on.

Anything that changes the venue (a request, a camera shot) calls `publish()`; each WebSocket connection wakes, builds
the public state for its own ticket and player, and sends it. Callable from any thread, because requests run in a
thread pool and the camera pipelines in threads of their own.
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from typing import Any


class Hub:
    def __init__(self, keep_events: int = 100):
        self._lock = threading.Lock()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self.version = 0
        self._events: deque[tuple[int, dict[str, Any]]] = deque(maxlen=keep_events)
        self._event_seq = 0

    def publish(self, event: dict[str, Any] | None = None) -> None:
        """The venue changed (and, optionally, something happened that the screens should hear about at once)."""
        with self._lock:
            self.version += 1
            if event is not None:
                self._event_seq += 1
                self._events.append((self._event_seq, event))
            waiters = list(self._waiters)
        for loop, ev in waiters:
            loop.call_soon_threadsafe(ev.set)

    def events_after(self, seq: int) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            new = [e for s, e in self._events if s > seq]
            return self._event_seq, new

    @property
    def event_seq(self) -> int:
        with self._lock:
            return self._event_seq

    async def wait_changed(self, seen_version: int, timeout: float) -> None:
        """Return when the version moves past `seen_version`, or after `timeout` seconds."""
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        entry = (loop, ev)
        with self._lock:
            if self.version != seen_version:
                return
            self._waiters.append(entry)
        try:
            await asyncio.wait_for(ev.wait(), timeout)
        except TimeoutError:
            pass
        finally:
            with self._lock:
                if entry in self._waiters:
                    self._waiters.remove(entry)
