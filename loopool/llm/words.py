"""Words after a shot: the coaching tip and the commentary, written in the background and attached to the shot.

The camera path hands over the facts of a shot and carries on at once. A worker thread asks the model, and if (and only
if) it answers, the text is attached to the shot, with these properties:

  * It is only ever text in two places: `tip` and `ai` of that one shot (or `tip` of a practice shot), plus one line in
    the activity feed. `attach_*` below are the only code that writes model output into the venue, and they touch
    nothing else, so no answer can change a foul, a pot, a score or a rating (tests/llm/test_no_influence.py).
  * Every failure leaves the shot exactly as it was. At most `max_pending` jobs wait; when the model is slower than the
    game, new ones are dropped rather than shown late.
  * If the game moved on (undone, replaced, finished) before the model answered, the text is dropped, not misplaced.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ..db.store import Store
from ..domain.state import VenueState, log_feed
from .commentary import write_commentary
from .openrouter import OpenRouterClient
from .tips import write_tip

log = logging.getLogger("loopool.llm")


@dataclass(frozen=True)
class ShotWords:
    """What the model needs for one shot, and where its words go."""

    table_id: str
    game_id: str | None  # None: a practice shot
    shot_no: int | None
    practice_at: int | None  # the practice shot's own timestamp
    row_id: int | None  # the shot's row in the database, where the words are kept for good
    tip_facts: str | None
    say_facts: str | None  # None for a practice shot: no game to comment on


# ------------------------------------------------------------------ the only writes of model output into the venue
def attach_tip(s: VenueState, job: ShotWords, text: str) -> bool:
    t = s.table(job.table_id)
    if t is None:
        return False
    if job.shot_no is None:
        if t.practice and t.practice.get("at") == job.practice_at:
            t.practice["tip"] = text
            return True
        return False
    shot = _find(t, job)
    if shot is None:
        return False
    shot.measured["tip"] = text
    return True


def attach_commentary(s: VenueState, job: ShotWords, text: str, now: int) -> bool:
    t = s.table(job.table_id)
    shot = _find(t, job) if t else None
    if t is None or shot is None:
        return False
    shot.measured["ai"] = text
    if (
        t.game and t.game.shots and t.game.shots[-1].no == shot.no
    ):  # a line on the TV ticker only while it is current
        log_feed(s, now, "ai", f"{t.name} · {text}")
    return True


def _find(t: Any, job: ShotWords) -> Any:
    g = t.game
    if g is None or g.id != job.game_id:
        return None
    return next((x for x in g.shots if x.no == job.shot_no), None)


# ------------------------------------------------------------------ the background service
class Words:
    def __init__(
        self,
        client: OpenRouterClient,
        store: Store,
        publish: Callable[[], None],
        clock: Callable[[], int],
        *,
        workers: int = 2,
        max_pending: int = 8,
    ):
        self.client, self.store, self._publish, self._clock = client, store, publish, clock
        self.max_pending = max_pending
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="words")
        self._pending = 0
        self._cond = threading.Condition()
        self.dropped = 0

    @property
    def wanted(self) -> bool:
        """Worth building facts for: a model is configured and not sitting out a run of failures."""
        return self.client.available

    def after_shot(self, job: ShotWords) -> None:
        if job.tip_facts:
            self._submit(lambda: self._tip(job))
        if job.say_facts:
            self._submit(lambda: self._say(job))

    def drain(self, timeout: float = 10.0) -> bool:
        """Wait until nothing is pending (for tests and for shutting down)."""
        with self._cond:
            return self._cond.wait_for(lambda: self._pending == 0, timeout)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.client.close()

    # ------------------------------------------------------------------ jobs
    def _submit(self, fn: Callable[[], None]) -> None:
        with self._cond:
            if self._pending >= self.max_pending:
                self.dropped += 1
                return
            self._pending += 1
        try:
            self._pool.submit(self._run, fn)
        except RuntimeError:  # shut down
            self._done()

    def _run(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception:
            log.exception("could not write words for a shot")
        finally:
            self._done()

    def _done(self) -> None:
        with self._cond:
            self._pending -= 1
            self._cond.notify_all()

    def _tip(self, job: ShotWords) -> None:
        assert job.tip_facts
        text = write_tip(self.client, job.tip_facts)
        if not text:
            return
        with self.store.transaction() as venue:
            ok = attach_tip(venue, job, text)
        self._keep(job, "tip", text)
        if ok:
            self._publish()

    def _say(self, job: ShotWords) -> None:
        assert job.say_facts
        text = write_commentary(self.client, job.say_facts)
        if not text:
            return
        with self.store.transaction() as venue:
            ok = attach_commentary(venue, job, text, self._clock())
        self._keep(job, "say", text)
        if ok:
            self._publish()

    def _keep(self, job: ShotWords, key: str, text: str) -> None:
        if job.row_id is not None:
            self.store.add_words(job.row_id, **{key: text})
