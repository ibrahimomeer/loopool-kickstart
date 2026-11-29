"""Tips and commentary after a shot: written in the background, attached to the right shot, and never in the way."""

from __future__ import annotations

import threading
import time

import httpx

from loopool.camera.apply import apply_shot_record
from loopool.llm import tips
from loopool.llm.words import ShotWords, Words, attach_commentary, attach_tip

from ..camera.test_camera import CAL, one_record, runtime, start_game, table1
from .helpers import FakeModel, client, down, give_words, reply


def by_role(answers: dict[str, str]):
    """A model that writes a tip for the coach prompt and a line for the commentator prompt."""

    def answer(body):
        system = body["messages"][0]["content"]
        return answers["tip" if "coach" in system else "say"]

    return answer


def game_ready(tmp_path, model, **kw):
    rt = runtime(tmp_path)
    start_game(rt)
    words = give_words(rt, client(model), **kw)
    return rt, words


def test_a_shot_gets_a_tip_and_a_commentary_line_attached_to_it(tmp_path):
    model = FakeModel(
        by_role({"tip": "Nice pot: keep the stroke smooth.", "say": "Lee drops the 1 and shoots on."})
    )
    rt, words = game_ready(tmp_path, model)
    seen = rt.hub.version
    applied = apply_shot_record(rt, "T1", one_record(), CAL)
    assert applied.kind == "game" and words.drain(5)
    g = table1(rt).game
    shot = g.shots[0]
    assert shot.measured["tip"] == "Nice pot: keep the stroke smooth."
    assert shot.measured["ai"] == "Lee drops the 1 and shoots on."
    feed = rt.store.read().feed
    assert feed[-1]["kind"] == "ai" and feed[-1]["text"] == "Table 1 · Lee drops the 1 and shoots on."
    pub = rt.state()["tables"][0]["game"]["shots"][-1]  # what the old UI reads: shot.tip and shot.ai
    assert pub["tip"] == shot.measured["tip"] and pub["ai"] == shot.measured["ai"]
    assert rt.hub.version >= seen + 3  # the shot, then each piece of words, told the screens
    row = rt.store.shots("T1")[0]
    assert row["record"]["words"] == {"tip": shot.measured["tip"], "say": shot.measured["ai"]}


def test_the_model_is_given_the_facts_not_the_whole_game(tmp_path):
    model = FakeModel("ok")
    rt, words = game_ready(tmp_path, model)
    apply_shot_record(rt, "T1", one_record(), CAL)
    words.drain(5)
    users = model.users()
    assert len(users) == 2
    tip_user = next(u for u in users if u.startswith("Shooter: Lee. Game: 8-ball."))
    say_user = next(u for u in users if u.startswith("Table: Table 1"))
    assert "Balls potted: the 1-ball." in tip_user and "Balls potted on this shot: the 1-ball" in say_user
    assert all("@" not in u and "sk-" not in u for u in users)  # no email addresses, no keys


def test_a_practice_shot_gets_a_tip_but_no_commentary(tmp_path):
    model = FakeModel(by_role({"tip": "Good practice shot.", "say": "SHOULD NOT BE ASKED"}))
    rt = runtime(tmp_path)
    words = give_words(rt, client(model))
    applied = apply_shot_record(rt, "T1", one_record(), CAL)
    assert applied.kind == "practice" and words.drain(5)
    assert table1(rt).practice["tip"] == "Good practice shot."
    assert len(model.requests) == 1 and "coach" in model.systems()[0]
    assert "Shooter: The player." in model.users()[0]
    assert rt.store.read().feed == []


def test_no_model_configured_changes_nothing(tmp_path):
    rt = runtime(tmp_path)
    start_game(rt)
    assert rt.words is None
    apply_shot_record(rt, "T1", one_record(), CAL)
    shot = table1(rt).game.shots[0]
    assert "tip" not in shot.measured and "ai" not in shot.measured


def test_a_dead_model_leaves_the_shot_exactly_as_it_was(tmp_path):
    rt = runtime(tmp_path)
    start_game(rt)
    words = give_words(rt, down())
    apply_shot_record(rt, "T1", one_record(), CAL)
    assert words.drain(5)
    shot = table1(rt).game.shots[0]
    assert "tip" not in shot.measured and "ai" not in shot.measured
    assert all(f["kind"] != "ai" for f in rt.store.read().feed)
    assert "words" not in rt.store.shots("T1")[0]["record"]


def test_garbage_from_the_model_is_not_attached(tmp_path):
    for junk in ("", "   ", "***", None):
        rt = runtime(tmp_path)
        start_game(rt)
        words = give_words(rt, client(lambda r, junk=junk: reply(junk)))
        apply_shot_record(rt, "T1", one_record(), CAL)
        assert words.drain(5)
        assert "tip" not in table1(rt).game.shots[0].measured


def test_a_slow_model_does_not_hold_up_the_shot(tmp_path):
    release = threading.Event()

    def slow(request):
        release.wait(10)
        return reply("Late but fine.")

    rt = runtime(tmp_path)
    start_game(rt)
    words = give_words(rt, client(slow))
    t0 = time.monotonic()
    applied = apply_shot_record(rt, "T1", one_record(), CAL)
    assert applied.kind == "game" and time.monotonic() - t0 < 2.0
    shot = table1(rt).game.shots[0]
    assert "tip" not in shot.measured  # decided and shown first, words later
    assert not words.drain(0.1)  # still waiting on the model
    release.set()
    assert words.drain(5)
    assert table1(rt).game.shots[0].measured["tip"] == "Late but fine."


def test_words_for_a_shot_that_was_undone_are_dropped(tmp_path):
    release = threading.Event()

    def slow(request):
        release.wait(10)
        return reply("Too late.")

    rt = runtime(tmp_path)
    start_game(rt)
    words = give_words(rt, client(slow))
    apply_shot_record(rt, "T1", one_record(), CAL)
    assert rt.perform("undo", {"table": "T1"}).ok and table1(rt).game.shots == []
    release.set()
    assert words.drain(5)
    assert table1(rt).game.shots == [] and rt.store.read().feed[-1]["kind"] != "ai"


def test_words_for_a_game_that_was_replaced_do_not_land_on_the_new_one(tmp_path):
    release = threading.Event()

    def echo_the_shooter(body):
        release.wait(10)
        user = body["messages"][-1]["content"]
        return "words about " + next(line for line in user.splitlines() if line.startswith("Shooter:"))

    rt, words = game_ready(tmp_path, FakeModel(echo_the_shooter))
    apply_shot_record(rt, "T1", one_record(), CAL)  # Lee's shot in the first game
    assert rt.perform("start_match", {"table": "T1", "players": "Ana, Bo", "gameType": "8", "force": "1"}).ok
    apply_shot_record(rt, "T1", one_record(), CAL)  # the new game's own shot 1
    release.set()
    assert words.drain(5)
    (shot,) = table1(rt).game.shots
    assert "Lee" not in shot.measured["ai"] and ("Ana" in shot.measured["ai"] or "Bo" in shot.measured["ai"])
    assert "Lee" not in shot.measured["tip"]


def test_words_that_arrive_after_a_newer_shot_stay_on_their_shot_and_stay_off_the_ticker(tmp_path):
    release = threading.Event()
    model = FakeModel(lambda body: (release.wait(10), "Shot one commentary.")[1])
    rt, words = game_ready(tmp_path, model)
    apply_shot_record(rt, "T1", one_record(), CAL)
    rt.perform("shot", {"table": "T1", "event": '{"potted": [], "firstContact": 3}'})  # shot 2, by hand
    release.set()
    assert words.drain(5)
    g = table1(rt).game
    assert g.shots[0].measured["ai"] == "Shot one commentary." and "ai" not in g.shots[1].measured
    assert all(f["kind"] != "ai" for f in rt.store.read().feed)  # shot 2 is the news now


def test_when_the_model_is_slower_than_the_game_the_backlog_is_dropped_not_shown_late():
    release = threading.Event()
    seen = []

    def slow(request):
        seen.append(1)
        release.wait(10)
        return reply("late")

    from ..camera.test_camera import Store  # the in-memory store type used across the tests

    store = Store("sqlite://")
    words = Words(client(slow), store, lambda: None, lambda: 0, workers=1, max_pending=3)
    job = ShotWords("T1", "g", 1, None, None, "facts", None)
    for _ in range(10):
        words.after_shot(job)
    assert words.dropped == 7
    release.set()
    assert words.drain(5)
    assert len(seen) == 3


def test_a_model_in_a_run_of_failures_is_not_asked_for_facts_at_all(tmp_path):
    rt = runtime(tmp_path)
    start_game(rt)
    words = give_words(rt, client(lambda r: httpx.Response(500), failures_to_open=2, cooldown_s=999))
    for _ in range(3):  # the first two fail and open the breaker; the third is not even prepared
        words.after_shot(ShotWords("T1", "x", 1, None, None, "facts", None))
        words.drain(5)
    assert not words.wanted
    built = []
    orig = tips.tip_facts
    tips.tip_facts = lambda *a, **k: built.append(1) or orig(*a, **k)  # type: ignore[assignment]
    try:
        apply_shot_record(rt, "T1", one_record(), CAL)
    finally:
        tips.tip_facts = orig
    assert built == []


def test_a_failure_while_preparing_the_words_never_breaks_the_shot(tmp_path, monkeypatch):
    rt, words = game_ready(tmp_path, FakeModel("fine"))

    def broken(*a, **k):
        raise ValueError("a bug in the facts")

    monkeypatch.setattr(tips, "tip_facts", broken)
    applied = apply_shot_record(rt, "T1", one_record(), CAL)
    assert applied.kind == "game" and table1(rt).game.shots[0].potted == [1]
    assert words.drain(5) and "tip" not in table1(rt).game.shots[0].measured


def test_after_shutdown_asking_for_words_is_quietly_ignored(tmp_path):
    rt, words = game_ready(tmp_path, FakeModel("fine"))
    words.close()
    words.after_shot(ShotWords("T1", "g", 1, None, None, "facts", "facts"))  # must not raise
    assert words.drain(1)


def test_the_attach_functions_touch_only_the_words(tmp_path):
    rt = runtime(tmp_path)
    start_game(rt)
    apply_shot_record(rt, "T1", one_record(), CAL)
    venue = rt.store.read()
    before = venue.to_dict()
    g = venue.table("T1").game
    job = ShotWords("T1", g.id, 1, None, None, None, None)
    assert attach_tip(venue, job, "T") and attach_commentary(venue, job, "C", 5)
    after = venue.to_dict()
    changed = {k for k in after if after[k] != before[k]}
    assert changed == {"tables", "feed"}
    shot_before = before["tables"][0]["game"]["shots"][0]
    shot_after = after["tables"][0]["game"]["shots"][0]
    assert {
        k for k in shot_after["measured"] if shot_after["measured"][k] != shot_before["measured"].get(k)
    } == {"tip", "ai"}
    assert {k for k in shot_after if k != "measured" and shot_after[k] != shot_before[k]} == set()
    assert after["feed"][:-1] == before["feed"] and after["feed"][-1]["kind"] == "ai"
