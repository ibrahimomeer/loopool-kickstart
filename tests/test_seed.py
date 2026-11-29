"""The demo seeder: made-up data through the app's own actions, never on its own, never over a venue that has players."""

from __future__ import annotations

from loopool.db.store import Store
from loopool.domain.public_state import public_state
from loopool.seed import PROFILE, RESULTS, WAITING, main, seed

NOW = 1_700_000_000_000


def test_the_seeded_venue_has_a_bar_an_event_rated_players_a_queue_and_a_game_on():
    s = seed(Store("sqlite://"), NOW)
    assert s.venue["name"] == PROFILE["name"] and s.venue["open"] and len(s.events) == 1
    names = {p.name for p in s.players.values()}
    assert names == {"Sam", "Lee", "Ana", "Bo", "Cy", *WAITING}
    rated = [p for p in s.players.values() if p.w + p.l]
    assert len(rated) == 5 and sum(p.w for p in rated) == len(RESULTS) == sum(p.l for p in rated)
    top = sorted(s.players.values(), key=lambda p: -p.rating)[0]
    assert top.name == "Sam" and top.rating > 1500 > min(p.rating for p in rated)
    assert [q.name for q in s.queue if q.status == "waiting"] == WAITING
    t1 = s.table("T1")
    assert t1.game and {t1.champ.name, t1.challenger.name} == {"Sam", "Ana"}


def test_it_looks_like_a_real_evening_to_every_screen():
    s = seed(Store("sqlite://"), NOW)
    pub = public_state(s, NOW)
    assert len(pub["leaderboard"]) == 8 and pub["leaderboard"][0]["name"] == "Sam"
    assert len(pub["recent"]) == 6 and pub["queue"] and pub["events"][0]["title"].startswith("Thursday")
    assert all(r["at"] < NOW for r in s.history)  # the results are in the past


def test_the_command_refuses_a_venue_that_already_has_players_unless_told_to_start_over(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/venue.db")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from loopool.config import get_settings

    get_settings.cache_clear()
    try:
        assert main([]) == 0 and "Seeded 8 players" in capsys.readouterr().out
        assert main([]) == 1 and "--reset" in capsys.readouterr().out
        assert main(["--reset"]) == 0 and "Seeded 8 players" in capsys.readouterr().out
    finally:
        get_settings.cache_clear()
