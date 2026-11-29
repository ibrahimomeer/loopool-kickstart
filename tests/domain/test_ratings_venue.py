"""Glicko-2 in the venue: a rated game moves both players, an unrated one moves nobody, time away is counted, undo puts
everything back exactly, and the screens get the rounded rating, the provisional mark and the win chances."""

from __future__ import annotations

import pytest

from loopool.domain.actions import handle
from loopool.domain.public_state import public_state
from loopool.domain.rules.types import RuleOptions, Shot
from loopool.domain.state import new_venue_state
from loopool.ratings import glicko2 as gl
from loopool.ratings.glicko2 import GlickoConfig, Rating
from loopool.ratings.system import Glicko2System

NOW = 1_700_000_000_000
DAY = 86_400_000


def rating_of(s, name):
    p = next(p for p in s.players.values() if p.name == name)
    return Rating(p.rating, p.rd, p.vol)


def play(s, winner, loser, at, table="T1", force=True):
    """Staff start a match between the two and end it with `winner` winning."""
    p = {"table": table, "players": f"{winner}, {loser}"}
    if force:
        p["force"] = "1"
    assert handle(s, "start_match", p, at).ok
    out = handle(s, "end_match", {"table": table, "winner": winner}, at + 1000)
    assert out.ok, out.response
    return out


def player(s, name):
    return next(p for p in s.players.values() if p.name == name)


def state_numbers(s):
    return {p.name: (p.rating, p.rd, p.vol, p.rated_at, p.w, p.l) for p in s.players.values()}


# ------------------------------------------------------------------ a game
def test_a_rated_game_between_two_new_players_is_glicko_2_to_the_letter():
    s = new_venue_state()
    play(s, "Lee", "Sam", NOW)
    want_w, want_l = gl.rate_game(Rating(), Rating())
    assert rating_of(s, "Lee") == want_w and rating_of(s, "Sam") == want_l
    lee = player(s, "Lee")
    assert (lee.w, lee.l, lee.rated_at) == (1, 0, NOW + 1000) and player(s, "Sam").l == 1


def test_new_players_start_at_1500_350_and_0_06_and_are_provisional():
    s = new_venue_state()
    handle(s, "join", {"name": "Ann", "gameType": "8-ball"}, NOW)
    p = player(s, "Ann")
    assert (p.rating, p.rd, p.vol, p.rated_at) == (1500, 350, 0.06, None)
    me = handle(s, "state", {"ticket": "A102"}, NOW).response["me"]
    assert me["rating"] == 1500 and me["provisional"] is True and me["rd"] == 350


def test_the_screens_get_rounded_ratings_and_the_changes_are_whole_points_that_add_up():
    s = new_venue_state()
    out = play(s, "Lee", "Sam", NOW)
    board = {r["name"]: r for r in out.response["leaderboard"]}
    assert board["Lee"]["rating"] == 1662 and board["Sam"]["rating"] == 1338
    assert (
        isinstance(board["Lee"]["rating"], int) and board["Lee"]["provisional"] and board["Lee"]["rd"] == 290
    )
    h = out.response["recent"][0]
    assert (h["delta"], h["lossDelta"]) == (162, -162) and h["rated"]
    assert [r["name"] for r in out.response["leaderboard"]] == ["Lee", "Sam"]  # best first


def test_the_old_margin_and_shot_score_bonuses_are_gone():
    """The old Elo paid more for a win with many balls left for the loser and nudged by average shot scores. Glicko-2 only
    knows who won: a close game and a hammering give the same change."""
    plain = new_venue_state()
    play(plain, "Lee", "Sam", NOW)

    rich = new_venue_state()
    handle(rich, "start_match", {"table": "T1", "players": "Lee, Sam"}, NOW)
    g = rich.table("T1").game
    g.groups = {"champ": "stripes", "challenger": "solids"}
    g.on_table = [1, 2, 3, 4, 5, 6, 7, 8]  # the loser (stripes: the champ is Sam) has nothing potted ...
    for side, score in (("challenger", 100), ("champ", 0)):  # ... and Lee shot brilliantly, Sam badly
        g.shots.append(
            Shot(len(g.shots) + 1, side, "x", [], None, False, [], [], NOW, None, measured={"score": score})
        )
    handle(rich, "end_match", {"table": "T1", "winner": "Lee"}, NOW + 1000)
    assert rating_of(rich, "Lee") == rating_of(plain, "Lee") and rating_of(rich, "Sam") == rating_of(
        plain, "Sam"
    )


def test_an_unrated_table_moves_nothing_and_counts_nothing():
    s = new_venue_state()
    play(s, "Kim", "Pat", NOW, table="T3")
    for n in ("Kim", "Pat"):
        p = player(s, n)
        assert (p.rating, p.rd, p.vol, p.rated_at, p.w, p.l) == (1500, 350, 0.06, None, 0, 0)


# ------------------------------------------------------------------ the next game, days later
def test_time_away_inflates_rd_before_the_next_game_by_the_configured_period():
    s = new_venue_state()
    play(s, "Lee", "Sam", NOW)
    lee0, sam0 = rating_of(s, "Lee"), rating_of(s, "Sam")
    play(s, "Sam", "Lee", NOW + 10 * DAY)  # ten days (and nothing else) after the first game ended
    want_sam, want_lee = gl.rate_game(sam0, lee0, 10.0, 10.0)
    got_sam, got_lee = rating_of(s, "Sam"), rating_of(s, "Lee")
    assert got_sam.rating == pytest.approx(want_sam.rating) and got_sam.rd == pytest.approx(want_sam.rd)
    assert got_lee.rating == pytest.approx(want_lee.rating) and got_lee.rd == pytest.approx(want_lee.rd)
    # and without the absence the same game would have been rated differently
    no_gap_sam, _ = gl.rate_game(sam0, lee0, 0.0, 0.0)
    assert no_gap_sam.rating != pytest.approx(want_sam.rating, abs=0.01)


def test_a_longer_rating_period_means_less_inflation_for_the_same_absence():
    gains = []
    for days in (1, 7):
        s, opts = new_venue_state(), RuleOptions(ratings=Glicko2System(GlickoConfig(period_days=days)))
        handle(s, "start_match", {"table": "T1", "players": "Lee, Sam"}, NOW, opts)
        handle(s, "end_match", {"table": "T1", "winner": "Lee"}, NOW + 1000, opts)
        for p in s.players.values():
            p.rd = 60.0  # established, so the inflation shows
        before = player(s, "Lee").rating
        handle(s, "start_match", {"table": "T1", "players": "Lee, Sam", "force": "1"}, NOW + 40 * DAY, opts)
        handle(s, "end_match", {"table": "T1", "winner": "Lee"}, NOW + 40 * DAY + 1000, opts)
        gains.append(player(s, "Lee").rating - before)
    one_day, a_week = gains
    assert (
        one_day > a_week > 0
    )  # forty one-day periods away make Lee's result count for more than five week-long ones


def test_a_rating_you_have_not_used_for_a_long_time_is_provisional_again_on_the_screens():
    s = new_venue_state()
    for i in range(14):
        play(s, "Lee", "Sam", NOW + i * 10_000)
        play(s, "Sam", "Lee", NOW + i * 10_000 + 5000)
    soon = public_state(s, NOW + 200_000)
    assert not any(r["provisional"] for r in soon["leaderboard"])
    assert all(r["rd"] < 110 for r in soon["leaderboard"])
    later = public_state(s, NOW + 400 * DAY)  # more than a year on
    assert all(r["provisional"] and r["rd"] > 110 for r in later["leaderboard"])
    assert all(
        r["rating"] == soon_r["rating"]
        for r, soon_r in zip(later["leaderboard"], soon["leaderboard"], strict=True)
    )


def test_a_new_player_stops_being_provisional_after_about_ten_rated_games():
    s = new_venue_state()
    play(s, "Vet", "Fill", NOW)  # give Vet an opponent history
    n, at = 0, NOW
    while True:
        at += 600_000
        play(s, "New" if n % 2 else "Vet", "Vet" if n % 2 else "New", at)
        n += 1
        row = next(r for r in public_state(s, at + 2000)["leaderboard"] if r["name"] == "New")
        if not row["provisional"]:
            break
        assert n < 40
    assert 5 <= n <= 20


# ------------------------------------------------------------------ undo
def test_undoing_a_finished_game_restores_rating_rd_volatility_and_everything_else_exactly():
    s = new_venue_state()
    play(s, "Lee", "Sam", NOW)
    before = state_numbers(s)
    history_before = [dict(h) for h in s.history]
    play(s, "Sam", "Lee", NOW + 3 * DAY)
    assert state_numbers(s) != before
    out = handle(s, "undo", {"table": "T1"}, NOW + 3 * DAY + 5000)
    assert out.ok
    assert state_numbers(s) == before  # exact: floats and the last-game time, wins and losses
    assert s.history == history_before and s.finished == 1


def test_undoing_both_games_gets_back_to_new_players():
    s = new_venue_state()
    play(s, "Lee", "Sam", NOW)
    play(s, "Sam", "Lee", NOW + DAY)
    assert handle(s, "undo", {"table": "T1"}, NOW + DAY + 5000).ok  # the second finished game
    assert handle(s, "undo", {"table": "T1"}, NOW + DAY + 6000).ok  # the start of the second game
    assert handle(s, "undo", {"table": "T1"}, NOW + DAY + 7000).ok  # the first finished game
    for n in ("Lee", "Sam"):
        p = player(s, n)
        assert (p.rating, p.rd, p.vol, p.rated_at, p.w, p.l) == (1500, 350, 0.06, None, 0, 0)


# ------------------------------------------------------------------ win chances
def table_odds(s, now):
    return next(t for t in public_state(s, now)["tables"] if t["id"] == "T1")["winProb"]


def test_win_chances_show_once_both_seats_are_taken_and_follow_the_ratings():
    s = new_venue_state()
    assert table_odds(s, NOW) is None
    handle(s, "start_match", {"table": "T1", "players": "Lee, Sam"}, NOW)
    assert table_odds(s, NOW + 1) == {"champ": 50, "challenger": 50}  # two unknowns
    handle(s, "end_match", {"table": "T1", "winner": "Lee"}, NOW + 1000)
    handle(s, "start_match", {"table": "T1", "players": "Lee, Sam", "force": "1"}, NOW + 2000)
    odds = table_odds(s, NOW + 3000)
    champ_is_lee = s.table("T1").champ.name == "Lee"
    lee, sam = (odds["champ"], odds["challenger"]) if champ_is_lee else (odds["challenger"], odds["champ"])
    assert lee + sam == 100 and lee > 50 > sam
    assert lee < 85  # two uncertain ratings: a favourite, not a certainty
