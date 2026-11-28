from __future__ import annotations

import pytest

from loopool.vision.ballid import BallLabel
from loopool.vision.identity import CUE, Evidence, IdentityBook, identities_for


def lab(kind, colour=None, white=0.0, conf=0.8, number=None):
    return BallLabel(kind, number, colour, conf, white, 0.0)


def ev(*labels, n=1):
    e = Evidence()
    for _ in range(n):
        for lb in labels:
            e.add(lb)
    return e


BOOK = IdentityBook(identities_for("8-ball"))


def test_identities_per_game():
    assert identities_for("8-ball") == list(range(16))
    assert identities_for("9-ball") == list(range(10))
    assert identities_for("10-ball") == list(range(11))


def test_a_cue_ball_and_an_eight_are_recognised():
    out = BOOK.assign({1: ev(lab("cue", "white", 0.94), n=20), 2: ev(lab("eight", "black"), n=20)})
    assert out[1][0] == CUE and out[2][0] == 8


def test_colour_and_solid_stripe_give_the_number():
    out = BOOK.assign(
        {
            1: ev(lab("solid", "yellow", 0.02), n=20),
            2: ev(lab("stripe", "blue", 0.5), n=20),
            3: ev(lab("solid", "green", 0.03), n=20),
        }
    )
    assert out[1][0] == 1 and out[2][0] == 10 and out[3][0] == 6


def test_two_balls_of_one_colour_split_between_solid_and_stripe_by_how_much_white_each_showed():
    """Both look 'red'. The one that ever showed a clear white band is the 11, the other the 3, whatever its
    single-frame guess said."""
    a = ev(lab("solid", "red", 0.12, conf=0.6), n=20)  # a number disc at the rim
    b = ev(lab("stripe", "red", 0.56), n=20)
    out = BOOK.assign({10: a, 11: b})
    assert out[10][0] == 3 and out[11][0] == 11
    # even if the solid's single-frame call was 'stripe'
    a2 = ev(lab("stripe", "red", 0.13, conf=0.4), n=20)
    out = BOOK.assign({10: a2, 11: b})
    assert out[10][0] == 3 and out[11][0] == 11


def test_a_stripe_that_looks_like_the_cue_ball_does_not_get_a_second_cue_identity():
    cue = ev(lab("cue", "white", 0.95, conf=0.82), n=30)
    lookalike = ev(lab("cue", "white", 0.93, conf=0.78), n=30)
    out = BOOK.assign({1: cue, 2: lookalike})
    assert [v[0] for v in out.values()].count(CUE) == 1
    assert out[1][0] == CUE  # the better cue match keeps it
    assert out[2][0] is None  # nothing else fits, so it is left unknown rather than mislabelled


def test_hint_decides_a_tie_between_two_cue_lookalikes():
    a = ev(lab("cue", "white", 0.95, conf=0.78), n=30)
    b = ev(lab("cue", "white", 0.95, conf=0.78), n=30)
    b.hint(CUE)  # e.g. "this one was the first to move at the shot start"
    out = BOOK.assign({1: a, 2: b})
    assert out[2][0] == CUE and out[1][0] is None


def test_a_band_needs_several_frames_to_prove_a_stripe():
    e = Evidence()
    e.add(lab("stripe", "purple", 0.45))  # one frame, maybe a neighbour's white ball
    assert e.stripe_probability() < 0.97
    for _ in range(6):
        e.add(lab("stripe", "purple", 0.45))
    assert e.stripe_probability() == pytest.approx(0.97)


def test_a_solid_cannot_be_proved_only_suspected():
    e = ev(lab("solid", "purple", 0.03), n=100)
    assert e.stripe_probability() < 0.2  # leans solid
    assert e.stripe_probability() > 0.03  # but never certain


def test_unknown_labels_add_nothing_and_a_ball_with_no_evidence_gets_no_identity():
    e = Evidence()
    e.add(lab("unknown"))
    e.add(None)
    assert e.weight == 0
    out = BOOK.assign({1: e})
    assert out[1] == (None, 0.0)


def test_identities_are_unique_even_when_evidence_is_identical():
    same = lambda: ev(lab("solid", "orange", 0.02), n=10)  # noqa: E731
    out = BOOK.assign({1: same(), 2: same(), 3: same()})
    ids = [v[0] for v in out.values() if v[0] is not None]
    assert len(ids) == len(set(ids))


def test_only_identities_in_the_game_are_assigned():
    nine = IdentityBook(identities_for("9-ball"))
    out = nine.assign({1: ev(lab("stripe", "blue", 0.5), n=10)})  # a 10 does not exist in 9-ball
    assert out[1][0] is None or out[1][0] <= 9


def test_pink_set_numbers():
    book = IdentityBook(identities_for("8-ball"), ball_set="pink")
    out = book.assign({1: ev(lab("solid", "purple", 0.03), n=10), 2: ev(lab("solid", "orange", 0.03), n=10)})
    assert out[1][0] == 5 and out[2][0] == 7


def test_merging_evidence_adds_it_up():
    a, b = ev(lab("solid", "green", 0.03), n=5), ev(lab("stripe", "green", 0.5), n=6)
    a.merge_from(b)
    assert a.colour_w["green"] == pytest.approx(5 * 0.8 + 6 * 0.8)
    assert a.band_frames == 6 and a.stripe_probability() == pytest.approx(0.97)


def test_confidence_drops_when_the_runner_up_is_close():
    sure = ev(lab("solid", "yellow", 0.02), n=20)
    unsure = Evidence()
    for _ in range(10):
        unsure.add(lab("solid", "yellow", 0.1, conf=0.5))
        unsure.add(lab("stripe", "yellow", 0.15, conf=0.5))
    s = BOOK.assign({1: sure})[1][1]
    u = BOOK.assign({1: unsure})[1][1]
    assert s > u


def test_a_ball_with_no_evidence_of_its_own_is_named_by_elimination():
    """Everything else is accounted for and one identity is left: the unknown ball is that one."""
    cue = ev(lab("cue", "white", 0.95, conf=0.82), n=30)
    twin = ev(lab("cue", "white", 0.93, conf=0.78), n=30)  # a stripe showing only its white cap
    small = IdentityBook([0, 1, 2, 15])
    out = small.assign(
        {1: cue, 2: ev(lab("solid", "yellow", 0.02), n=20), 3: ev(lab("solid", "blue", 0.04), n=20), 4: twin}
    )
    assert out[4][0] == 15 and out[4][1] == pytest.approx(0.3)  # 0, 1, 2 are taken; 15 is all that is left


def test_elimination_respects_the_potted_list_and_needs_exactly_one_candidate():
    cue = ev(lab("cue", "white", 0.95, conf=0.82), n=30)
    twin = ev(lab("cue", "white", 0.93, conf=0.78), n=30)
    book = IdentityBook([0, 1, 14, 15])
    base = {1: cue, 2: ev(lab("solid", "yellow", 0.02), n=20), 3: twin}
    assert book.assign(base)[3][0] is None  # two identities (14, 15) unaccounted for: cannot tell which
    assert book.assign(base, absent={14})[3][0] == 15  # the 14 is known to be potted
    assert book.assign(base, absent={14, 15})[3][0] is None  # nothing left for it


def test_elimination_ignores_balls_seen_too_briefly():
    cue = ev(lab("cue", "white", 0.95, conf=0.82), n=30)
    fleeting = Evidence()
    fleeting.add(lab("cue", "white", 0.9))
    book = IdentityBook([0, 15])
    assert book.assign({1: cue, 2: fleeting})[2][0] is None
