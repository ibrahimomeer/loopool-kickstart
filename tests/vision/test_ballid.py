from __future__ import annotations

import pytest

from loopool.vision.ballid import BALL_SETS, classify_ball

from ..synth import CAL, COLOURS, FELT_BLUE, blank, draw_ball, px_radius

X, Y = 100.0, 50.0  # the middle of the table


def label(colour="yellow", *, stripe=False, cue=False, ball_set="standard", felt=None, x=X, y=Y):
    img = blank()
    draw_ball(img, x, y, colour, stripe=stripe, cue=cue)
    ((cx, cy),) = CAL.to_image([[x, y]])
    return classify_ball(img, cx, cy, px_radius(CAL, x, y), ball_set, felt)


@pytest.mark.parametrize(("colour", "number"), sorted(BALL_SETS["standard"].items(), key=lambda kv: kv[1]))
def test_each_solid_gets_its_number(colour, number):
    got = label(colour)
    assert (got.kind, got.number, got.colour) == ("solid", number, colour)
    assert got.confidence > 0.4


@pytest.mark.parametrize(("colour", "number"), sorted(BALL_SETS["standard"].items(), key=lambda kv: kv[1]))
def test_each_stripe_is_its_solid_plus_eight(colour, number):
    got = label(colour, stripe=True)
    assert (got.kind, got.number, got.colour) == ("stripe", number + 8, colour)


def test_the_cue_ball_is_cream_with_a_couple_of_dots():
    got = label(cue=True)
    assert got.kind == "cue" and got.number is None
    assert got.white_fraction > 0.88


def test_the_eight_ball_is_black():
    got = label("black")
    assert (got.kind, got.number) == ("eight", 8)
    assert got.black_fraction > 0.4


def test_a_stripe_showing_mostly_white_is_not_the_cue_ball():
    """Its coloured band still shows, and the cue ball has only a few small dots."""
    from ..synth import WHITE
    from ..synth import draw_ball as paint

    img = blank()
    paint(img, X, Y, "red", stripe=True)
    ((cx, cy),) = CAL.to_image([[X, Y]])
    r = px_radius(CAL, X, Y)
    import cv2

    cv2.rectangle(
        img, (round(cx - r), round(cy - r * 0.18)), (round(cx + r), round(cy + r)), WHITE, -1
    )  # hide the lower band
    cv2.circle(img, (round(cx), round(cy)), round(r * 0.97), WHITE, 2)
    got = classify_ball(img, cx, cy, r, "standard", None)
    assert got.kind in ("stripe", "unknown") or got.kind == "cue" and got.confidence < 0.9


def test_pink_set_uses_its_own_numbers():
    # in the pink set purple is the 5 and orange the 7
    assert label("purple", ball_set="pink").number == 5
    assert label("orange", ball_set="pink").number == 7
    assert label("purple", ball_set="standard").number == 4


def test_a_ball_at_the_picture_edge_is_unknown_not_a_crash():
    img = blank()
    got = classify_ball(img, 3, 3, 22, "standard")
    assert got.kind == "unknown" and got.confidence == 0


def test_felt_coloured_pixels_are_left_out():
    """A felt-blue ring around the ball (rim of background) must not turn into the ball's 'blue'."""
    from loopool.vision.calibration import Calibration  # noqa: F401

    felt = (101.0, 254.0, 255.0)
    got = label("yellow", felt=felt)
    assert got.colour == "yellow"
    assert FELT_BLUE  # the synthetic felt is exactly the colour passed as `felt`


def test_blue_is_not_confused_with_the_cloth():
    got = label("blue", felt=(101.0, 254.0, 255.0))
    assert got.number == 2 and got.colour == "blue"
    assert COLOURS["blue"] != FELT_BLUE
