from __future__ import annotations

import pytest

from loopool.vision.geometry import BALL_DIAMETER_CM, TABLE_PRESETS, TableSpec


@pytest.fixture
def table() -> TableSpec:
    return TableSpec.from_preset("7ft")


def test_presets_are_two_to_one_and_ordered_by_size():
    assert set(TABLE_PRESETS) == {"7ft", "8ft", "9ft"}
    sizes = [TABLE_PRESETS[k] for k in ("7ft", "8ft", "9ft")]
    assert sizes == sorted(sizes)
    for length, width in sizes:
        assert length / width == pytest.approx(2.0, abs=0.01)


def test_unknown_preset_and_odd_shapes_are_rejected():
    with pytest.raises(ValueError, match="unknown table size"):
        TableSpec.from_preset("10ft")
    with pytest.raises(ValueError, match="2:1"):
        TableSpec(100, 100)
    with pytest.raises(ValueError, match="positive"):
        TableSpec(-200, 100)


def test_corners_and_ball_size(table):
    assert table.corners == ((0, 0), (193.0, 0), (193.0, 96.5), (0, 96.5))
    assert table.ball_diameter == BALL_DIAMETER_CM
    assert table.ball_radius == pytest.approx(2.8575)


def test_six_pockets_in_the_uis_order(table):
    names = [p.name for p in table.pockets]
    assert names == ["top-left", "top-middle", "top-right", "bottom-left", "bottom-middle", "bottom-right"]
    assert [(p.x, p.y) for p in table.pockets] == [
        (0, 0),
        (96.5, 0),
        (193, 0),
        (0, 96.5),
        (96.5, 96.5),
        (193, 96.5),
    ]
    assert [p.index for p in table.pockets] == list(range(6))


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (0, 0, 0),
        (96.5, 0, 1),
        (193, 0, 2),
        (0, 96.5, 3),
        (96.5, 96.5, 4),
        (193, 96.5, 5),
        (5, 5, 0),  # inside the corner pocket's zone
        (96.5, 8, 1),  # 8 cm from the side pocket centre, radius is 9
        (96.5, 10, None),  # just outside
        (96.5, 48, None),  # the middle of the cloth
        (20, 20, None),
    ],
)
def test_pocket_zone_lookup(table, x, y, expected):
    assert table.pocket_at(x, y) == expected


def test_four_rails_face_into_the_table(table):
    rails = {r.name: r for r in table.rails}
    assert set(rails) == {"top", "right", "bottom", "left"}
    cx, cy = table.length / 2, table.width / 2
    assert rails["top"].distance(cx, cy) == pytest.approx(48.25)
    assert rails["bottom"].distance(cx, cy) == pytest.approx(48.25)
    assert rails["left"].distance(cx, cy) == pytest.approx(96.5)
    assert rails["right"].distance(cx, cy) == pytest.approx(96.5)
    # a point outside the table is on the wrong side of the rail it crossed
    assert rails["top"].distance(50, -3) == pytest.approx(-3)


def test_nearest_rail(table):
    rail, d = table.nearest_rail(5, 40)
    assert rail.name == "left" and d == pytest.approx(5)
    rail, d = table.nearest_rail(100, 90)
    assert rail.name == "bottom" and d == pytest.approx(6.5)


def test_inside_with_inset(table):
    assert table.inside(100, 50)
    assert not table.inside(-1, 50)
    assert table.inside(2, 50) and not table.inside(2, 50, inset=table.ball_radius)


def test_ui_units_match_the_apps_1000_by_500_canvas(table):
    assert table.to_ui(0, 0) == (0, 0)
    assert table.to_ui(193, 96.5) == pytest.approx((1000, 500))
    assert table.to_ui(96.5, 48.25) == pytest.approx((500, 250))
    # the ball radius the old UI draws (11 units) is a 5.715 cm ball on a 9 ft table; on 7 ft it is a bit bigger
    assert table.to_ui(table.ball_diameter, 0)[0] == pytest.approx(29.6, abs=0.1)
    x, y = table.from_ui(*table.to_ui(37.3, 12.1))
    assert (x, y) == pytest.approx((37.3, 12.1))
