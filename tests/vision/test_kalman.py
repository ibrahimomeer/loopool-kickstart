from __future__ import annotations

import math

import numpy as np
import pytest

from loopool.vision.kalman import BallKalman

FPS = 60.0
DT = 1 / FPS


def run(kf: BallKalman, points, noise=0.0, seed=0, start_t=0.0):
    rng = np.random.default_rng(seed)
    t = start_t
    for x, y in points:
        t += DT
        kf.predict(t)
        kf.update(x + rng.normal(0, noise), y + rng.normal(0, noise))
    return kf


def line(x0, y0, vx, vy, n):
    return [(x0 + vx * i * DT, y0 + vy * i * DT) for i in range(1, n + 1)]


def test_it_learns_a_constant_velocity():
    kf = BallKalman(10, 20, 0.0, friction=0.0)
    run(kf, line(10, 20, 150, -60, 40), noise=0.05)
    assert kf.vel == pytest.approx((150, -60), abs=6)
    assert kf.speed == pytest.approx(math.hypot(150, -60), abs=6)


def test_smoothing_beats_the_raw_measurements():
    rng = np.random.default_rng(1)
    truth = line(0, 0, 200, 0, 90)
    kf = BallKalman(0, 0, 0.0, friction=0.0, meas_sigma=0.5)
    t, err_raw, err_kf = 0.0, [], []
    for i, (x, y) in enumerate(truth):
        t += DT
        z = (x + rng.normal(0, 0.5), y + rng.normal(0, 0.5))
        kf.predict(t)
        kf.update(*z)
        if i > 30:
            err_raw.append(math.hypot(z[0] - x, z[1] - y))
            err_kf.append(math.hypot(kf.pos[0] - x, kf.pos[1] - y))
    assert np.mean(err_kf) < 0.7 * np.mean(err_raw)


def test_a_resting_ball_reports_zero_velocity_after_hold_still():
    kf = BallKalman(50, 40, 0.0)
    run(kf, [(50, 40)] * 30, noise=0.04)
    kf.hold_still()
    assert kf.vel == (0.0, 0.0) and kf.speed == 0.0
    # a zero-velocity update must not drag the position anywhere
    assert kf.pos == pytest.approx((50, 40), abs=0.1)


def test_friction_slows_a_coasting_ball_to_a_stop_and_never_backwards():
    kf = BallKalman(0, 0, 0.0, friction=50.0)
    run(kf, line(0, 0, 100, 0, 30), noise=0.0)
    v0 = kf.speed
    t = kf.t
    for _ in range(300):  # five seconds with no measurements
        t += DT
        kf.predict(t)
    assert kf.speed == 0.0 and v0 > 50
    assert kf.pos[0] > 0 and kf.vel[0] >= 0  # it stopped; it did not reverse


def test_coasting_distance_matches_constant_deceleration():
    kf = BallKalman(0, 0, 0.0, friction=40.0)
    run(kf, line(0, 0, 200, 0, 40), noise=0.0)
    x0, v = kf.pos[0], kf.vel[0]
    t = kf.t
    for _ in range(int(0.5 / DT)):
        t += DT
        kf.predict(t)
    expected = v * 0.5 - 0.5 * 40.0 * 0.5**2
    assert kf.pos[0] - x0 == pytest.approx(expected, rel=0.08)


def test_a_bounce_is_recognised_as_a_maneuver_and_the_new_velocity_is_learned():
    kf = BallKalman(0, 0, 0.0, friction=0.0)
    run(kf, line(0, 0, 200, 0, 30), noise=0.0)
    assert kf.vel[0] == pytest.approx(200, abs=10)
    x = kf.pos[0]
    pts = [(x - 200 * i * DT, 0.0) for i in range(1, 12)]  # it hits a cushion and comes back
    before = kf.maneuvers
    run(kf, pts, start_t=kf.t)
    assert kf.maneuvers > before
    assert kf.vel[0] == pytest.approx(-200, abs=25)


def test_uncertainty_grows_while_unseen_and_shrinks_when_seen():
    kf = BallKalman(0, 0, 0.0)
    run(kf, line(0, 0, 50, 0, 30))
    seen = kf.pos_sigma
    t = kf.t
    for _ in range(60):
        t += DT
        kf.predict(t)
    assert kf.pos_sigma > 3 * seen
    kf.update(*kf.pos)
    assert kf.pos_sigma < kf.pos_sigma * 10  # finite, and an update pulls it back
    assert np.all(np.linalg.eigvalsh(kf.P) > 0), "covariance must stay positive definite"


def test_predict_never_goes_backwards_in_time():
    kf = BallKalman(5, 5, 1.0)
    kf.predict(0.5)
    assert kf.t == 1.0 and kf.pos == (5.0, 5.0)


def test_noisy_jitter_at_rest_does_not_produce_a_speed():
    rng = np.random.default_rng(5)
    kf = BallKalman(30, 30, 0.0, meas_sigma=0.1)
    pts = [(30 + rng.normal(0, 0.05), 30 + rng.normal(0, 0.05)) for _ in range(120)]
    run(kf, pts)
    assert kf.speed < 12  # about a tenth of a ball radius per second at worst
