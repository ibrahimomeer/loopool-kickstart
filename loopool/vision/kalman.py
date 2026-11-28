"""A Kalman filter for one ball: smoothed position and velocity (cm and cm/s) in table coordinates.

State is [x, y, vx, vy] with a constant-velocity model, plus three things that make it suit a pool ball:

  * Rolling friction. During prediction the speed decays at `friction` cm/s^2, so a ball being coasted through
    an occlusion slows and stops instead of sailing across the table.
  * Maneuvers. A collision or cushion changes a ball's velocity in an instant, which a constant-velocity model
    cannot follow. When a measurement is far outside what was predicted, the velocity uncertainty is reset so
    the filter re-learns the new velocity from the next measurements.
  * Rest. A ball that is not moving is reported as exactly zero velocity (a zero-velocity update), not as a
    few cm/s of noise. Phase 4 decides "all balls are still" from this.
"""

from __future__ import annotations

import math

import numpy as np

CHI2_99_2DOF = 9.21  # an innovation beyond this is a 1-in-100 surprise for a ball that kept its course


class BallKalman:
    def __init__(
        self,
        x: float,
        y: float,
        t: float,
        *,
        meas_sigma: float = 0.25,  # cm: detector noise (0.04 cm at rest, more when the ball is blurred)
        accel_sigma: float = 120.0,  # cm/s^2: how much the velocity may wander between frames
        v0_sigma: float = 150.0,  # cm/s: a newborn track knows nothing about its velocity
        friction: float = 20.0,  # cm/s^2: rolling-resistance deceleration used in prediction
    ):
        self.t = t
        self.x = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([meas_sigma**2, meas_sigma**2, v0_sigma**2, v0_sigma**2])
        self.meas_sigma, self.accel_sigma, self.v0_sigma, self.friction = (
            meas_sigma,
            accel_sigma,
            v0_sigma,
            friction,
        )
        self.R = np.eye(2) * meas_sigma**2
        self.maneuvers = 0

    # ---- state ----
    @property
    def pos(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def vel(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])

    @property
    def speed(self) -> float:
        return float(math.hypot(self.x[2], self.x[3]))

    @property
    def pos_sigma(self) -> float:
        """One-sigma position uncertainty in cm (grows while the ball is not being seen)."""
        return float(math.sqrt(max(self.P[0, 0], self.P[1, 1])))

    # ---- predict ----
    def predict(self, t: float) -> tuple[float, float]:
        """Advance the filter to time `t` (never backwards). Returns the predicted position."""
        dt = t - self.t
        if dt <= 0:
            return self.pos
        # rolling friction: shave `friction * dt` off the speed, never below zero or past a stop
        sp = self.speed
        if sp > 0:
            k = max(0.0, sp - self.friction * dt) / sp
            self.x[2] *= k
            self.x[3] *= k
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.accel_sigma**2
        Q = np.zeros((4, 4))
        for i in (0, 1):  # white-noise acceleration, per axis
            Q[i, i] = q * dt**4 / 4
            Q[i, i + 2] = Q[i + 2, i] = q * dt**3 / 2
            Q[i + 2, i + 2] = q * dt**2
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t
        return self.pos

    # ---- update ----
    def innovation_distance2(self, zx: float, zy: float) -> float:
        """Squared Mahalanobis distance of a measurement from the prediction (chi-square, 2 dof)."""
        S = self.P[:2, :2] + self.R
        d = np.array([zx - self.x[0], zy - self.x[1]])
        return float(d @ np.linalg.solve(S, d))

    def update(self, zx: float, zy: float, *, sigma: float | None = None) -> bool:
        """Fold in a measurement taken at the time of the last `predict`. Returns True if it was a maneuver."""
        R = self.R if sigma is None else np.eye(2) * sigma**2
        maneuver = False
        if self.innovation_distance2(zx, zy) > CHI2_99_2DOF:
            # the ball did something the model did not expect (a hit, a bounce): forget the old velocity
            self.P[2:, 2:] = np.eye(2) * self.v0_sigma**2
            self.P[:2, 2:] = self.P[2:, :2] = 0.0
            maneuver = True
            self.maneuvers += 1
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.array([zx, zy]) - H @ self.x)
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form: stays symmetric and positive
        return maneuver

    def hold_still(self, sigma: float = 0.5) -> None:
        """Zero-velocity update: the ball has been measured at rest, so its velocity is zero (not just small)."""
        H = np.zeros((2, 4))
        H[0, 2] = H[1, 3] = 1.0
        R = np.eye(2) * sigma**2
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.zeros(2) - H @ self.x)
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.x[2] = self.x[3] = 0.0
