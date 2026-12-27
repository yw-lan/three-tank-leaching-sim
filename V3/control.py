"""V3.2 dual-valve dispatch, fixed-split PI and outlet-pH scores.

Flows are in m³/h. The scheduler limits changes per five-minute decision.
The actuator still applies its own stiction and dynamics each minute.
"""
from __future__ import annotations

import numpy as np

DECISION_MIN = 5
STEP_LIMIT = 12.0
FA1_BOUNDS = (20.0, 175.0)
FA2_BOUNDS = (0.0, 105.0)
SEAT = 0.5
TARGET = 3.25
HALF_BAND = 0.25


def _finite(value, shape, name):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or a.shape != shape:
        raise ValueError(f"{name} must have shape {shape} and real numeric values")
    a = a.astype(np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains a non-finite value")
    return a


def validate_pair(value) -> np.ndarray:
    """Validate a two-component action without clipping it."""
    return _finite(value, (2,), "valve pair")


def handover(measured) -> np.ndarray:
    """Infer an initial setting from the last two *measured* acid flows.

    No previous setting is available to limit the slew. Nearest feasible
    setting wins, with a tie assigned to the closed seat.
    """
    u = validate_pair(measured)
    u[0] = np.clip(u[0], *FA1_BOUNDS)
    u[1] = 0.0 if u[1] <= SEAT / 2 else np.clip(u[1], SEAT, FA2_BOUNDS[1])
    return u


def _issued(value):
    u = validate_pair(value)
    if not (FA1_BOUNDS[0] <= u[0] <= FA1_BOUNDS[1]
            and (u[1] == 0 or SEAT <= u[1] <= FA2_BOUNDS[1])):
        raise ValueError("previous command outside the feasible setting set")
    return u


def project_command(previous, requested) -> np.ndarray:
    """Project an absolute request relative to the last *issued* command."""
    u = _issued(previous)
    v = validate_pair(requested)
    v[0] = np.clip(v[0], max(FA1_BOUNDS[0], u[0] - STEP_LIMIT),
                   min(FA1_BOUNDS[1], u[0] + STEP_LIMIT))
    if v[1] < SEAT and u[1] <= STEP_LIMIT:
        v[1] = 0.0
    else:
        v[1] = np.clip(v[1], max(SEAT, u[1] - STEP_LIMIT),
                       min(FA2_BOUNDS[1], u[1] + STEP_LIMIT))
    return v


class FixedPI:
    """72/28 baseline. Call once per decision, reset on episode handover."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.integral = None
        self._previous_pg = None

    def request(self, row, previous) -> np.ndarray:
        """Return the requested *increment* from one completed 8-channel row."""
        u = _issued(previous)
        p, q1, q2, m1, m2, m3, sup, mix = _finite(row, (8,), "DCS row")
        g = (132.8 + 4.27 * (m1 + m2 + m3 - 41.0)
             - 25.0 / 170 * (sup - 285.0) - 2.5 / 170 * (mix - 135.0))
        raw = p, g
        if self._previous_pg is not None:
            p = 0.8 * p + 0.2 * self._previous_pg[0]
            g = 0.8 * g + 0.2 * self._previous_pg[1]
        error = p - TARGET
        base = g + 12.0 * error
        split = np.array([0.72, 0.28])
        if self.integral is None:
            integral = np.clip(q1 + q2 - base, -36.0, 36.0)
        else:
            integral = self.integral
            if abs(error) >= 0.03:
                candidate = np.clip(integral + 0.042 * DECISION_MIN * error, -36.0, 36.0)
                request = (base + candidate) * split
                # Freeze integration if either branch is limited in this direction.
                if not np.any((request - project_command(u, request)) * error > 0):
                    integral = candidate
        delta = validate_pair((base + integral) * split - u)
        self.integral = float(integral)
        self._previous_pg = raw
        return delta


def reward(ph_samples, *, mean_only=False) -> float:
    """Training reward from one completed interval, using measured pH only."""
    shape = (1,) if mean_only and np.shape(ph_samples) == (1,) else (DECISION_MIN,)
    y = _finite(ph_samples, shape, "pH samples")
    if mean_only:
        y = y.mean()
    d = np.abs(y - TARGET) / HALF_BAND
    return -float(np.mean(0.25 * d + (d > 1.0) + np.maximum(d - 1.0, 0.0)))


def metrics(ph_samples, commands, previous) -> dict:
    """Score N commands and 5N minute readings, separately for each pH stream.

    Rates are fractions. Recovery counts minutes from the first violation
    to the start of the next run of at least 15 consecutive in-band minutes.
    An unobserved recovery is censored. As in V2.8, saturation includes the
    last 1 m³/h near a limit. FA2 closure is reported separately.
    """
    u0 = _issued(previous)
    u = np.asarray(commands)
    if u.ndim != 2 or not len(u):
        raise ValueError("expected at least one two-valve command")
    u = _finite(u, (len(u), 2), "commands")
    y = _finite(ph_samples, (DECISION_MIN * len(u),), "minute pH")
    low = y < TARGET - HALF_BAND
    high = y > TARGET + HALF_BAND
    bad = low | high
    first_bad = recovery = None
    worst = out_run = in_run = 0
    for i, outside in enumerate(bad):
        if outside:
            if first_bad is None:
                first_bad = i
            in_run = 0
            out_run += 1
            worst = max(worst, out_run)
        else:
            out_run = 0
            in_run += 1
            if in_run == 15 and first_bad is not None and recovery is None:
                recovery = i - 14 - first_bad

    dev = np.abs(y - TARGET)
    tv = np.abs(np.diff(u, axis=0, prepend=u0[None, :])).sum(axis=0)
    sat1 = (u[:, 0] <= FA1_BOUNDS[0] + 1) | (u[:, 0] >= FA1_BOUNDS[1] - 1)
    sat2 = u[:, 1] >= FA2_BOUNDS[1] - 1
    return {
        "in_band_rate": float((~bad).mean()),
        "low_rate": float(low.mean()),
        "high_rate": float(high.mean()),
        "mae": float(dev.mean()),
        "violation_area": float(np.maximum(dev - HALF_BAND, 0.0).sum()),
        "longest_violation_min": worst,
        "recovery_min": recovery,
        "recovery_censored": first_bad is not None and recovery is None,
        "fa1_saturation_rate": float(sat1.mean()),
        "fa2_saturation_rate": float(sat2.mean()),
        "fa2_zero_rate": float((u[:, 1] == 0).mean()),
        "fa1_tv": float(tv[0]),
        "fa2_tv": float(tv[1]),
        "tv": float(tv.sum()),
    }
