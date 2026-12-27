"""Thirty-state CSTR cascade with non-reacting, fixed-transit-time links.

Each FIFO packet holds (m³, 10 extensive components in kg or kmol).
All flows inside the stepper use minutes. No inlet concentration is mixed
into the receiver until the whole packet has spent D minutes in its link.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import fields
from functools import lru_cache
import math

import numpy as np

from ._baseline.config import PlantConfig
from ._baseline.leach_plant import (
    M_FE, M_FE2O3, M_FEOH3, M_ZN, M_ZNO, PlantStepInputs, ZhuyeThreeTankPlant,
)
from .chemistry import STATE_NAMES, Kinetics, feed_fluxes


LEDGER = ("Zn", "Fe", "SO4", "acid", "volume")
EMPTY = (0., (0.,) * 10)


def conserved(amount, volume):
    """Account only for modeled components. Four chemical invariants in kmol."""
    zno = sum(amount[:4]) / M_ZNO
    oxide, solid = amount[4] / M_FE2O3, amount[5] / M_FEOH3
    return np.array([zno + amount[7] / M_ZN, 2 * oxide + solid + amount[8] / M_FE,
                     amount[9], amount[6] - 2 * zno - 6 * oxide - 3 * solid, volume])


class _NegativeInventory(Exception):
    pass


def _check(x):
    if not math.isfinite(sum(x)):
        raise FloatingPointError("Nonfinite stage")
    if min(*x[:6], *x[7:]) < 0:  # H at index 6 may be signed.
        raise _NegativeInventory


def _integrate(x, inflow, q, inv_v, h, kinetics, depth=0):
    """Return final concentration, integrated discharge and refinement count.

    The inlet is a rate. On a retry each half step sees the same rate,
    hence receives exactly half of the parcel. The FIFO clock is external.
    """
    def rhs(y):
        _check(y)
        return tuple((j - q * c) * inv_v + r
                     for j, c, r in zip(inflow, y, kinetics.source(y)))

    half = 0.5 * h
    try:
        k1 = rhs(x)
        x2 = tuple(a + half * b for a, b in zip(x, k1))
        k2 = rhs(x2)
        x3 = tuple(a + half * b for a, b in zip(x, k2))
        k3 = rhs(x3)
        x4 = tuple(a + h * b for a, b in zip(x, k3))
        k4 = rhs(x4)
        w = h / 6.
        end = tuple(a + w * (b + 2 * (c + d) + e)
                    for a, b, c, d, e in zip(x, k1, k2, k3, k4))
        _check(end)
    except _NegativeInventory:
        if depth >= 12:
            raise FloatingPointError(f"Negative inventory after 12 refinements: {x!r}")
        first, out1, n1 = _integrate(x, inflow, q, inv_v, half, kinetics, depth + 1)
        last, out2, n2 = _integrate(first, inflow, q, inv_v, half, kinetics, depth + 1)
        return last, tuple(a + b for a, b in zip(out1, out2)), 1 + n1 + n2
    discharge = tuple((q * w) * (a + 2 * (b + c) + d)
                      for a, b, c, d in zip(x, x2, x3, x4))
    return end, discharge, 0


@lru_cache(maxsize=12)
def _nominal_start(key):
    """Use only the equilibrium of the nominal single-class M5 as a warm start.

    No transient V3.2 inventory or queue is interpreted as three classes.
    The nominal slow feed goes entirely to the middle class. Initialize H
    consistently with the feed stoichiometry before the first timed packet.
    """
    cfg = PlantConfig(**dict(key))
    old = ZhuyeThreeTankPlant(cfg)
    xs = old.compute_steady_state()
    rows = []
    for fast, slow, oxide, precip, _, zn, fe, sulfate in xs.tolist():
        acid = 2 * sulfate - 2 * zn / M_ZN - 3 * fe / M_FE
        rows.append((fast, 0., slow, 0., oxide, precip, acid, zn, fe, sulfate))
    return tuple(rows)


class Plant:
    schema = "V3.3:mass-fifo:10"
    names = STATE_NAMES

    def __init__(self, cfg: PlantConfig, *, global_activity=False):
        self.cfg = deepcopy(cfg)
        self.global_activity = global_activity  # only for flux-only comparison
        self.substeps = cfg.ode_substeps
        delay = cfg.launder_delay_min * self.substeps
        self.delay_steps = round(delay)
        if (type(self.substeps) is not int or self.substeps < 1
                or self.delay_steps < 1 or abs(delay - self.delay_steps) > 1e-8):
            raise ValueError("Delay must be a positive whole number of RK4 substeps")
        self.volumes = tuple(float(v) for v in cfg.tank_volumes_m3)
        if len(self.volumes) != 3 or not all(v > 0 and math.isfinite(v) for v in self.volumes):
            raise ValueError("Three positive tank volumes are required")
        self._inv_v = tuple(1 / v for v in self.volumes)
        self._key = tuple((f.name, getattr(self.cfg, f.name)) for f in fields(self.cfg))
        self._x = None

    @property
    def state(self):
        """Detached concentration matrix. Row order 1,2,3. See names for columns."""
        if self._x is None:
            raise RuntimeError("Call reset first")
        return np.asarray(self._x)

    def nominal_inputs(self):
        return ZhuyeThreeTankPlant(self.cfg).nominal_inputs()

    def reset(self):
        self._x = _nominal_start(self._key)
        u = self.nominal_inputs()
        q, _ = feed_fluxes(self.cfg, u)
        self._links = []
        for i in range(2):
            dv = float(sum(q[:i + 1])) / self.substeps
            packet = (dv, tuple(dv * c for c in self._x[i]))
            self._links.append(deque([packet] * self.delay_steps, maxlen=self.delay_steps))
        self.minute = 0
        self._initial = self.inventory()
        self._input = np.zeros(5)
        self._abs_input = np.zeros(5)
        self._output = np.zeros(5)
        self._refinements = 0
        self._peak_charge = self._peak_root = 0.
        self._failure = None
        self._retry = None
        return self._diagnostics(Kinetics(self.cfg, u), float(sum(q)))

    def inventory(self):
        amount = np.asarray(self.volumes) @ self.state
        volume = sum(self.volumes)
        for link in self._links:
            volume += math.fsum(p[0] for p in link)
            amount += np.sum([p[1] for p in link], axis=0)
        return conserved(amount, volume)

    def balance(self):
        end = self.inventory()
        residual = end - self._initial - self._input + self._output
        scale = np.maximum(1., np.abs(self._initial) + self._abs_input)

        def pretty(values):
            return dict(zip(LEDGER, values.tolist()))

        return {"initial": pretty(self._initial), "in": pretty(self._input),
                "out": pretty(self._output), "current": pretty(end),
                "residual": pretty(residual), "relative": pretty(abs(residual) / scale),
                "max_charge_error": self._peak_charge, "max_ph_residual": self._peak_root,
                "refinements": self._refinements, "minutes": self.minute}

    def snapshot(self):
        """In-memory physical snapshot only. The clock, controller and RNG live outside."""
        if self._x is None:
            raise RuntimeError("Call reset first")
        if self._failure is not None:
            raise RuntimeError("Failed minute: use failure_record() for the last valid state")
        return {"schema": self.schema, "state": deepcopy(vars(self))}

    def failure_record(self):
        """Return the failed input and the last complete physical boundary for replay."""
        if self._failure is None:
            return None
        minute, step, tank, u = self._failure
        return deepcopy({"minute": minute, "substep": step, "tank": tank, "input": u,
                         "snapshot": self._retry})

    def restore(self, snapshot):
        data = snapshot.get("state", {})
        if (snapshot.get("schema") != self.schema or data.get("_key") != self._key
                or data.get("global_activity") != self.global_activity):
            raise ValueError("Incompatible plant snapshot or physical parameters")
        self.__dict__.update(deepcopy(data))

    def _diagnostics(self, kinetics, q3):
        result = {"q3_m3h": q3 * 60.}
        for i, x in enumerate(self._x, 1):
            e = x[6] + 2 * x[7] / M_ZN + 3 * x[8] / M_FE - 2 * x[9]
            self._peak_charge = max(self._peak_charge, abs(e))
            result[f"pH{i}_true"] = kinetics.ph(x)
            result[f"c_h_tot_{i}"] = x[6]
            slow = sum(x[1:4])
            result[f"slow_activity_{i}"] = (
                sum(b * c for b, c in zip(kinetics.activity, x[1:4])) / slow if slow else None)
        self._peak_root = max(self._peak_root, kinetics.max_residual)
        x = self._x[2]
        result.update(s_zno_f_3=x[0], s_zno_s_3=sum(x[1:4]), s_feoh3_3=x[5],
                      c_zn_3_gl=x[7], c_fe3_3_gl=x[8], c_so4_3_mol=x[9])
        return result

    def step_one_minute(self, u: PlantStepInputs):
        if self._x is None or self._failure is not None:
            raise RuntimeError("Call reset or restore a valid snapshot first")
        q, j = feed_fluxes(self.cfg, u, global_activity=self.global_activity)
        kinetics = Kinetics(self.cfg, u, global_activity=self.global_activity)
        fresh_q, fresh_j = q.tolist(), j.tolist()
        steps = self.substeps
        h = 1 / steps
        v_out = 0.
        out = np.zeros(10)
        upstream, downstream = self._links
        # Packets and concentrations are immutable. Preserve only the two deque
        # orders until the minute commits, so a failed RK stage can be replayed.
        start = (self._x, [upstream.copy(), downstream.copy()], self._refinements)
        for step in range(steps):
            # Read both old parcels before either link advances.
            arrivals = (EMPTY, upstream[0], downstream[0])
            updated, packets = [], []
            for i, (volume, amount) in enumerate(arrivals):
                flow = fresh_q[i] + volume * steps
                rate = tuple(r + a * steps for r, a in zip(fresh_j[i], amount))
                try:
                    x, discharge, count = _integrate(
                        self._x[i], rate, flow, self._inv_v[i], h, kinetics)
                except (ArithmeticError, ValueError) as error:
                    self._x, self._links, self._refinements = start
                    self._retry = self.snapshot()
                    self._failure = (self.minute, step, i + 1, deepcopy(u))
                    raise FloatingPointError(f"Physical failure at {self._failure!r}") from error
                updated.append(x)
                packets.append((flow * h, discharge))
                self._refinements += count
            upstream.append(packets[0])
            downstream.append(packets[1])
            self._x = tuple(updated)
            v_out += packets[2][0]
            out += packets[2][1]
        entered = conserved(j.sum(axis=0), q.sum())
        self._input += entered
        self._abs_input += np.abs(entered)
        self._output += conserved(out, v_out)
        self.minute += 1
        return self._diagnostics(kinetics, v_out)
