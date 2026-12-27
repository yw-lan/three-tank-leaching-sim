"""V3.3 A4/B1/B2 physical acceptance. Run with python -m V3.verify_physics.

Deterministic inlet challenges below are tests, never changes to the generator,
PI gains or training distribution. All pH scores here use true outlet values.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
import sys

import numpy as np

from ._baseline.instrumentation import DualSpentAcidActuator
from ._baseline.leach_plant import ZhuyeThreeTankPlant
from .chemistry import Kinetics
from .config import Config
from .plant import Plant


CASES = ("constant", "variable_flow", "transfer", "pump_off", "batch", "washout")
DAY = 24 * 60
LIMITS = {"relative": 1e-8, "root_mol_l": 1e-9, "steady_ph": 0.01,
          "grid_ph": 0.001, "peak_min": 5, "nominal_source_atol": 1e-9}


def _start(delay=2, substeps=24):
    cfg = Config(delay_min=delay).process_config().plant
    cfg.ode_substeps = substeps
    plant = Plant(cfg)
    plant.reset()
    return plant


def _challenge(u, name, t):
    if name == "constant":
        return u
    if name == "variable_flow":
        phase = 2 * math.pi * t / 180
        return replace(u, fsup_m3h=u.fsup_m3h + 30 * math.sin(phase),
                       fmix_m3h=u.fmix_m3h + 20 * math.sin(phase * 1.5),
                       fa2_m3h=u.fa2_m3h + (3 if t % 60 < 30 else -3))
    if name == "transfer":
        # Redistribute exactly 7 t/h without changing total dry solids.
        return (replace(u, m1_th=u.m1_th - 4, m2_th=u.m2_th - 3, m3_th=7)
                if 60 <= t % 360 < 240 else u)
    if name == "pump_off":
        return replace(u, fmix_m3h=0.0) if 60 <= t % 360 < 150 else u
    if name == "batch":
        a = (1.0, 0.90, 1.04, 1.10, 0.96, 1.0)[(t // 120) % 6]
        return replace(u, mult_slow=a, theta_fast_zno=0.72 + 0.25 * (a - 1))
    if name == "washout":
        # Deplete actual inventories rather than testing permanently empty bins.
        return replace(u, m1_th=0.0, m2_th=0.0, m3_th=0.0) if t >= 60 else u
    raise ValueError(name)


def _day(origin, name):
    p = deepcopy(origin)
    nominal = p.nominal_inputs()
    worst = dict.fromkeys(("Zn", "Fe", "SO4", "acid", "volume"), 0.0)
    peak_root = peak_charge = 0.0
    trace = np.empty(DAY)
    for t in range(DAY):
        trace[t] = p.step_one_minute(_challenge(nominal, name, t))["pH3_true"]
        # H (column 6) is a signed formal equivalent. Other states are nonnegative.
        if (p.state.shape != (3, 10) or not np.isfinite(p.state).all()
                or p.state[:, :6].min() < 0 or p.state[:, 7:].min() < 0
                or not np.isfinite(trace[t])):
            raise ArithmeticError(f"{name} at minute {t + 1}: invalid state")
        b = p.balance()
        for key in worst:
            residual = abs(float(b["relative"][key]))
            if not math.isfinite(residual):
                raise ArithmeticError(f"{name} at minute {t + 1}: {key} imbalance")
            worst[key] = max(worst[key], residual)
        root, charge = float(b["max_ph_residual"]), abs(float(b["max_charge_error"]))
        if not math.isfinite(root + charge):
            raise ArithmeticError(f"{name} at minute {t + 1}: nonfinite diagnostics")
        peak_root = max(peak_root, abs(root))
        peak_charge = max(peak_charge, charge)
    final_solid = float(p.state[:, :4].sum(axis=1).max())
    return {
        "minutes": DAY, "peak_relative": worst, "max_ph_residual": peak_root,
        "max_charge_error": peak_charge, "refinements": int(b["refinements"]),
        "max_final_zno_gl": final_solid,
        "ph_range": [float(trace.min()), float(trace.max())],
        "passed": max(worst.values()) <= LIMITS["relative"] and peak_root <= LIMITS["root_mol_l"],
    }, trace


def _collapse(x):
    # Fast, sum of three slow classes, Fe oxide, precipitate, H, Zn, Fe, SO4.
    return np.array([x[0], sum(x[1:4]), *x[4:]])


def _nominal_source_error(origin):
    """At activity 1 the ten-state source must reproduce the old M5 source.

    Compare locally at identical inventories, without any FIFO discretization
    difference. Do not require identical propagated curves for different queues.
    """
    cfg = Config().process_config().plant
    old = ZhuyeThreeTankPlant(cfg)
    u = origin.nominal_inputs()
    kinetics = Kinetics(cfg, u)
    worst = 0.0
    for x in origin.state:
        centered = x.copy()
        centered[1:4] = 0, sum(x[1:4]), 0
        src, _, _ = old.reaction_rates_and_sources(_collapse(centered), u.temp_c)
        new = kinetics.source(tuple(centered.tolist()))
        worst = max(worst, float(np.abs(_collapse(new) - src).max()))
    return worst


def _grid(origin):
    """Same time-varying one-minute open-loop inputs on two RK4 grids."""
    p, q = deepcopy(origin), _start(substeps=48)
    nominal = p.nominal_inputs()
    differences = []
    for t in range(360):
        u = _challenge(nominal, "variable_flow", t)
        u = _challenge(_challenge(u, "batch", t), "transfer", t)
        differences.append(abs(p.step_one_minute(u)["pH3_true"]
                               - q.step_one_minute(u)["pH3_true"]))
    return {
        "minutes": len(differences), "max_abs_ph": float(max(differences)),
        "peak_minute": int(np.argmax(differences)) + 1,
        "max_ph_residual": max(float(z.balance()["max_ph_residual"]) for z in (p, q)),
    }


def _pulse(origin, delay, branch, du):
    p = deepcopy(origin)
    cfg = Config(delay_min=delay).process_config()
    valves = DualSpentAcidActuator(cfg.plant, cfg.instrument)
    u = p.nominal_inputs()
    base = np.array(valves.reset(u.fa1_m3h, u.fa2_m3h))
    target = base.copy()
    target[branch] += du
    series = np.empty(240)
    for t in range(len(series)):
        _, q1, q2 = valves.step(*(target if t < 5 else base))
        actual = replace(u, fa1_m3h=q1, fa2_m3h=q2)
        series[t] = p.step_one_minute(actual)["pH3_true"]
    return series


def _timing(origin, delay, reference):
    baseline = _pulse(origin, delay, 0, 0)
    out = {"reference_peak_min": reference, "passed": True}
    for delta in (6, -6):
        times, effects = [], []
        for branch in range(2):
            response = _pulse(origin, delay, branch, delta) - baseline
            peak = int(np.argmax(abs(response)))
            times.append(peak + 1)
            effects.append(float(response[peak]))
        out[f"{delta:+d}"] = {"peak_min": times, "signed_peak_ph": effects}
        if (times[1] >= times[0] or any(delta * r >= 0 for r in effects)
                or any(abs(t - ref) > LIMITS["peak_min"] for t, ref in zip(times, reference))):
            out["passed"] = False
    return out


def verify():
    origin = _start()
    cases = {}
    for name in CASES:
        cases[name], curve = _day(origin, name)
        if name == "constant":
            steady = float(curve[-1])
        print(name, cases[name]["passed"], file=sys.stderr, flush=True)
    b1 = _grid(origin)
    b1.update(steady_ph=steady, nominal_source_max_abs=_nominal_source_error(origin))
    b1["passed"] = (abs(steady - 3.25) <= LIMITS["steady_ph"]
                    and b1["max_abs_ph"] <= LIMITS["grid_ph"]
                    and b1["max_ph_residual"] <= LIMITS["root_mol_l"]
                    and b1["nominal_source_max_abs"] <= LIMITS["nominal_source_atol"])
    b2 = {"D2": _timing(origin, 2, [57, 27]), "D10": _timing(_start(10), 10, [73, 35])}
    passed = all(r["passed"] for r in [*cases.values(), b1, *b2.values()])
    return {"limits": LIMITS, "A4": cases, "B1": b1, "B2": b2, "passed": passed}


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["passed"]:
        raise SystemExit(1)
