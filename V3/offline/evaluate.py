"""V3.5c paired closed-loop evaluation. Audit data are used only after control.

Examples from the repository root:
    python -m V3.offline.evaluate --split test --policies pi rec --fast --output scores.csv
    python -m V3.offline.evaluate --seeds 36501 36502 --hours 24 --output day.csv

An external policy receives only an owned copy of past measured five-minute
means. It returns two requested increments (m³/h), relative to the dispatcher's
last issued settings. Implement model-specific clipping in the policy.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from pathlib import Path

import numpy as np

from ..accelerate34 import accelerated
from ..control import DECISION_MIN as DT, FixedPI, HALF_BAND, STEP_LIMIT, TARGET
from .behavior import Enhanced, Routine
from .collection import mature
from .design import TEST, VAL

BASELINES = ("pi", "rec", "light")
EPS = 1e-7


def _directions(delta, prefix):
    # V3.5c support diagnostics. Do not threshold the policy or training label.
    tol = 4 * np.spacing(175.)
    up = delta >= 1. - tol
    down = delta <= -1. + tol
    swap = np.abs(delta.sum(1)) <= .5 + tol
    masks = dict(to1=swap & up[:, 0] & down[:, 1], to2=swap & up[:, 1] & down[:, 0],
                 up=up.all(1), down=down.all(1))
    return {f"{prefix}_{key}": 100. * mask.mean() for key, mask in masks.items()}


def score(audit, balance, initial_window, *, start_min=0):
    """Score the closed interval [3.00, 3.50] on minute samples.

    Rates in this module are percentages (0 to 100). 'worst' is the longest
    consecutive excursion in minutes, 'deep' uses |pH − 3.25| > 0.5.
    Daily TV sums absolute differences of the two signals. 'tv' is from
    *issued* commands, 'tv_locked' from mechanical targets, 'tv_flow_true'
    from simulated minute flows. A previous sample is required for each
    difference, so the first unpaired lock/flow value is excluded.
    """
    if (type(start_min) is not int or start_min % DT or start_min < 0
            or len(audit["ph_true"]) - start_min < 2 * DT):
        raise ValueError("Use a whole five-minute offset leaving at least two decisions")
    t = start_min // DT
    y = audit["ph_true"][start_min:]
    m = audit["minute_measured"][start_min:, 0]
    d = np.abs(y - TARGET)
    good = d <= HALF_BAND
    du = audit["action"][t:]
    locked = audit["locked"][DT - 1::DT]
    first = max(t, 1)
    unchanged = np.abs(locked[first:] - locked[first - 1:-1]) < EPS
    size = np.abs(audit["action"][first:])
    changed = size > EPS
    small = changed & (size < np.array([1.2, .8]))

    def fraction(mask, denominator):
        return 100. * np.count_nonzero(mask & denominator) / max(1, denominator.sum())

    out = dict(
        true=100. * good.mean(), meas=100. * (np.abs(m - TARGET) <= HALF_BAND).mean(),
        mae=d.mean(), mae_meas=np.abs(m - TARGET).mean(),
        low=100. * (y < TARGET - HALF_BAND).mean(), high=100. * (y > TARGET + HALF_BAND).mean(),
        deep=100. * (d > .50).mean(), area=np.maximum(d - HALF_BAND, 0.).mean(),
        worst=int(np.max(np.diff(np.r_[-1, np.flatnonzero(good), len(y)]) - 1)),
        tv=np.abs(du).sum() * (1440 // DT) / len(du), reward=audit["reward"][t:].mean(),
        limited=100. * audit["limited"][t:].any(1).mean(),
        move=100. * (np.abs(du) > EPS).any(1).mean(),
        effective=100. * (~unchanged).any(1).mean(), stuck=fraction(unchanged, changed),
        small=fraction(small, changed), small_stuck=fraction(unchanged, small),
        n_small=int(small.sum()), n_change=int(changed.sum()),
        n_blocked=int((changed & unchanged).sum()),
        balance=max(abs(v) for v in balance["relative"].values()), residual=balance["max_ph_residual"],
    )
    acid = audit["minute_measured"][:, 1:3].reshape(-1, DT, 2).mean(1)
    obs_delta = np.diff(np.vstack((initial_window[-1, 1:3], acid)), axis=0)
    out.update(_directions(obs_delta[t:], "obs"))
    out.update(_directions(du, "cmd"))
    for name in ("locked", "flow_true"):
        delta = np.diff(audit[name], axis=0)[max(0, start_min - 1):]
        out["tv_" + name] = np.abs(delta).sum() * 1440 / len(delta)
    if not np.isfinite(list(out.values())).all():
        raise FloatingPointError("Non-finite rollout metrics")
    if (out["balance"] >= 1e-8 or out["residual"] >= 1e-9
            or np.max(np.abs(audit["action"])) > STEP_LIMIT + 1e-6):
        raise RuntimeError("Material balance, pH residual or issued increment outside tolerance")
    return out


def _validate(hours, history_min, burn_min, skip_min):
    if any(type(x) is not int for x in (hours, history_min, burn_min, skip_min)):
        raise ValueError("Durations must be integers")
    if hours < 1 or burn_min < 0 or burn_min % DT or burn_min + 60 * hours > 7200:
        raise ValueError("Use a nonnegative five-minute burn-in and 1 to 120 h within five days")
    if not (DT <= history_min <= min(240, 120 + burn_min)) or history_min % DT:
        raise ValueError("Use a 5–240 min window. Burn in any history beyond 120 min first")
    if skip_min < 0 or skip_min % DT or skip_min > 60 * hours - 2 * DT:
        raise ValueError("Use a five-minute scoring offset leaving at least two decisions")


def rollout(snapshot, seed, policy, *, hours=120, history_min=120, burn_min=0, skip_min=0):
    """Evaluate one fresh policy on an exact fork of mature(seed).

    burn_min adds routine control *before* the hours of policy takeover.
    skip_min drops the first scored minutes *within* those hours, without
    changing the decisions. history_min affects learned policies only.
    The built-ins always use the original V3.5c controller inputs.
    """
    _validate(hours, history_min, burn_min, skip_min)
    external = callable(policy)
    if not external and (not isinstance(policy, str) or policy not in BASELINES):
        raise ValueError("Expected pi, rec, light, or a policy(window) callable")
    env, _, obs = snapshot.fork("exact")
    initial = obs["window"].copy()
    n = 60 * hours // DT
    burn = burn_min // DT
    width = history_min // DT
    history = np.empty((len(initial) + burn + n, 8))
    history[:len(initial)] = initial
    routine = Routine(seed)
    if not external:
        if policy == "pi":
            pi = FixedPI()
        elif policy == "light":
            light = Enhanced(seed)
    for t in range(burn + n):
        hi = len(initial) + t
        if t < burn:
            # Under "rec" this controller simply continues. All other policies
            # start with fresh internal memory at the end of the routine prefix.
            delta = routine.act(t, obs["window"])
        elif external:
            delta = policy(history[hi - width:hi].copy())
        elif policy == "rec":
            delta = routine.act(t, obs["window"])
        elif policy == "light":
            delta = light.act(t - burn, obs["window"])
        else:
            delta = pi.request(obs["window"][-1], env.command)
        obs, *_ = env.step(delta)
        history[hi] = obs["window"][-1]
    return score(env.audit(include_truth=True), env.material_balance(), initial,
                 start_min=burn_min + skip_min)


def evaluate(seeds, policies, *, hours=120, history_min=120, burn_min=0, skip_min=0):
    """Paired scores for a mapping of names to baseline strings or actor factories.

    Each zero-argument factory must return a fresh callable for each trajectory.
    Example: evaluate([36501], {"model": lambda: MyActor(), "PI": "pi"}).
    The factory receives no seed, simulator or future information.
    """
    _validate(hours, history_min, burn_min, skip_min)
    seeds = list(seeds)
    if not policies or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Supply at least one policy and a nonempty sequence of distinct seeds")
    rows = []
    for seed in seeds:
        snapshot = mature(seed)
        for name, factory in policies.items():
            policy = factory() if callable(factory) else factory
            scores = rollout(snapshot, seed, policy, hours=hours, history_min=history_min,
                             burn_min=burn_min, skip_min=skip_min)
            rows.append(dict(seed=seed, policy=name, hours=hours, burn_min=burn_min,
                             skip_min=skip_min, history_min=history_min if callable(policy) else 120,
                             **scores))
    return rows


def write_csv(path, rows):
    """Write one row per trajectory and policy. Refuse to overwrite earlier scores."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split", choices=("test", "valid"))
    group.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--policies", choices=BASELINES, nargs="+", default=["pi", "rec"])
    parser.add_argument("--hours", type=int, default=120, help="hours of control after burn-in")
    parser.add_argument("--burn-min", type=int, default=0, help="routine prefix in minutes")
    parser.add_argument("--skip-min", type=int, default=0, help="drop from scores only")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fast", action="store_true", help="use V3.4 Linux/GCC acceleration")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output CSV")
    seeds = args.seeds or (TEST if args.split == "test" else VAL)
    policies = {s: s for s in args.policies}
    with (accelerated() if args.fast else nullcontext()):
        rows = evaluate(seeds, policies, hours=args.hours, burn_min=args.burn_min, skip_min=args.skip_min)
    write_csv(args.output, rows)
    for name in policies:
        selected = [row for row in rows if row["policy"] == name]
        avg = {key: np.mean([r[key] for r in selected]) for key in ("true", "meas", "mae", "tv_flow_true")}
        print(f"{name} n={len(selected)} true={avg['true']:.4f}% measured={avg['meas']:.4f}% "
              f"MAE={avg['mae']:.6f} TV_flow/day={avg['tv_flow_true']:.3f}")


if __name__ == "__main__":
    main()
