"""Offline conversion for one continuous run. No simulator or hidden-state access.

Rows are completed five-minute averages in pH3, Fa1, Fa2, M1, M2, M3,
Fsup, Fmix order. Both labels refer to the interval *after* the input window.
Only the simulation export contains the issued setpoint increments.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .control import handover, reward, validate_pair


def _matrix(data, name, columns, length=None):
    x = np.asarray(data)
    if x.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real-valued")
    x = x.astype(np.float64, copy=False)
    if (x.ndim != 2 or x.shape[1] != columns
            or (length is not None and len(x) != length)
            or not np.isfinite(x).all()):
        raise ValueError(f"{name}: expected a finite ({length or 'N'}, {columns}) matrix")
    return x


def build_transitions(rows, *, history_steps=24, commands=None, initial_command=None,
                      minute_rows=None, times_min=None, trajectory_id="0",
                      mean_only=False) -> dict[str, np.ndarray]:
    """Use H pre-run rows and N completed steps to produce N transitions.

    Split by trajectory and gaps before calling. Supply all H+N five-minute
    interval end times in minutes to check continuity (otherwise assumed).
    commands are N issued absolute setpoints, excluding the preceding setpoint.
    minute_rows, if provided, are exactly the 5*N post-handover observations.
    """
    if (isinstance(history_steps, bool) or not isinstance(history_steps, (int, np.integer))
            or history_steps <= 0):
        raise ValueError("history_steps must be a positive integer")
    h = int(history_steps)
    x = _matrix(rows, "rows", 8)
    n = len(x) - h
    if n <= 0:
        raise ValueError("Need a complete history and at least one following interval")
    if times_min is None:
        t = np.arange(n) * 5
    else:
        ends = np.asarray(times_min, dtype=np.float64)
        if (ends.shape != (len(x),) or not np.isfinite(ends).all()
                or not np.all(np.diff(ends) == 5)):
            raise ValueError("times_min must advance by five minutes; split gaps and restarts")
        t = ends[h - 1:-1].copy()

    windows = np.lib.stride_tricks.sliding_window_view(x, h, axis=0).swapaxes(1, 2)
    table = dict(
        trajectory_id=np.repeat(str(trajectory_id), n),
        step=np.arange(n), time_min=t,
        window=windows[:-1].copy(), next_window=windows[1:].copy(),
        proxy_delta=np.diff(x[h - 1:, 1:3], axis=0),
        terminated=np.zeros(n, dtype=bool), truncated=np.arange(n) == n - 1,
    )
    if commands is not None:
        sent = _matrix(commands, "commands", 2, n)
        estimated = initial_command is None
        u0 = handover(x[h - 1, 1:3]) if estimated else validate_pair(initial_command)
        table["command_delta"] = np.diff(sent, axis=0, prepend=u0[None])
        table["command_valid"] = np.ones(n, dtype=bool)
        table["command_valid"][0] = not estimated
    elif initial_command is not None:
        raise ValueError("initial_command requires commands")

    if minute_rows is not None:
        blocks = _matrix(minute_rows, "minute_rows", 8, 5 * n).reshape(n, 5, 8)
        # Allow float32 rounding during collection but reject misaligned logs.
        if not np.allclose(blocks.mean(axis=1), x[h:], rtol=1e-6, atol=1e-6):
            raise ValueError("minute_rows are inconsistent with the five-minute rows")
        tail = blocks[:, -2:, 1:3].mean(axis=1)
        table["tail_valid"] = np.arange(n) > 0
        # No pre-run minute rows are supplied. Skip this pair in every statistic.
        table["tail_proxy_delta"] = np.diff(tail, axis=0, prepend=tail[:1])
    else:
        mean_only = True

    samples = x[h:, :1] if mean_only else blocks[:, :, 0]
    table["reward_basis"] = np.repeat("five_minute_mean" if mean_only else "minute", n)
    table["reward"] = np.array([reward(y, mean_only=mean_only) for y in samples])
    return table


def save_tables(directory, tables) -> None:
    """Write a fresh pair of policy datasets, or just field.npz when no commands exist.

    Each NPZ is loadable without pickle. Use the explicit allowlist so additional
    audit or evaluator keys in the source cannot silently reach a training file.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in ("field.npz", "simulation.npz")):
        raise FileExistsError("Use a new dataset directory for each run")
    common = {k: tables[k] for k in ("trajectory_id", "step", "time_min", "window",
              "next_window", "terminated", "truncated", "reward", "reward_basis")}
    n = len(common["step"])
    if "lab" in tables:
        for key in ("lab", "next_lab"):
            common[key] = _matrix(tables[key], key, 6, n)
    extras = {}
    if "tail_proxy_delta" in tables:
        extras = {k: tables[k] for k in ("tail_proxy_delta", "tail_valid")}
    np.savez_compressed(directory / "field.npz", **common, **extras,
                        action=tables["proxy_delta"], action_kind="measured_delta",
                        action_valid=np.ones(n, dtype=bool))
    if "command_delta" in tables:
        np.savez_compressed(directory / "simulation.npz", **common,
                            action=tables["command_delta"], action_kind="issued_delta",
                            action_valid=tables["command_valid"])


def _rate(event, subset):
    return float(event[subset].mean()) if subset.any() else None


def _compare(issued, proxy):
    """Direction uses a 1 m³/h inclusive deadband. Rates use eligible counts."""
    result = {"n": len(issued)}
    # Subtraction of two setpoints can turn a 3-unit move into 2.9999999999999964.
    # Bound roundoff by four spacings of the largest command. Report only.
    tol = 4 * np.spacing(175.)
    direction = np.where(np.abs(proxy) <= 1 + tol, 0, np.sign(proxy))
    for i, name in enumerate(("fa1", "fa2")):
        size = np.abs(issued[:, i])
        quiet, clear = size <= 1 + tol, size >= 3 - tol
        small = ~(quiet | clear)
        match = direction[:, i] == np.sign(issued[:, i])
        error = proxy[:, i] - issued[:, i]
        result[name] = {
            "bias_m3h": float(error.mean()) if len(error) else None,
            "mae_m3h": float(np.abs(error).mean()) if len(error) else None,
            "clear_n": int(clear.sum()), "clear_agreement": _rate(match, clear),
            "small_n": int(small.sum()), "small_agreement": _rate(match, small),
            "quiet_n": int(quiet.sum()), "quiet_false_alarm": _rate(direction[:, i] != 0, quiet),
        }
    # Equal-total redistribution requires opposite movements AND near-zero sum.
    swap = ((issued[:, 0] * issued[:, 1] < 0) & (np.abs(issued) >= 3 - tol).all(axis=1)
            & (np.abs(issued.sum(axis=1)) <= 1 + tol))
    proxy_swap = (direction.prod(axis=1) < 0) & (np.abs(proxy.sum(axis=1)) <= 1 + tol)
    matched = proxy_swap & (direction == np.sign(issued)).all(axis=1)
    result["swap_n"] = int(swap.sum())
    result["swap_error"] = _rate(~matched, swap)
    return result


def proxy_report(tables) -> dict:
    """Paired action audit. No reference commands means agreement is unknown."""
    if "command_delta" not in tables:
        return {"has_commands": False, "n": len(tables["step"])}
    valid = tables["command_valid"]
    sent = tables["command_delta"]
    out = {"has_commands": True, "n": len(sent),
           "five_minute": _compare(sent[valid], tables["proxy_delta"][valid])}
    if "tail_proxy_delta" in tables:
        both = valid & tables["tail_valid"]
        out["last_two_minutes"] = _compare(sent[both], tables["tail_proxy_delta"][both])
    return out
