"""V3.5c measured-history ARX audit, 120 min input and 120 min evaluation.

The control arms are never regression targets. One-step fitting uses only
measured training channels. Ridge 1e-4 was selected on V3.5c validation.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from .design import H, N, SIZES, TEST
from .probes import PLANS, starts
from .reader import load_split

CENTER = np.array([3.25, 96., 37., 22., 18., 1., 285., 135.])
LEVEL = np.array([.25, 25., 25., 6., 6., 5., 40., 40.])
CHANGE = np.array([.10, 6., 6., 2., 2., 2., 9., 9.])
BINS = (1, 2, 3, 6, 9, 12, 18, 24)
WIDTH = 1 + 8 * len(BINS)
ORIGINS = N - 48 - 24 + 1  # Same complete origins as the V3.5c history sweep.


def _load_index(last):
    return np.clip((last[:, 3:6].sum(1) - 41.) / 10., -1.5, 1.5)


def _moment(rows):
    x = np.lib.stride_tricks.sliding_window_view(rows, 48, axis=0).swapaxes(1, 2)[:ORIGINS]
    last = x[:, -1]
    cols = [np.ones(ORIGINS), (last - CENTER) / LEVEL]
    for a, b in zip(BINS, BINS[1:]):
        cols.append((x[:, -b:-a].mean(1) - last) / CHANGE)
    v = np.column_stack(cols)
    change = (rows[48:48+ORIGINS, 0] - last[:, 0]) / .25
    sample = np.column_stack((v, v * _load_index(last)[:, None], change))
    return sample.T @ sample


def _fit(gram, encoding):
    # For total-only, remove the split information at every lag and interaction.
    t = np.eye(2 * WIDTH)
    if encoding == "total":
        for block in (0, WIDTH):
            for i in range(block + 2, block + WIDTH, 8):
                t[i:i+2] = np.array([[1., 1.], [0., 0.]]) @ t[i:i+2] / np.sqrt(2)
    lhs = t @ gram[:-1, :-1] @ t.T
    lhs.flat[::len(lhs)+1] += 1e-4
    lhs[0, 0] -= 1e-4
    return (t.T @ np.linalg.solve(lhs, t @ gram[:-1, -1])).reshape(2, WIDTH)


def forecast(x, plans, beta):
    """Other flows persist. The change in acid first enters the next block.

    The first pH prediction is shared across arms. Future measured flow,
    issued commands, hidden variables and true pH cannot enter this function.
    """
    # Expand binned coefficients into a lag kernel, oldest to newest.
    kernel = np.zeros((2, H, 8))
    kernel[:, -1] = beta[:, 1:9] / LEVEL
    for j, (a, b) in enumerate(zip(BINS, BINS[1:])):
        coeff = beta[:, 9+8*j:17+8*j] / CHANGE
        kernel[:, -b:-a] = coeff[:, None] / (b - a)
        kernel[:, -1] -= coeff
    kernel *= .25
    kernel[0, -1, 0] += 1.
    load = _load_index(x[:, -1])
    weights = kernel[0] + load[:, None, None] * kernel[1]
    bias = .25 * (beta[0, 0] + load * beta[1, 0])
    n, arms, horizon, _ = plans.shape
    z = np.empty((n, arms, H + horizon, 8))
    z[:, :, :H] = x[:, None, -H:] - CENTER
    z[:, :, H:] = z[:, :, H-1:H]
    z[:, :, H:, 1:3] += np.cumsum(plans, axis=2)
    for t in range(horizon):
        z[:, :, H+t, 0] = bias[:, None] + np.einsum("npij,nij->np", z[:, :, t:t+H], weights)
    return z[:, :, H:, 0] + 3.25


def scores(pred, truth):
    """Minute truth and block predictions for risk and ranking, block RMSE."""
    def cost(y):
        d = abs(y - 3.25)
        return (d + (d > .25) + np.maximum(4*d - 1., 0)).mean(-1)

    observed = truth.reshape(*truth.shape[:2], 24, 5).mean(-1)
    residual = pred - observed
    effect_error = residual[:, 1:] - residual[:, :1]
    unsafe = (abs(truth - 3.25) > .25).any(-1)
    alarm = (abs(pred - 3.25) > .25).any(-1)
    actual, estimated = cost(truth), cost(pred)
    i, j = np.triu_indices(5, 1)
    gap = estimated[:, i] - estimated[:, j]
    wrong = np.where(abs(gap) < 1e-10, .5, gap * (actual[:, i] - actual[:, j]) < 0)
    ties = estimated <= estimated.min(1, keepdims=True) + 1e-10
    chosen = (actual * ties).sum(1) / ties.sum(1)
    return dict(count=len(truth), hold_rmse=np.sqrt(np.mean(residual[:, 0] ** 2)),
                sync_rmse=np.sqrt(np.mean(effect_error[:, :2] ** 2)),
                swap_rmse=np.sqrt(np.mean(effect_error[:, 2:] ** 2)),
                unsafe=unsafe.mean(), miss=(unsafe & ~alarm).sum() / max(1, unsafe.sum()),
                alarm=(~unsafe & alarm).sum() / max(1, (~unsafe).sum()),
                regret=(chosen - actual.min(1)).mean(), pair_error=wrong.mean(),
                swap_pair_error=wrong[:, -1].mean())


def evaluate(root, probes, *, sizes=None):
    test = load_split(root, "test")["rows"]
    if len(test) != len(TEST):
        raise ValueError("Use a full V3.5c test cohort")
    with np.load(probes, allow_pickle=False) as data:
        x, u, y = data["X"], data["U"], data["Y"]
        np.testing.assert_array_equal(data["seed"], np.repeat(TEST, 24))
        np.testing.assert_array_equal(data["step"], np.concatenate([starts(s) for s in TEST]))
    expected = np.stack([rows[t+H-48:t+H] for s, rows in zip(TEST, test) for t in starts(s)])
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(u, np.broadcast_to(PLANS, (len(x), *PLANS.shape)))
    if y.shape != (len(x), 5, 120) or not np.isfinite(y).all():
        raise ValueError("Invalid diagnostic outcomes")
    out = []
    for group in ("rec", "mix"):
        train = load_split(root, regular=group == "rec")["rows"]
        choices = [n for n in SIZES if n <= len(train)]
        sizes = choices if sizes is None else sizes
        if not sizes or any(n not in choices for n in sizes):
            raise ValueError(f"Choose sizes from {choices}")
        sums = np.zeros((2*WIDTH + 1, 2*WIDTH + 1))
        for n, rows in enumerate(train[:max(sizes)], 1):
            sums += _moment(rows[H:])
            if n in sizes:
                for kind in ("mean5", "total"):
                    beta = _fit(sums / (n * ORIGINS), kind)
                    pred = forecast(x, u, beta)
                    if not np.isfinite(pred).all():
                        raise ArithmeticError("Nonfinite ARX forecast")
                    out.append(dict(n=n, group=group, hist=120, encoding=kind,
                                    minutes=120, **scores(pred, y)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("probes", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = evaluate(args.root, args.probes, sizes=args.sizes)
    for row in rows:
        print("{n:3d} {group} {encoding:6s} sync={sync_rmse:.6f} swap={swap_rmse:.6f} "
              "miss={miss:.2%} swap misrank={swap_pair_error:.2%}".format(**row))
    if args.output:
        if args.output.suffix.lower() != ".csv":
            parser.error("--output must be a .csv file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
