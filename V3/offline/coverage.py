"""Held-out action coverage using only the released eight DCS channels.

From the repository root run python -m V3.offline.coverage DATA --output support.csv.
The clock_center subset uses pre-decision observations. The swap subset is
retrospective and must not be used as a policy input. Confidence intervals
resample complete query trajectories with both training pools held fixed.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .design import H, SIZES
from .reader import load_split

# Current channels, 15 min pH change, 30 min ore change.
_BASE = np.array([.10, 8., 8., 2., 2., 2., 20., 20., .08, 2.])
# Window means plus changes between its two halves in pH, ore and acid.
_HIST = np.r_[_BASE[:8], .08, 2., 6.]
_LIMITS = np.r_[_BASE, _HIST, _HIST]
_WINDOWS = (("base", 10), ("W30", 21), ("W60", 32))


def _labels(delta, threshold):
    """0 to tank 1, 1 to tank 2, 2 both up, 3 both down, -1 other."""
    tol = 4 * np.spacing(175.)
    pos = delta >= threshold - tol
    neg = delta <= -threshold + tol
    swap = np.abs(delta.sum(1)) <= .5 + tol
    return np.select([swap & pos[:, 0] & neg[:, 1], swap & neg[:, 0] & pos[:, 1],
                      pos.all(1), neg.all(1)], [0, 1, 2, 3], default=-1)


def _features(rows):
    """Column i+1 is needed only for the label, never for matching."""
    i = np.arange(H - 1, len(rows) - 1)
    ore = rows[:, 3:6].sum(1)
    cols = [rows[i], rows[i, 0] - rows[i - 3, 0], ore[i] - ore[i - 6]]
    for span in (6, 12):
        w = rows[i[:, None] - np.arange(span - 1, -1, -1)]
        change = w[:, span // 2:].mean(1) - w[:, :span // 2].mean(1)
        cols.extend([w.mean(1), change[:, 0], change[:, 3:6].sum(1), change[:, 1:3].sum(1)])
    return np.column_stack(cols)


def _sample(episodes, *, query=False, threshold=1.):
    parts = []
    for episode, rows in enumerate(episodes):
        x = _features(rows)
        label = _labels(np.diff(rows[H - 1:, 1:3], axis=0), 1. if query else threshold)
        ids = np.full(len(x), episode)
        if query:
            swap = (label == 0) | (label == 1)
            center = ((np.arange(len(x)) % 6 == 0) & (x[:, 0] >= 3.15)
                      & (x[:, 0] <= 3.35) & (np.abs(x[:, 9]) < 2))
            keep = swap | center
            parts.append((x[keep], label[keep], ids[keep], swap[keep], center[keep]))
        else:
            keep = label >= 0
            parts.append((x[keep], label[keep], ids[keep]))
    return tuple(np.concatenate(cols) for cols in zip(*parts))


def _counts(train, queries, sizes):
    """Count distinct source episodes per action, query and training prefix."""
    x, labels, ids = train
    counts = np.zeros((len(sizes), len(_WINDOWS), len(queries), 5), dtype=np.int32)
    order = np.argsort(x[:, 0])
    ph = x[order, 0]
    # Broad filter first, then exact inclusive rectangular tolerances.
    left = np.searchsorted(ph, queries[:, 0] - .100001)
    right = np.searchsorted(ph, queries[:, 0] + .100001)
    for j, q in enumerate(queries):
        hit = order[left[j]:right[j]]
        for k in (1, 2, 3, 4):
            hit = hit[np.abs(x[hit, k] - q[k]) <= _BASE[k]]
        start = 0
        for wi, (_, end) in enumerate(_WINDOWS):
            subset = slice(start, end)
            hit = hit[(np.abs(x[hit, subset] - q[subset]) <= _LIMITS[subset]).all(1)]
            if not len(hit):
                break
            start = end
            source, action = ids[hit], labels[hit]
            for k in range(5):
                # k=4 is either synchronous direction, counted once per source.
                eligible = action == k if k < 4 else action >= 2
                unique = np.unique(source[eligible])
                counts[:, wi, j, k] = np.searchsorted(unique, sizes)
    return counts


def _metrics(values, minimum, swap_labels=None):
    to1, to2, up, down, sync = (values >= minimum).T
    result = {"three": to1 & to2 & sync, "four": to1 & to2 & up & down}
    if swap_labels is not None:
        result["opposite_sync"] = np.where(swap_labels == 0, to2, to1) & sync
    return result


def _paired(sizes, queries, rec, mix, n_test):
    _, labels, ids, swap, center = queries
    draw = np.random.default_rng(350501).integers(n_test, size=(5000, n_test))
    summary = []
    for idx, size in enumerate(sizes):
        for name, mask in (("swap", swap), ("clock_center", center)):
            episode = ids[mask]
            if not len(episode):
                continue
            n = np.bincount(episode, minlength=n_test)[draw].sum(1)
            valid = n > 0  # In small sets a draw may have no such queries.
            current = labels[mask] if name == "swap" else None
            for wi, (window, _) in enumerate(_WINDOWS):
                for minimum in (1, 2):
                    a, b = (_metrics(pool[idx, wi, mask], minimum, current)
                            for pool in (rec, mix))
                    for key in a:
                        diff = b[key].astype(int) - a[key].astype(int)
                        totals = np.bincount(episode, weights=diff, minlength=n_test)
                        dist = totals[draw[valid]].sum(1) / n[valid]
                        lo, hi = np.quantile(dist, [.025, .975])
                        summary.append(dict(train_n=size, query=name, window=window,
                                            min_seeds=minimum, metric=key, n=len(episode),
                                            rec=float(a[key].mean()), mix=float(b[key].mean()),
                                            gain=float(diff.mean()), ci_lo=float(lo), ci_hi=float(hi)))
    return summary


def coverage(root, *, sizes=None, threshold=1.):
    """Compare nested mix and paired regular prefixes. Rates range from 0 to 1.

    Changing threshold affects training actions only. Each class must have
    at least min_seeds sources. The same source may contribute to several
    classes. Empty query cohorts are omitted rather than labelled as failures.
    """
    if threshold not in (1., .75):
        raise ValueError("Use threshold 1.0 or 0.75 m³/h")
    test = load_split(root, "test")["rows"]
    train = load_split(root)["rows"]
    available = [n for n in SIZES if n <= len(train)] or [len(train)]
    sizes = tuple(available if sizes is None else sizes)
    if (not sizes or len(set(sizes)) != len(sizes) or
            any(not isinstance(n, (int, np.integer)) or n not in available for n in sizes)):
        raise ValueError(f"Choose distinct training sizes from {available}")
    # The same handover in both pools is required, but never in a test case.
    regular = load_split(root, regular=True)["rows"]
    if not np.array_equal(train[:, :H], regular[:, :H]):
        raise ValueError("Unpaired training handovers")
    origins = {rows[:H].tobytes() for rows in (*train, *test)}
    if len(origins) != len(train) + len(test):
        raise ValueError("Duplicate handover in training or test data")
    queries = _sample(test, query=True)
    rec, mix = (_counts(_sample(rows[:max(sizes)], threshold=threshold), queries[0], sizes)
                for rows in (regular, train))
    return _paired(sizes, queries, rec, mix, len(test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory with the released field files")
    parser.add_argument("--sizes", nargs="+", type=int, help="Training prefixes (default all)")
    parser.add_argument("--threshold", type=float, choices=(1., .75), default=1.,
                        help="Per-valve training action threshold in m³/h")
    parser.add_argument("--output", type=Path, help="Write all comparisons as CSV")
    args = parser.parse_args()
    rows = coverage(args.root, sizes=args.sizes, threshold=args.threshold)
    if not rows:
        parser.error("No eligible test queries")
    print(f"60 min, three classes, >=1 source per class, threshold={args.threshold}")
    for row in rows:
        if (row["window"], row["metric"], row["min_seeds"]) == ("W60", "three", 1):
            print("{train_n:3d}  {query:12s}  n={n}  rec={rec:.2%}  mix={mix:.2%}"
                  "  gain={gain:+.2%}  95% CI [{ci_lo:+.2%}, {ci_hi:+.2%}]".format(**row))
    if args.output:
        if args.output.suffix.lower() != ".csv":
            parser.error("--output must name a .csv file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
