"""Read V3.6 and V3.5c measured-only trajectories.

The eight channels are pH3, Fa1, Fa2, M1, M2, M3, Fsup, Fmix. The next
five minutes supply both the proxy action and the measured reward. Only
the completed history in window is available when choosing a new action.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .design import H, N, SIZES, TRAIN

SHAPE = dict(rows=(H + N, 8), minute=(N * 5, 8), proxy_delta=(N, 2),
             tail_proxy_delta=(N, 2), tail_valid=(N,), reward=(N,),
             terminated=(N,), truncated=(N,))
_FLAGS = {"tail_valid", "terminated", "truncated"}


def _readonly(data):
    for x in data.values():
        x.setflags(write=False)
    return data


def _read(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(SHAPE) or len(archive.files) != len(SHAPE):
            raise ValueError(f"{path}: unexpected or missing fields")
        data = {k: archive[k] for k in SHAPE}
    rows = data["rows"]
    if rows.ndim != 3 or len(rows) == 0:
        raise ValueError(f"{path}: expected a nonempty batch of trajectories")
    b = len(rows)
    for k, shape in SHAPE.items():
        x = data[k]
        dtype = bool if k in _FLAGS else np.float64
        if x.shape != (b, *shape) or x.dtype != dtype or not np.isfinite(x).all():
            raise ValueError(f"{path}: invalid {k} (shape, dtype or nonfinite value)")

    def check(k, expected):
        if not np.allclose(data[k], expected, rtol=0, atol=1e-12):
            raise ValueError(f"{path}: inconsistent {k}")

    blocks = data["minute"].reshape(b, N, 5, 8)
    if not np.allclose(rows[:, H:], blocks.mean(axis=2), rtol=0, atol=1e-12):
        raise ValueError(f"{path}: rows disagree with measured five-minute means")
    check("proxy_delta", np.diff(rows[:, H - 1:, 1:3], axis=1))
    tail = blocks[:, :, -2:, 1:3].mean(axis=2)
    check("tail_proxy_delta", np.diff(tail, axis=1, prepend=tail[:, :1]))
    d = np.abs(blocks[..., 0] - 3.25) / 0.25
    check("reward", -(0.25 * d + (d > 1) + np.maximum(d - 1, 0)).mean(axis=2))
    check("terminated", False)
    check("truncated", np.arange(N) == N - 1)
    check("tail_valid", np.arange(N) > 0)
    return data


def load(path):
    """Read and validate one NPZ archive. No manifest or simulator is required."""
    return _readonly(_read(path))


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def load_split(root, split="train", *, n=None, regular=False):
    """Return one verified split. n selects a nested training prefix.

    regular=True reconstructs the matched routine-only training set. It
    replaces entire episodes in memory and never concatenates branches.
    Validation and test files already contain routine trajectories only.
    """
    root = Path(root)
    smoke = (root / "SMOKE").is_file()
    sizes = (2,) if smoke else SIZES
    if split not in ("train", "valid", "test"):
        raise ValueError("split must be train, valid or test")
    if split != "train" and (n is not None or regular):
        raise ValueError("n and regular are training options only")
    if n is not None and (not _integer(n) or n not in sizes):
        raise ValueError(f"n must be one of {sizes}")

    data = _read(root / f"{split}.npz")
    b = len(data["rows"])
    if split != "train":
        expected = 1 if smoke else {"valid": 12, "test": 24}[split]
        if b != expected:
            raise ValueError(f"{split}: expected {expected} trajectories, found {b}")
        return _readonly(data)
    if b not in sizes or (n is not None and n > b):
        raise ValueError(f"Cannot load n={n} from a training archive with {b} trajectories")

    if regular:
        index = [int(i) for i in (root / "pair_index.txt").read_text(encoding="utf-8").split()]
        expected = [1] if smoke else [i for i, (_, mode) in enumerate(TRAIN[:b]) if mode == "light"]
        if index != expected:
            raise ValueError("pair_index.txt disagrees with the frozen trajectory assignment")
        other = load(root / "replacements.npz")
        if len(other["rows"]) != len(index):
            raise ValueError("Wrong number of routine replacements")
        for j, i in enumerate(index):
            if (not np.array_equal(data["rows"][i, :H], other["rows"][j, :H])
                    or not np.array_equal(data["minute"][i, :, 3:], other["minute"][j, :, 3:])):
                raise ValueError(f"Unmatched prehistory or exogenous flows at train index {i}")
        for k in SHAPE:
            data[k][index] = other[k]
    if n is not None and n < b:
        data = {k: v[:n].copy() for k, v in data.items()}
    return _readonly(data)


def paired_regular(root, *, n=None):
    """Read the reference training set on the same ordered parent trajectories."""
    return load_split(root, n=n, regular=True)


def transitions(data, episode, history_min=120):
    """Return one trajectory with aligned decision windows and following labels.

    Each window ends at time_min. Longer histories skip unavailable starts
    instead of padding or borrowing rows from other episodes. time_min keeps
    the original handover origin, including for 180 or 240 minute windows.
    """
    if not _integer(episode) or not 0 <= episode < len(data["rows"]):
        raise IndexError("episode is outside this split")
    if (not _integer(history_min) or history_min <= 0 or history_min % 5
            or history_min >= 5 * (N + H)):
        raise ValueError("history_min must be a positive multiple of 5 leaving at least one step")
    h = int(history_min) // 5
    skip = max(0, h - H)
    rows = data["rows"][episode, H + skip - h:]
    w = np.lib.stride_tricks.sliding_window_view(rows, h, axis=0).swapaxes(1, 2)
    labels = {k: data[k][episode, skip:] for k in SHAPE if k not in ("rows", "minute")}
    return dict(window=w[:-1], next_window=w[1:], time_min=5 * np.arange(skip, N), **labels)


def _pair(x):
    a = np.asarray(x)
    if (a.shape[-1:] != (2,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all()):
        raise ValueError("Expected finite real actions with final dimension 2")
    return a.astype(np.float64, copy=False)


def to_total_split(action):
    """Map (..., 2) measured deltas to total and offset from the 72/28 split."""
    a = _pair(action)
    s = a[..., 0] + a[..., 1]
    return np.stack((s, a[..., 0] - 0.72 * s), axis=-1)


def from_total_split(total_split):
    """Recover valve deltas in m³/h. This linear transform does no projection."""
    a = _pair(total_split)
    s, z = a[..., 0], a[..., 1]
    return np.stack((0.72 * s + z, 0.28 * s - z), axis=-1)


def summary(data):
    """Measured pH statistics over the full post-handover period."""
    ph = data["minute"][:, :, 0]
    return (f"{len(ph)} 条，{len(ph)*N:,} 步，{ph.size:,} 分钟，"
            f"实测分钟合格率 {np.mean((ph >= 3.0) & (ph <= 3.5)):.4%}，"
            f"实测分钟 MAE {np.mean(np.abs(ph - 3.25)):.6f}")
