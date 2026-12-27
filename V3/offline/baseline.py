"""NumPy V3.5c continuous IQL and Gaussian BC baselines.

Rows are ordered [state, next_state, measured_delta_1, measured_delta_2,
measured_reward]. Each final next_state belongs to the same episode: the
five-day collection limit is a truncation, so the value target bootstraps.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np

from .design import H, N

GAMMA, TAU, BETA, EMA = 0.97, 0.70, 3., 0.005
LR, BATCH, HID, STEPS = 0.0007, 128, 64, 6000
RUNS = (11, 22, 33)
HIST = (60, 120, 180, 240)

# pH, total acid, offset from 72/28, total ore, three ore flows and two liquids.
MAT = np.array([
    [1, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0],
    [0, .28, -.72, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0, 0],
    *np.eye(8)[3:],
]).T.copy()
CENTER = np.array([3.25, 132.8, 0, 41, 22.5, 18.5, 0, 285, 135.])
SCALE = np.array([.25, 40, 7., 10, 6, 6, 5, 50, 50.])
DELTA = np.array([.15, 8, 4., 3, 3, 3, 3, 12, 12.])
BLOCKS = ((1, 2), (2, 4), (4, 7), (7, 13), (13, 24))
HISTORY_BLOCKS = ((1, 2), (2, 4), (4, 7), (7, 12), (12, 24), (24, 36), (36, 48))


def features(window, history_min=None):
    """Convert completed eight-channel rows to scaled causal features.

    None selects the main 54-feature baseline. An explicit duration selects
    the separate 72-feature history experiment, including for 120 minutes.
    """
    if history_min is None:
        length, bins = H, BLOCKS
    elif history_min in HIST:
        length, bins = int(history_min) // 5, HISTORY_BLOCKS
    else:
        raise ValueError(f"history_min must be None or one of {HIST}")
    w = np.asarray(window)
    if w.ndim < 2 or w.shape[-1] != 8 or w.shape[-2] < length:
        raise ValueError(f"Expected at least {length} completed eight-channel rows")
    z = w[..., -length:, :] @ MAT
    current = z[..., -1, :]
    parts = [(current - CENTER) / SCALE]
    for a, b in bins:
        if b <= length:
            parts.append((current - z[..., -b:-a, :].mean(-2)) / DELTA)
        else:
            parts.append(np.zeros_like(current))
    return np.clip(np.concatenate(parts, -1), -5, 5).astype(np.float32)


def pack(data, history_min=None):
    """Pack one load_split result in trajectory order, never across a boundary.

    Main baseline: 1440 x 111 rows per episode. For any explicit history_min
    the first 24 decisions are dropped so all ablations share the exact same
    1416 origins and 147-column layout.
    """
    width = H if history_min is None else 48
    skip = width - H
    count = N - skip
    columns = 111 if history_min is None else 147
    out = np.empty((len(data["rows"]) * count, columns), np.float32)
    if data["terminated"].any():
        raise ValueError("This continuing-task baseline expects only time truncations")
    for i, rows in enumerate(data["rows"]):
        w = np.lib.stride_tricks.sliding_window_view(rows, width, axis=0).swapaxes(1, 2)
        x = features(w, history_min)
        out[i * count:(i + 1) * count] = np.column_stack((
            x[:-1], x[1:], data["proxy_delta"][i, skip:], data["reward"][i, skip:],
        ))
    return out


def forward(w, x, back=True):
    h = np.maximum(x @ w[0] + w[1], 0)
    g = np.maximum(h @ w[2] + w[3], 0)
    pred = g @ w[4] + w[5]
    return (pred, (x, h, g)) if back else pred


class Net:
    """Two hidden ReLU layers and Adam with per-network norm clipping."""

    def __init__(self, rng, inp, out):
        weights = []
        for i, (m, n) in enumerate([(inp, HID), (HID, HID), (HID, out)]):
            scale = np.sqrt(2 / m) if i != 2 else .04 / np.sqrt(m)
            w = rng.standard_normal((m, n)).astype(np.float32) * np.float32(scale)
            weights.extend([w, np.zeros(n, np.float32)])
        self.shapes = [w.shape for w in weights]
        self.bounds = np.cumsum([0] + [w.size for w in weights])
        self.p = np.concatenate([a.ravel() for a in weights])
        self.g = np.empty_like(self.p)
        self.m = np.zeros_like(self.p)
        self.v = np.zeros_like(self.p)
        self.w = self.views(self.p)
        self.grad = self.views(self.g)
        self.t = 0

    def views(self, p):
        return [p[a:b].reshape(s) for a, b, s in zip(self.bounds, self.bounds[1:], self.shapes)]

    def learn(self, cache, d, lr):
        x, h, g = cache
        grad = self.grad
        grad[4][:] = g.T @ d
        grad[5][:] = d.sum(0)
        dh = (d @ self.w[4].T) * (g > 0)
        grad[2][:] = h.T @ dh
        grad[3][:] = dh.sum(0)
        dx = (dh @ self.w[2].T) * (h > 0)
        grad[0][:] = x.T @ dx
        grad[1][:] = dx.sum(0)
        norm = np.linalg.norm(self.g)
        if norm > 10:
            self.g *= 10. / norm
        self.t += 1
        self.m *= .9
        self.m += .1 * self.g
        self.v *= .999
        self.v += .001 * (self.g * self.g)
        self.p -= lr / (1 - .9**self.t) * self.m / (np.sqrt(self.v / (1 - .999**self.t)) + 1e-8)

    def __call__(self, x):
        return forward(self.w, x)


def train(pack, seed, steps=STEPS, also_bc=True):
    """Return IQL actor, matched BC actor (or []), and minibatch diagnostics."""
    if (pack.ndim != 2 or pack.shape[1] not in (111, 147) or not len(pack)
            or pack.dtype != np.float32 or not np.isfinite(pack).all()):
        raise ValueError("Expected finite nonempty float32 rows produced by pack()")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    dim = (pack.shape[1] - 3) // 2
    init, act, sampling = [
        np.random.default_rng(s) for s in np.random.SeedSequence([37511, seed]).spawn(3)
    ]
    actor = Net(act, dim, 2)
    bc = Net(act, dim, 2) if also_bc else None
    if bc:
        bc.p[:] = actor.p
    v = Net(init, dim, 1)
    qs = [Net(init, dim + 2, 1) for _ in range(2)]
    target = [q.p.copy() for q in qs]
    target_w = [q.views(p) for q, p in zip(qs, target)]
    diag = []
    clock = perf_counter()
    for step in range(1, steps + 1):
        batch = pack[sampling.integers(len(pack), size=BATCH)]
        s, s1 = batch[:, :dim], batch[:, dim:2 * dim]
        a, r = batch[:, -3:-1], batch[:, -1:]
        sa = np.column_stack((s, a / 3))
        qstar = np.minimum(forward(target_w[0], sa, False), forward(target_w[1], sa, False))
        val, vc = v(s)
        adv = qstar - val
        y = r + GAMMA * forward(v.w, s1, False)
        weight = np.minimum(np.exp(np.minimum(BETA * adv, 6)), 100)
        lr = np.float32(LR * (1 - .85 * step / steps))

        # Expectile regression and twin Bellman updates use pre-update predictions.
        asym = np.where(adv > 0, np.float32(TAU), np.float32(1 - TAU))
        v.learn(vc, -2 * adv * asym / BATCH, lr)
        for q, p in zip(qs, target):
            qa, qc = q(sa)
            q.learn(qc, 2 * (qa - y) / BATCH, lr)
            p += EMA * (q.p - p)

        # Fixed-variance Gaussian means, matched initial parameters and batches.
        pred, ac = actor(s)
        actor.learn(ac, (pred - a) * weight / BATCH, lr)
        if bc:
            mu, cache = bc(s)
            bc.learn(cache, (mu - a) / BATCH, lr)
        if step % 200 == 0 or step == steps:
            diag.append(dict(
                step=step, qmean=float(qstar.mean()), vmean=float(val.mean()),
                td=float(np.square(qa - y).mean()), adv_std=float(adv.std()),
                weight_max=float(weight.max()), weight_mean=float(weight.mean()),
                actor_mse=float(np.square(pred - a).mean()),
                eff_frac=float(weight.mean()**2 / np.square(weight).mean()),
                seconds=perf_counter() - clock,
            ))
    if not all(np.isfinite(x.p).all() for x in [*qs, actor, v] + ([bc] if bc else [])):
        raise FloatingPointError("Nonfinite learned parameter")
    return actor.w, (bc.w if bc else []), diag


def _validate_actor(w):
    shapes = [(HID,), (HID, HID), (HID,), (HID, 2), (2,)]
    if (len(w) != 6 or w[0].shape not in ((54, HID), (72, HID))
            or [a.shape for a in w[1:]] != shapes
            or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in w)):
        raise ValueError("Invalid actor weights")


def save_actor(path, w):
    """Store just the six actor arrays, as in V3.5c."""
    _validate_actor(w)
    np.savez_compressed(path, **{f"p{i}": z for i, z in enumerate(w)})


def load_actor(path):
    with np.load(path, allow_pickle=False) as f:
        if sorted(f.files) != [f"p{i}" for i in range(6)]:
            raise ValueError("Expected p0 through p5")
        w = [f[f"p{i}"] for i in range(6)]
    _validate_actor(w)
    return w


def action(w, window, history_min=None):
    """Return the clipped request. The plant dispatcher applies its own limits."""
    x = features(window, history_min)
    if x.shape[-1] != w[0].shape[0]:
        raise ValueError("Actor and history mode disagree")
    return np.clip(forward(w, x, False), -9, 9)
