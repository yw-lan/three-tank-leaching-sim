"""Matched D2 experiments. Select on the feed clock alone, never on pH or effect."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import csv
import hashlib

import numpy as np

from .control import FixedPI, project_command
from .config import Config
from .process import MinuteProcess

# First eight seeds starting at 30001 with first slow-activity change at
# index 420..820 after simulation start, leaving room for a quiet reference.
SEEDS = (30001, 30003, 30005, 30007, 30012, 30013, 30014, 30016)
MODELS = ("v32", "flux", "v33")
ACTIONS = ("hold", "1+", "2+", "++", "--", "+-", "-+", "++90", "+-90")
MOVES = ((0, 0), (6, 0), (0, 6), (6, 6), (-6, -6), (6, -6), (-6, 6), (6, 6), (6, -6))
H = 120


def _branch(initial, base, j):
    sim = copy.deepcopy(initial)
    changed = project_command(base, base + MOVES[j])
    np.testing.assert_allclose(changed - base, MOVES[j], atol=1e-11)
    duration = 90 if j >= 7 else 5
    ys, actual = [], []
    tape = hashlib.sha256()
    for k in range(H):
        tape.update(repr(sim._feed).encode())
        _, truth = sim.advance(changed if k < duration else base)
        ys.append(truth[0])
        actual.append(truth[1:3])
    return np.asarray(ys), np.asarray(actual), tape.hexdigest()


def simulate(model, directory):
    sim = MinuteProcess(Config(physics=model, disturbances="legacy"))
    for seed in SEEDS:
        initial = sim.reset(seed)
        legacy_file = directory / f"v32-{seed}.npz"
        if model != "v32":
            with np.load(legacy_file) as z:
                ref = dict(z)
        a = sim.feeds._mslow_traj
        event = int(np.flatnonzero(np.abs(a - a[0]) > 1e-8)[0])
        if not 420 <= event <= 820:
            raise AssertionError("Feed clock changed")
        t = event // 5 * 5
        origins = (t - 150, t)
        pi = FixedPI()
        base = initial
        commands, pre, imposed = [], [], []
        curves, flows, entrance, tapes = [], [], [], []
        history = hashlib.sha256()
        for m in range(0, t + 1, 5):
            if m in origins:
                results = [_branch(sim, base, j) for j in range(len(MOVES))]
                if len({r[2] for r in results}) != 1:
                    raise AssertionError("Intervention changed the future feed")
                tapes.append(results[0][2])
                curves.append(np.stack([r[0] for r in results]))
                flows.append(np.stack([r[1] for r in results]))
                entrance.append(a[m:m + H])
            if m == t:
                break
            if model != "v32":
                base = ref["command"][m // 5]
            elif m:
                base = project_command(base, base + pi.request(row, base))
            commands.append(base)
            block = []
            for _ in range(5):
                history.update(repr(sim._feed).encode())
                obs, diag = sim.advance(base)
                pre.append(diag[0])
                imposed.append(diag[1:3])
                block.append(obs)
            row = np.mean(block, axis=0)
        results = dict(y=np.asarray(curves), a=np.asarray(entrance), flows=np.asarray(flows),
                       command=np.asarray(commands), pre=np.asarray(pre), event=event,
                       imposed=np.asarray(imposed), origins=np.asarray(origins),
                       feed_hashes=np.array([history.hexdigest(), *tapes]))
        if model != "v32":
            for key in ("command", "flows", "imposed", "event", "origins", "a", "feed_hashes"):
                np.testing.assert_array_equal(results[key], ref[key])
        np.savez_compressed(directory / f"{model}-{seed}.npz", **results)
        print(f"{model} seed={seed} change={event} min", flush=True)


def summarize(directory):
    y = np.empty((len(MODELS), len(SEEDS), 2, len(ACTIONS), H))
    a = np.empty((len(SEEDS), 2, H))
    origin = np.empty((len(SEEDS), 2), dtype=int)
    hashes = np.empty((len(MODELS), len(SEEDS), 3), dtype="U64")
    flows = np.empty((*y.shape[1:], 2))
    for i, model in enumerate(MODELS):
        for s, seed in enumerate(SEEDS):
            with np.load(directory / f"{model}-{seed}.npz") as z:
                y[i, s], a[s], origin[s] = z["y"], z["a"], z["origins"]
                hashes[i, s] = z["feed_hashes"]
                if i == 0:
                    flows[s] = z["flows"]
                else:
                    np.testing.assert_array_equal(flows[s], z["flows"])
    for h in hashes[1:]:
        np.testing.assert_array_equal(h, hashes[0])
    if not np.isfinite(y).all():
        raise FloatingPointError("Non-finite pH in replay")
    np.savez_compressed(directory / "channels.npz", y=y, a=a, seeds=SEEDS, origins=origin,
                        models=MODELS, actions=ACTIONS, feed_hashes=hashes[0], flows=flows)
    inc = y - y[:, :, :, :1]
    with (directory / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["from", "to", "seed", "context", "origin_min", "activity_start",
                    "activity_end", "action", "max_abs_diff", "mae_diff", "peak_min",
                    "from_max_abs", "to_max_abs", "from_in_band", "to_in_band"])
        for i, j in ((0, 1), (1, 2), (0, 2)):
            for s, seed in enumerate(SEEDS):
                for c, context in enumerate(("prior", "switch")):
                    for k, action in enumerate(ACTIONS):
                        z = inc if k else y
                        x1, x2 = z[[i, j], s, c, k]
                        delta = np.abs(x1 - x2)
                        eligible = np.all(np.abs(y[[i, j], s, c, k] - 3.25) <= .25, axis=1)
                        w.writerow([MODELS[i], MODELS[j], seed, context, origin[s,c],
                                    a[s,c,0], a[s,c,-1], action, delta.max(), delta.mean(),
                                    1 + delta.argmax(), abs(x1).max(), abs(x2).max(),
                                    *eligible.astype(int)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--model", choices=(*MODELS, "all", "summary"), default="all")
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        if args.model in ("all", model):
            simulate(model, args.directory)
    if args.model in ("all", "summary"):
        summarize(args.directory)
