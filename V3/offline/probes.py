"""Recreate the five V3.5c counterfactual arms. Diagnostics only, never train on Y."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from ..accelerate34 import accelerated
from .behavior import Routine
from .collection import mature
from .design import N, TEST
from .reader import load_split

PLANS = np.zeros((5, 24, 2))
PLANS[:, 0] = [[0, 0], [1.5, 1.5], [-1.5, -1.5], [2, -2], [-2, 2]]


def starts(seed):
    """One reproducible decision time in each of 24 nonoverlapping time strata."""
    rng = np.random.default_rng([35142, seed])
    return 48 + 57 * np.arange(24) + rng.integers(57, size=24)


def _trajectory(seed, minute):
    env, _, obs = mature(seed).fork("exact")
    actor = Routine(seed)
    blocks = minute.reshape(N, 5, 8)
    rows = blocks.mean(1)
    times = set(starts(seed))
    samples = []
    for t in range(N):
        if t in times:
            np.testing.assert_array_equal(rows[t-24:t], obs["window"])
            snap = env.snapshot()
            outcome = []
            for plan in PLANS:
                branch, _, _ = snap.fork("exact")
                for delta in plan:
                    *_, info = branch.step(delta)
                    if info["limited"].any():
                        raise ValueError(f"Clipped probe at {seed}, step {t}")
                a = branch.audit(include_truth=True)
                measured = a["minute_measured"][-120:]
                np.testing.assert_array_equal(measured[:, 3:], minute[t*5:t*5+120, 3:])
                if max(map(abs, branch.material_balance()["relative"].values())) >= 1e-8:
                    raise ArithmeticError("Probe material imbalance")
                outcome.append((a["ph_true"][-120:], measured[:, 0],
                                a["flow_true"][-120:], a["command"][-24:]))
            y, yobs, flow, cmd = map(np.stack, zip(*outcome))
            samples.append(dict(seed=seed, step=t, X=rows[t-48:t], U=PLANS,
                                Xtail=blocks[t-48:t, -2:, 1:3].mean(1),
                                Y=y, Yobs=yobs, F=flow, commands=cmd, init=env.command))
        obs, *_ = env.step(actor.act(t, obs["window"]))
    np.testing.assert_array_equal(env.audit(include_truth=True)["minute_measured"], minute)
    print(f"{seed}  {len(samples)} origins", flush=True)
    return samples


def _batch(args):
    fast, items = args
    with accelerated() if fast else nullcontext():
        return [s for seed, minute in items for s in _trajectory(seed, minute)]


def generate(root, output, *, workers=1, fast=False):
    """Use a full, frozen routine test cohort. Keep diagnostics outside the field directory."""
    target = Path(output).resolve()
    if target.suffix.lower() != ".npz" or target.is_relative_to(Path(root).resolve()):
        raise ValueError("Choose a .npz path outside the measured dataset directory")
    if target.exists():
        raise FileExistsError(target)
    if not 1 <= workers <= len(TEST):
        raise ValueError(f"workers must be 1..{len(TEST)}")
    minute = load_split(root, "test")["minute"]
    if len(minute) != len(TEST):
        raise ValueError("The full V3.5c test cohort is required")
    tasks = [(fast, [(TEST[i], minute[i]) for i in idx])
             for idx in np.array_split(np.arange(len(TEST)), workers)]
    if workers == 1:
        samples = _batch(tasks[0])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            samples = [s for batch in pool.map(_batch, tasks) for s in batch]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        np.savez_compressed(stream, **{k: np.stack([s[k] for s in samples]) for k in samples[0]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--fast", action="store_true", help="Use Linux/GCC replay")
    args = parser.parse_args()
    generate(**vars(args))


if __name__ == "__main__":
    main()
