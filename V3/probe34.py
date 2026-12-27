"""Post-hoc sign check on selected conflicting natural futures; not a policy.

For every origin with strict opposite terminal 5-minute violations, choose
the first draw on each side in seed order. Replay both signs of the same
5-minute-delayed, sustained valve 2 probe on exactly the same future.
"""
from pathlib import Path
from contextlib import nullcontext
import csv
import tempfile
import argparse
import numpy as np

from .experiment34 import SEEDS, run_parent, fork_rollout


def check(directory, seed, out):
    with np.load(directory / f"main-{seed}.npz") as f:
        data, starts, before = f["data"], f["starts"], f["before"]
    with tempfile.TemporaryDirectory() as d:
        snaps, t, initial = run_parent(Path(d),seed,"causal",True)
    np.testing.assert_array_equal(starts, t*5)
    np.testing.assert_array_equal(before, initial)
    with (out/f"probes-{seed}.csv").open("w", encoding="utf8", newline="") as io:
        w = csv.writer(io)
        w.writerow(["seed","index","origin","T","branch","need","hold","plus","minus"])
        for i, snap in enumerate(snaps):
            cache = {}
            for h in (90,120):
                window = slice(h-5,h)
                z = data[i,:,window,0].mean(axis=1)
                if not (z.min() < 3. and z.max() > 3.5):
                    continue
                for sign, mask in ((1,z>3.5),(-1,z<3.)):
                    j = int(np.flatnonzero(mask)[0])
                    if j not in cache:
                        pair = []
                        for move in (6., -6.):
                            a = fork_rollout(snap, seed*10000+i*100+j, "main", (0.,move), at=5)
                            np.testing.assert_array_equal(a[:5], data[i,j,:5])
                            np.testing.assert_array_equal(a[:,1:], data[i,j,:,1:])
                            pair.append(a[:,0])
                        cache[j] = pair
                    w.writerow([seed,i,starts[i],h,j,sign,z[j],*(x[window].mean() for x in cache[j])])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--fast", action="store_true")
    a = p.parse_args()
    if a.fast:
        from .accelerate34 import accelerated
    with accelerated() if a.fast else nullcontext():
        for seed in a.seeds:
            check(a.directory,seed,a.directory)
