"""Cross replay the five inlet flows and hidden quality histories at fixed PI settings."""
from pathlib import Path
from dataclasses import replace
import argparse
import csv
from contextlib import nullcontext
import numpy as np

from .control import FixedPI
from .accelerate34 import enroll
from .env import make_env
from .experiment34 import SEEDS
from .stress34 import FlowReplay


def score(y):
    return [np.mean(np.abs(y-3.25) <= .25), np.mean(np.abs(y-3.25))]


class _Concentration:
    def __init__(self, cf):
        self.values = cf

    def apply(self, minute, sample):
        return replace(sample, cf_true_gl=float(self.values[min(minute, len(self.values)-1)]))


def replay(seed, model, overlay, steps=1440, warmup=240):
    env = make_env(disturbances=model, overlay=overlay, episode_steps=steps, warmup_min=warmup)
    enroll(env._process)
    obs, _ = env.reset(seed=seed)
    pi = FixedPI()
    for _ in range(steps):
        obs, *_ = env.step(pi.request(obs["window"][-1], env.command))
    if max(env.material_balance()["relative"].values()) > 1e-8:
        raise ArithmeticError("material imbalance")
    return score(env.audit(include_truth=True)["ph_true"])


def acid_only(directory, out):
    with (out/"acid_only.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["seed","other_inputs","cf","in_band","mae"])
        for seed in SEEDS:
            for g, other in (("legacy","causal"), ("causal","legacy")):
                with np.load(directory/f"{g}-{seed}.npz") as source:
                    overlay = _Concentration(source["history"][:,5])
                w.writerow([seed,other,g,*replay(seed,other,overlay)])
            f.flush()


def compare(directory, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out/"crossed.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["seed","flows","properties","warmup","minutes","in_band","mae"])
        for seed in SEEDS:
            tapes = {}
            for g in ("legacy", "causal"):
                with np.load(directory/f"{g}-{seed}.npz") as source:
                    tapes[g] = source["history"]
                w.writerow([seed,g,g,240,7200,*score(tapes[g][240:,13])])
            for g, other in (("legacy", "causal"), ("causal", "legacy")):
                # Sample at the final boundary is not consumed and labs are off.
                q = tapes[g][:,:5]
                overlay = FlowReplay(np.vstack((q, q[-1])))
                w.writerow([seed,g,other,240,7200,*replay(seed,other,overlay)])
            w.writerow([seed,"causal","causal",240,60,*score(tapes["causal"][240:300,13])])
            w.writerow([seed,"causal","causal",480,60,*replay(seed,"causal",None,12,480)])
            f.flush()
            print(seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fast", action="store_true")
    args = p.parse_args()
    if args.fast:
        from .accelerate34 import accelerated
    with accelerated() if args.fast else nullcontext():
        compare(args.directory, args.out)
        acid_only(args.directory, args.out)
