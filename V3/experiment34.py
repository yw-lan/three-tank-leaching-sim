"""Reproducible V3.3/V3.4 long trajectories and privileged conditional rollouts.

No future is selected on its pH. Every reference interval uses the unmodified
PI until the fork, then holds both previous valve setpoints for 120 min.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import numpy as np

from .config import Config
from .accelerate34 import enroll
from .control import FixedPI
from .env import LeachEnv
from .process import MinuteProcess


SEEDS = (10023, *range(34001, 34012))
H, B, N = 120, 24, 20
CHANNELS = ("M1", "M2", "M3", "Fsup", "Fmix", "Cf", "beta", "theta", "activity",
            "Csup", "Cmix", "Mtot", "load", "ph", "meas", "q1", "q2")
CLOCKS = ("load", "pair", "sup", "mix", "acid", "ore")
DRIVERS = ("Mtot", "Fsup", "Fmix", "Cf", "beta", "theta", "activity", "Csup", "Cmix")


def origins(seed):
    # One pre-drawn decision per time stratum, including out-of-band histories.
    rng = np.random.default_rng([3412, seed])
    return np.array([rng.choice(z) for z in np.array_split(np.arange(1440-H//5+1), N)])


def drivers(f):
    return (f.m_tot_th, f.fsup_true_m3h, f.fmix_true_m3h, f.cf_true_gl, f.beta_sol_true,
            f.theta_fast_true, f.mult_slow_true, f.csup_true_gl, f.cmix_true_gl)


class _Recorder(MinuteProcess):
    """Flush after each decision. No future information enters observations."""
    def advance(self, command):
        f, g = self._feed, self.feeds
        if self.options.disturbances == "causal":
            o = g.ore
            self.clocks.append((o.regime_start, o.pair_start, g.liquid[0].start,
                                g.liquid[1].start, g.acid.start, g.calcine.start,
                                g.acid.target[0], *g.calcine.target))
        row, truth = super().advance(command)
        self.rows.append((f.m1_true_th, f.m2_true_th, f.m3_true_th, *drivers(f)[1:],
                          f.m_tot_th, f.regime_id, truth[0], row[0], truth[1], truth[2]))
        return row, truth


def run_parent(directory, seed, version, save_forks=False):
    cfg = Config(disturbances=version)
    env = LeachEnv(cfg)
    p = env._process = _Recorder(cfg)
    enroll(p)
    p.rows, p.clocks = [], []
    obs, _ = env.reset(seed=seed)
    history, clocks = p.rows, p.clocks
    p.rows, p.clocks = [], []
    pi = FixedPI()
    starts = origins(seed)
    snapshots = []
    before = []
    for t in range(cfg.episode_steps):
        if save_forks and t in starts:
            snapshots.append(env.snapshot(pi))
            before.append([obs["window"][-1,0], history[-1][13], history[-1][11],
                           *env.command, *history[-1][15:17]])
        obs, *_ = env.step(pi.request(obs["window"][-1], env.command))
        history.extend(p.rows)
        clocks.extend(p.clocks)
        p.rows.clear()
        p.clocks.clear()
    b = env.material_balance()
    if max(b["relative"].values()) > 1e-8 or b["max_ph_residual"] > 1e-9:
        raise ArithmeticError("invalid trajectory balance")
    hist = np.array(history)
    score = env.evaluate()
    if not np.isfinite(hist).all():
        raise ArithmeticError("invalid history")
    if version == "legacy" and seed == 10023:
        import json
        path = Path(__file__).parent/"results"/"v33"/"closed33.json"
        if score != json.loads(path.read_text(encoding="utf-8"))["score"]:
            raise AssertionError("V3.3 regression")
    counts = p.feeds.counts if version == "causal" else {}
    np.savez_compressed(directory / f"{version}-{seed}.npz", history=hist, clocks=clocks,
                        commands=env.audit()["command"], clip_keys=list(counts),
                        clip_counts=list(counts.values()), channels=CHANNELS, seed=seed)
    print(version, seed, round(score["true"]["in_band_rate"],4), flush=True)
    return snapshots, starts, np.array(before)


def fork_rollout(snapshot, key, mode, action=(0., 0.), at=0):
    branch, _, _ = snapshot.fork(mode, seed=key)
    p, base = branch._process, branch.command
    # Open-loop hold or scheduled command. Use the exact production projection.
    from .control import project_command
    moved = project_command(base, base + action)
    if not np.allclose(moved - base, action, rtol=0., atol=1e-10):
        raise ValueError("Infeasible intervention")
    out = np.empty((H, 1+len(DRIVERS)))
    for t in range(H):
        f = p._feed
        _, truth = MinuteProcess.advance(p, base if t < at else moved)
        out[t] = truth[0], *drivers(f)
    if max(p.plant.balance()["relative"].values()) > 1e-8:
        raise ArithmeticError("fork balance")
    return out


def run_forks(directory, seed, snapshots, starts, before):
    for mode, ids in (("main", np.arange(N)), ("plan", np.arange(0,N,4))):
        data = np.array([[fork_rollout(snapshots[i], seed*10000+int(i)*100+j, mode)
                          for j in range(B)] for i in ids])
        # All futures share the same already committed minute.
        if not np.isfinite(data).all() or np.ptp(data[:,:,0], axis=1).max() != 0:
            raise AssertionError("clock or numerical mismatch")
        np.savez_compressed(directory / f"{mode}-{seed}.npz", data=data, seed=seed,
                            starts=starts[ids]*5, before=before[ids], indices=ids,
                            columns=("ph", *DRIVERS))
        print(mode, seed, len(ids)*B, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--fast", action="store_true", help="optional Linux/GCC acceleration")
    parser.add_argument("--part", choices=("parents","forks","all"), default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.fast:
        from .accelerate34 import accelerated
    with accelerated() if args.fast else nullcontext():
        for seed in args.seeds:
            if args.part != "forks":
                run_parent(args.directory, seed, "legacy")
            forks = args.part != "parents"
            info = run_parent(args.directory, seed, "causal", forks)
            if forks:
                run_forks(args.directory, seed, *info)


if __name__ == "__main__":
    main()
