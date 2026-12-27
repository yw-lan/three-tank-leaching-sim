"""Run a closed loop, validate the exported transitions and optionally save them."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from .config import COLUMNS, VERSION, Config
from .control import DECISION_MIN, STEP_LIMIT, FixedPI
from .dataset import proxy_report, save_tables
from .env import LeachEnv
from .freeze import check
from .instruments import LAB_FIELDS


def run(config: Config, seed: int, *, output: Path | None = None) -> dict:
    baseline = check()
    if output is not None and output.exists():
        raise FileExistsError(f"Use a fresh output path: {output}")
    env = LeachEnv(config)
    pi = FixedPI()
    obs, _ = env.reset(seed=seed)
    initial = obs["window"].copy()
    for k in range(config.episode_steps):
        request = pi.request(obs["window"][-1], env.command)
        obs, r, done, cut, info = env.step(request)
        if (done or cut != (k + 1 == config.episode_steps)
                or info["time_min"] != (k + 1) * DECISION_MIN or not np.isfinite(r)):
            raise AssertionError(f"Invalid decision boundary at {k}")
    table = env.transitions(trajectory_id=str(seed))
    data = env.audit()
    np.testing.assert_array_equal(initial, table["window"][0])
    np.testing.assert_array_equal(obs["window"], table["next_window"][-1])
    np.testing.assert_array_equal(table["window"][1:], table["next_window"][:-1])
    np.testing.assert_array_equal(table["command_delta"], data["action"])
    np.testing.assert_allclose(table["reward"], data["reward"], atol=1e-12, rtol=0)
    if np.max(np.abs(data["action"])) > STEP_LIMIT + 1e-10:
        raise AssertionError("Dispatch slew limit exceeded")
    if (table["terminated"].any() or table["truncated"].sum() != 1
            or not table["truncated"][-1]):
        raise AssertionError("Invalid truncation flags")

    digest = hashlib.sha256()
    for arr in (initial, data["minute_measured"], data["initial_command"],
                data["command"], data["reward"]):
        digest.update(np.asarray(arr, dtype="<f8").tobytes())
    summary = {
        "version": VERSION, "python": platform.python_version(), "numpy": np.__version__,
        "baseline": baseline, "policy": "fixed_split_PI", "config": asdict(config),
        "seed": seed, "columns": COLUMNS, "lab_fields": LAB_FIELDS if config.labs else [],
        "minutes": info["time_min"], "steps": info["step"],
        "limited_steps": int(data["limited"].any(axis=1).sum()),
        "mean_reward": float(table["reward"].mean()),
        "score": env.evaluate(), "proxy": proxy_report(table),
        "material_balance": env.material_balance(),
        "trace_sha256": digest.hexdigest(),
    }
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        save_tables(output, table)
        np.savez_compressed(output / "audit.npz", **data)
        (output / "run.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=10023)
    parser.add_argument("--physics", choices=("v32", "flux", "v33"), default="v33")
    parser.add_argument("--disturbances", choices=("causal", "legacy"), default="causal")
    parser.add_argument("--sensitivity", choices=("none","temperature","return"), default="none")
    parser.add_argument("--beta-theta-corr", type=float, default=0.)
    parser.add_argument("--steps", type=int, default=24, help="post-warmup decisions, 1440 = 120 h")
    parser.add_argument("--delay", type=float, default=2.0, help="transport delay per link, minutes")
    parser.add_argument("--history", type=int, default=24, help="number of completed 5-min blocks")
    parser.add_argument("--warmup", type=int, default=240, help="unscored warmup in minutes")
    parser.add_argument("--extra-ph-delay", type=int, default=0)
    parser.add_argument("--labs", action="store_true")
    parser.add_argument("--mean-only", action="store_true")
    parser.add_argument("--out", type=Path, help="new directory, never overwrites a run")
    a = parser.parse_args()
    options = Config(delay_min=a.delay, history_steps=a.history, episode_steps=a.steps,
                     warmup_min=a.warmup, labs=a.labs, mean_only=a.mean_only,
                     extra_ph_delay_min=a.extra_ph_delay, physics=a.physics,
                     disturbances=a.disturbances, sensitivity=a.sensitivity,
                     beta_theta_corr=a.beta_theta_corr)
    print(json.dumps(run(options, a.seed, output=a.out), ensure_ascii=False, indent=2,
                     allow_nan=False))


if __name__ == "__main__":
    main()
