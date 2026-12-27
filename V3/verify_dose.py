"""Supplement: prescribe flow at the plant boundary, outside the actual controller.

Rebuild each change origin from compare.py's original tape, then impose an
exact rectangular change relative to the realized HOLD flow each minute.
This tests dose confounding, not the ability of a physical valve to track.
"""
import argparse
from copy import deepcopy
import csv
from pathlib import Path
import numpy as np

from .compare import SEEDS, MODELS, H, MOVES, ACTIONS
from .config import Config
from .process import MinuteProcess


class _FlowReplay:
    """Test double for a metered feed directly at the tank inlet."""
    _fa1_locked = _fa2_locked = False

    def step(self, q1, q2):
        if not (20 <= q1 <= 175 and .5 <= q2 <= 105):
            raise ValueError("Invalid flow challenge")
        return None, q1, q2


def evaluate(directory):
    arms = (0, 3, 5, 7, 8)
    ys = np.empty((len(MODELS), len(SEEDS), len(arms), H))
    for i, model in enumerate(MODELS):
        sim = MinuteProcess(Config(physics=model, disturbances="legacy"))
        for s, seed in enumerate(SEEDS):
            with np.load(directory / f"{model}-{seed}.npz") as file:
                u, ref, flows = file["command"], file["y"][1, 0], file["flows"][1, 0]
            sim.reset(seed)
            for command in u:
                for _ in range(5):
                    sim.advance(command)
            for j, arm in enumerate(arms):
                branch = deepcopy(sim)
                branch.valves = _FlowReplay()
                q = flows.copy()
                length = 90 if arm >= 7 else 5
                q[:length] += MOVES[arm]
                if arm in (5,8):
                    np.testing.assert_allclose(q.sum(1), flows.sum(1), rtol=0, atol=1e-12)
                ys[i,s,j] = [branch.advance(row)[1][0] for row in q]
            np.testing.assert_allclose(ys[i,s,0], ref, rtol=0, atol=1e-12)
        print(f"Fixed doses verified: {model}", flush=True)
    with (directory / "dose.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "action", "max_abs_increment_change", "old_min", "old_max",
                    "new_min", "new_max", "old_out_min", "new_out_min", "flux_max"])
        for s, seed in enumerate(SEEDS):
            for j, arm in enumerate(arms[1:], 1):
                old, flux, new = ys[:,s,j]
                r = ys[:,s,j] - ys[:,s,0]
                w.writerow([seed, ACTIONS[arm], max(abs(r[2]-r[0])), min(old), max(old),
                            min(new), max(new), int((abs(old-3.25)>.25).sum()),
                            int((abs(new-3.25)>.25).sum()), max(flux)])
    boundary(directory)


def boundary(directory):
    """Follow up the selected 30013 transition. Vary only valve 2's realized flow."""
    seed, curves = 30013, []
    for model in MODELS:
        sim = MinuteProcess(Config(physics=model, disturbances="legacy"))
        sim.reset(seed)
        with np.load(directory / f"{model}-{seed}.npz") as f:
            for command in f["command"]:
                for _ in range(5):
                    sim.advance(command)
            hold, swap = f["flows"][1, [0,8]]
            balanced = swap.copy()
            balanced[:,1] = hold.sum(1) - swap[:,0]
            np.testing.assert_allclose(balanced.sum(1), hold.sum(1), rtol=0, atol=1e-12)
            sim.valves = _FlowReplay()
            curves.extend([f["y"][1,8], [sim.advance(row)[1][0] for row in balanced]])
    np.savetxt(directory / "boundary_flow.csv",
               np.column_stack([np.arange(1,H+1), hold, swap, balanced[:,1], *curves]),
               delimiter=",", comments="", fmt="%.14g",
               header="minute,hold_q1,hold_q2,swap_q1,swap_q2,matched_q2,v32,v32_matched,"
                      "flux,flux_matched,v33,v33_matched")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    evaluate(p.parse_args().directory)
