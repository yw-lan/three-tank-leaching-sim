"""Offline instrument check under scripted swaps. No training data or controller claims."""
from __future__ import annotations

import json
import numpy as np

from .dataset import proxy_report
from .env import make_env


def check_swaps():
    # Both polarities, both amplitudes, and rests. Each block returns to the
    # handover command. These are diagnostic inputs, not the collection policy.
    blocks = []
    for amplitude in (3.0, 6.0):
        for sign in (1, -1):
            q = sign * amplitude
            blocks.extend([(q, -q), (0, 0), (-q, q), (0, 0)])
    sequence = np.array(blocks * 18)
    cases = []
    for delay, seed in ((2, 10021), (2, 10023), (5, 10049),
                        (5, 10091), (10, 10115), (10, 10161)):
        env = make_env(delay_min=delay, episode_steps=len(sequence))
        env.reset(seed=seed)
        for request in sequence:
            env.step(request)
        t = env.transitions()
        np.testing.assert_allclose(t["command_delta"], sequence, rtol=0, atol=1e-10)
        report = proxy_report(t)["five_minute"]
        for key in ("fa1", "fa2"):
            a = report[key]
            if (a["clear_n"] != 144 or a["quiet_n"] != 144
                    or a["clear_agreement"] < 0.90 or a["quiet_false_alarm"] > 0.05):
                raise AssertionError((delay, seed, key, a))
        if report["swap_n"] != 144:
            raise AssertionError((delay, seed, report))
        cases.append({"delay_min": delay, "seed": seed, **report})
    return cases


if __name__ == "__main__":
    print(json.dumps(check_swaps(), indent=2, allow_nan=False))
