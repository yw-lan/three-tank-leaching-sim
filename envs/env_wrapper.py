"""Expose the V2.8 simulator with the exact command history used by its loggers."""
from __future__ import annotations

import numpy as np

from .leach_sim.dynamics import config_for_study
from .leach_sim.multi_rate_env import MultiRateLeachEnv


class LeachEnv(MultiRateLeachEnv):
    """Five-minute decisions. Use physical two-valve flow setpoints in m³/h."""

    def __init__(self, delay: float = 10, response_scale: float = 1.0):
        super().__init__(config_for_study(delay, response_scale))
        self._commands = np.empty((self.window_len, 2), dtype=np.float32)

    def reset(self, *, seed: int = 0):
        obs, raw = super().reset(seed=seed)
        # The collector uses the first command of each completed five-minute
        # interval, including the final 100 minutes before handover.
        length = self.window_len * self.decision_minutes
        rows = raw["pre_cut_diagnostics"][-length::self.decision_minutes]
        self._commands[:] = [(r["fa1_cmd_m3h"], r["fa2_cmd_m3h"]) for r in rows]
        if not np.array_equal(self._commands[-1], raw["fa2d_cmd0"]):
            raise RuntimeError("Pre-run and handover commands differ")
        obs["prev_commands"] = self._commands.copy()
        return obs, {"step": 0, "fa2d_cmd0": raw["fa2d_cmd0"].copy()}

    def step(self, action):
        command = np.asarray(action, dtype=np.float64)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("Expected two finite flow setpoints in m³/h")
        obs, reward, terminated, truncated, info = super().step(command)
        self._commands[:-1] = self._commands[1:]
        self._commands[-1] = info["fa2d_cmd_m3h"]
        obs["prev_commands"] = self._commands.copy()
        # Do not expose minute-level diagnostics through the policy interface.
        public = {k: info[k] for k in ("step", "fa2d_cmd_m3h", "pH3_meas_mean")}
        return obs, reward, terminated, truncated, public


def make_env(delay: float = 10, response_scale: float = 1.0) -> LeachEnv:
    """Set the transport delay in minutes on each link. The default is D10."""
    return LeachEnv(delay=delay, response_scale=response_scale)
