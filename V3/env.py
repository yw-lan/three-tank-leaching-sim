"""V3.1/3.2 decision boundary. A step always takes a requested increment in m³/h."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import numpy as np
from .config import Config
from .control import DECISION_MIN, FixedPI, project_command, reward, validate_pair, metrics
from .dataset import build_transitions
from .process import MinuteProcess


class LeachEnv:
    """A policy gets only a copy of the completed DCS window and optional lab reports.

    command is separate dispatcher memory. Never concatenate it onto the history.
    Evaluation and export methods are for collectors, outside the policy loop.
    """

    def __init__(self, config: Config | None = None, *, overlay=None):
        self.config = config or Config()
        self._process = MinuteProcess(self.config, overlay)
        self._ready = False

    def _check(self):
        if not self._ready:
            raise RuntimeError("Call reset() first")

    @property
    def command(self):
        self._check()
        return self._u.copy()

    def _interval(self, issued):
        samples = np.empty((DECISION_MIN, 8))
        truth = np.empty((DECISION_MIN, 5))
        for j in range(DECISION_MIN):
            samples[j], truth[j] = self._process.advance(issued)
        if not (np.isfinite(samples).all() and np.isfinite(truth).all()):
            self._ready = False
            raise FloatingPointError("Non-finite process output; reset required")
        return samples, truth

    def _observation(self):
        n = self._n
        obs = {"window": self._rows[n:n + self.config.history_steps].copy()}
        if self.config.labs:
            obs["lab"] = self._labs[n].copy()
        return obs

    def reset(self, *, seed=0):
        if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0):
            raise ValueError("seed must be a non-negative integer")
        self._ready = False
        self._seed = int(seed)
        self._n = 0
        cfg = self.config
        h, n = cfg.history_steps, cfg.episode_steps
        self._rows = np.empty((h + n, 8))
        self._u = self._process.reset(self._seed)
        controller = FixedPI()
        cut_steps = cfg.warmup_min // DECISION_MIN
        # First interval holds the nominal command. No synthetic history padding.
        for i in range(cut_steps):
            if i:
                du = controller.request(row, self._u)
                self._u = project_command(self._u, self._u + du)
            samples, _ = self._interval(self._u)
            row = samples.mean(axis=0)
            if i >= cut_steps - h:
                self._rows[i - cut_steps + h] = row

        self._commands = np.empty((n + 1, 2))
        self._commands[0] = self._u
        self._requested = np.empty((n, 2))
        self._limited = np.empty((n, 2), dtype=bool)
        self._minutes = np.empty((n * DECISION_MIN, 8))
        self._truth = np.empty((n * DECISION_MIN, 5))
        self._rewards = np.empty(n)
        if cfg.labs:
            self._labs = np.empty((n + 1, 6))
            self._labs[0] = self._process.report
        self._ready = True
        return self._observation(), {"step": 0, "time_min": 0}

    def snapshot(self, policy=None):
        """Privileged decision-boundary copy. Supply the controller to preserve its memory."""
        self._check()
        return DecisionSnapshot(*deepcopy((self, policy)))

    def step(self, delta):
        """Request a change relative to the last issued setpoint. Zero means hold."""
        self._check()
        i = self._n
        if i >= self.config.episode_steps:
            raise RuntimeError("Episode truncated; reset before stepping again")
        request = validate_pair(delta)
        return self._issue(self._u + request, request)

    def step_absolute(self, target):
        """Dispatch an absolute setpoint without rounding at the seat threshold."""
        self._check()
        if self._n >= self.config.episode_steps:
            raise RuntimeError("Episode truncated; reset before stepping again")
        target = validate_pair(target)
        return self._issue(target, target - self._u)

    def _issue(self, target, request):
        i = self._n
        issued = project_command(self._u, target)
        action = issued - self._u
        limited = issued != target
        # Finish all validation before advancing the plant, instruments or clock.
        start = i * DECISION_MIN
        samples, truth = self._interval(issued)
        r = reward(samples[:, 0], mean_only=self.config.mean_only)
        self._requested[i] = request
        self._limited[i] = limited
        self._commands[i + 1] = issued
        self._u = issued
        self._minutes[start:start + DECISION_MIN] = samples
        self._truth[start:start + DECISION_MIN] = truth
        self._rows[self.config.history_steps + i] = samples.mean(axis=0)
        self._rewards[i] = r
        self._n = i + 1
        if self.config.labs:
            self._labs[self._n] = self._process.report
        info = {"step": self._n, "time_min": self._n * DECISION_MIN,
                "command": issued.copy(), "action": action, "limited": limited}
        return self._observation(), r, False, self._n == self.config.episode_steps, info

    def _collected(self):
        self._check()
        if self._n == 0:
            raise RuntimeError("No completed post-handover intervals")
        return self._n

    def material_balance(self):
        """Privileged physical diagnostics, including warmup. Never part of observations."""
        self._check()
        if self.config.physics == "v32":
            return None
        return self._process.plant.balance()

    def audit(self, *, include_truth=False):
        """Return detached audit arrays. Extra truth requires an explicit opt-in."""
        n = self._collected()
        minutes = n * DECISION_MIN
        u = self._commands[:n + 1]
        out = dict(initial_command=u[0].copy(), command=u[1:].copy(),
                   requested_delta=self._requested[:n].copy(), action=np.diff(u, axis=0),
                   limited=self._limited[:n].copy(),
                   minute_measured=self._minutes[:minutes].copy(),
                   reward=self._rewards[:n].copy())
        if include_truth:
            x = self._truth[:minutes]
            out.update(ph_true=x[:, 0].copy(), flow_true=x[:, 1:3].copy(),
                       locked=x[:, 3:5].copy())
        return out

    def transitions(self, *, trajectory_id="0"):
        """Export the observed prefix. Only an actual time limit sets truncated."""
        n = self._collected()
        h = self.config.history_steps
        t = build_transitions(self._rows[:h + n], history_steps=h,
                              commands=self._commands[1:n + 1], initial_command=self._commands[0],
                              minute_rows=self._minutes[:DECISION_MIN * n],
                              mean_only=self.config.mean_only, trajectory_id=trajectory_id)
        t["truncated"][-1] = n == self.config.episode_steps
        if self.config.labs:
            t["lab"] = self._labs[:n].copy()
            t["next_lab"] = self._labs[1:n + 1].copy()
        return t

    def evaluate(self):
        """Minute scores for measured and true pH, never part of obs or reward."""
        n = self._collected()
        return {name: metrics(rows[:n * DECISION_MIN, 0], self._commands[1:n + 1],
                              self._commands[0])
                for name, rows in (("measured", self._minutes), ("true", self._truth))}


@dataclass(frozen=True)
class DecisionSnapshot:
    _env: LeachEnv
    _policy: object

    def fork(self, mode="exact", *, seed=None, resample_sensors=True, overlay=None):
        """Return a detached (environment, controller, observation) at the same decision."""
        if mode not in ("exact", "main", "plan") or (mode == "exact") != (seed is None):
            raise ValueError("Use exact without seed, or main/plan with seed")
        env, policy = deepcopy((self._env, self._policy))
        if mode != "exact":
            env._process.redraw(seed, mode, resample_sensors=resample_sensors)
        if overlay is not None:
            # A stress test can be added to any continuation but cannot alter the
            # already sampled inlet, the assay queue or an existing commitment.
            p = env._process
            if p.overlay is not None or overlay.start <= p.minute:
                raise ValueError("Use one new intervention strictly after the current minute")
            p.overlay = deepcopy(overlay)
        return env, policy, env._observation()


def make_env(*, overlay=None, **options):
    return LeachEnv(Config(**options), overlay=overlay)
