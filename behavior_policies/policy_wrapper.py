"""One stateful controller per trajectory, with the original V2.8 random streams."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from .focus import TimingLogger, focus_tapes
from .policy import HIST, N, TAGS, Logger, tapes

MODES = ("regular", "explore", "focus")


class BehaviorPolicy:
    """Call act once per completed decision. Reset together with the environment."""

    def __init__(self, mode: str, *, seed: int = 0):
        if mode not in MODES:
            raise ValueError(f"Expected one of {MODES}, got {mode!r}")
        self.mode = mode
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        if self.mode == "focus":
            self._logger = TimingLogger()
            self._shifts, self._noise = focus_tapes(self.seed)
        else:
            self._logger = Logger(self.mode)
            self._shifts, self._noise = tapes(self.seed)
        self.last_event_id = -1
        self.last_reason = None

    @property
    def steps(self) -> int:
        return self._logger.now + 1

    def act(self, obs: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return the two physical flow commands using only information available now."""
        t = self.steps
        if t >= N:
            raise RuntimeError("Episode complete. Reset the policy before the next run.")
        x = np.asarray(obs["window"])
        u = np.asarray(obs["prev_commands"])
        if x.shape != (HIST, len(TAGS)) or u.shape != (HIST, 2):
            raise ValueError("Expected window (20, 8) and prev_commands (20, 2)")
        if not np.isfinite(x).all() or not np.isfinite(u).all():
            raise ValueError("History must contain only finite values")
        cmd, self.last_event_id, self.last_reason = self._logger.step(
            t, x, u, self._shifts[t], self._noise[t]
        )
        return cmd.copy()


def make_policy(mode: str, *, seed: int = 0) -> BehaviorPolicy:
    """Choose regular, explore or focus. Match the environment seed for V2.8 replay."""
    return BehaviorPolicy(mode, seed=seed)
