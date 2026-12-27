"""Configuration of the interface milestone. Physical rates remain those of M5."""
from __future__ import annotations

from dataclasses import dataclass
import math
from ._baseline.config import make_v22_2d_config
from .control import DECISION_MIN

VERSION = "3.4.0"
COLUMNS = ("pH3_meas", "Fa1_meas_m3h", "Fa2_meas_m3h", "M1_meas_th",
           "M2_meas_th", "M3_meas_th", "Fsup_meas_m3h", "Fmix_meas_m3h")


@dataclass(frozen=True)
class Config:
    delay_min: float = 2.0
    history_steps: int = 24
    episode_steps: int = 1440
    warmup_min: int = 240
    labs: bool = False
    mean_only: bool = False
    extra_ph_delay_min: int = 0
    physics: str = "v33"
    disturbances: str = "causal"
    load_weights: tuple[float, float, float] = (.70, .15, .15)
    beta_theta_corr: float = 0.
    sensitivity: str = "none"

    def __post_init__(self):
        if self.disturbances not in ("causal", "legacy"):
            raise ValueError("disturbances must be causal or legacy")
        if not isinstance(self.load_weights, tuple) or len(self.load_weights) != 3 or not all(
                math.isfinite(x) and x >= 0 for x in self.load_weights
        ) or abs(sum(self.load_weights)-1) > 1e-10 or not -1 <= self.beta_theta_corr <= 1:
            raise ValueError("Invalid load probabilities or beta/theta innovation correlation")
        if self.sensitivity not in ("none", "temperature", "return"):
            raise ValueError("Choose one sensitivity scenario")
        if self.disturbances == "legacy" and (self.sensitivity != "none" or self.beta_theta_corr or
                                               self.load_weights != (.70,.15,.15)):
            raise ValueError("Custom plans apply to causal feeds only")
        if self.physics not in ("v32", "flux", "v33"):
            raise ValueError("physics must be v32, flux or v33")
        for name in ("history_steps", "episode_steps", "warmup_min", "extra_ph_delay_min"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.history_steps < 1 or self.episode_steps < 1 or self.extra_ph_delay_min < 0:
            raise ValueError("history and episode lengths must be positive, delay non-negative")
        if self.warmup_min % DECISION_MIN or self.warmup_min < self.history_steps * DECISION_MIN:
            raise ValueError("warmup must cover a whole history in complete five-minute blocks")
        if type(self.labs) is not bool or type(self.mean_only) is not bool:
            raise ValueError("labs and mean_only are boolean switches")
        d = self.delay_min
        if (type(d) not in (int, float) or not math.isfinite(d) or d <= 0
                or round(24 * d) < 1 or abs(24 * d - round(24 * d)) > 1e-8):
            raise ValueError("each link needs an integer number of 2.5 s substeps")

    @property
    def plan_minutes(self):
        # A shorter run consumes a prefix of the SAME legacy 120-hour tape.
        return max(7475, self.warmup_min + self.episode_steps * DECISION_MIN + 35)

    def process_config(self):
        cfg = make_v22_2d_config()
        cfg.plant.launder_delay_min = float(self.delay_min)
        cfg.plant.ode_substeps = 24
        cfg.multi_rate.window_len = self.history_steps
        cfg.multi_rate.episode_steps = self.episode_steps
        cfg.multi_rate.cut_head_steps = self.warmup_min // DECISION_MIN
        cfg.duration_hours = self.episode_steps * DECISION_MIN / 60
        cfg.instrument.ph_delay_min += self.extra_ph_delay_min
        cfg.disturbance.v21_cut_head_minutes = self.warmup_min
        cfg.disturbance.enable_v2_vessel_mismatch = False
        cfg.disturbance.enable_v2_unmeasured_water = False
        cfg.warm_jitter_std = 0.0
        return cfg
