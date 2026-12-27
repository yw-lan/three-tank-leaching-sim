"""V3.2 paired DCS errors and release-time handling for the optional assays."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from V3._baseline.disturbances import ExogenousSample
from V3._baseline.instrumentation import DCSFlowSensorBank


class PairedFlowSensors(DCSFlowSensorBank):
    """Reserve three drift and seven meter innovations on every call.

    Keep the same OU dynamics and meter thresholds as V2.8. Consume even
    suppressed variates so a closed valve cannot move any other noise stream.
    Only the seven *_meas fields are observations. Biases are diagnostics.
    """

    def reset(self, rng: np.random.Generator, *, enable_drift: bool = True) -> None:
        for bias in (self.bias_m1, self.bias_m2, self.bias_m3):
            enabled = enable_drift and (bias is not self.bias_m3 or self.icfg.expose_m3_meas)
            if not enabled or bias.sigma <= 0.0:
                rng.standard_normal()  # BoundedOUProcess.reset skips this draw
            bias.reset(rng, start_at_mean=not enabled)

    def measure_flows(
        self,
        rng: np.random.Generator,
        *,
        fa1_true: float,
        fa2_true: float,
        exo: ExogenousSample,
        advance_drift: bool = True,
    ) -> dict[str, float]:
        cfg = self.icfg
        biases = []
        for bias in (self.bias_m1, self.bias_m2, self.bias_m3):
            enabled = exo.enable_belt_drift and (bias is not self.bias_m3 or cfg.expose_m3_meas)
            if enabled and advance_drift and bias.sigma > 0.0:
                bias.step(rng)
            else:
                rng.standard_normal()  # keep the three slots even at initialization
            biases.append(bias.value if enabled else 0.0)

        b1, b2, b3 = biases
        # Match the old draw order in the all-on case, then mask zero flows.
        z1, z2, zm1, zm2, zs, zx, zm3 = rng.standard_normal(7).tolist()
        return {
            "fa1_meas": 0.0 if fa1_true < 0.2 else max(0.0, fa1_true + cfg.sigma_fa1_m3h * z1),
            "fa2_meas": 0.0 if fa2_true < 0.15 else max(0.0, fa2_true + cfg.sigma_fa2_m3h * z2),
            "m1_meas": 0.0 if exo.m1_true_th < 0.2 else max(
                0.0, exo.m1_true_th * (1.0 + b1) + cfg.sigma_m1_th * zm1
            ),
            "m2_meas": 0.0 if exo.m2_true_th < 0.2 else max(
                0.0, exo.m2_true_th * (1.0 + b2) + cfg.sigma_m2_th * zm2
            ),
            "m3_meas": 0.0 if not cfg.expose_m3_meas or exo.m3_true_th < 0.2 else max(
                0.0, exo.m3_true_th * (1.0 + b3) + cfg.sigma_m3_th * zm3
            ),
            "fsup_meas": max(0.0, exo.fsup_true_m3h + cfg.sigma_fsup_m3h * zs),
            "fmix_meas": 0.0 if exo.fmix_true_m3h < 0.5 else max(
                0.0, exo.fmix_true_m3h + cfg.sigma_fmix_m3h * zx
            ),
            "belt_bias_m1": b1,
            "belt_bias_m2": b2,
            "belt_bias_m3": b3,
        }


LAB_FIELDS = ("cf_gl", "beta", "cf_valid", "beta_valid", "cf_age_min", "beta_age_min")


@dataclass
class _Assay:
    period: int
    delay: int
    sigma: float
    rng: np.random.Generator
    # Delays are shorter than periods, so only one report can be pending.
    pending: tuple[int, float] | None = None
    published: tuple[int, float] | None = None

    def observe(self, minute: int, value: float) -> tuple[float, float, float]:
        if minute % self.period == 0:
            error = self.rng.normal(0.0, self.sigma)
            if math.isfinite(value):
                self.pending = minute, float(value + error)
        if self.pending is not None and minute >= self.pending[0] + self.delay:
            self.published, self.pending = self.pending, None
        if self.published is None:
            return 0.0, 0.0, 0.0
        sampled, result = self.published
        age = minute - sampled
        if age > 2 * self.period:
            return 0.0, 0.0, 0.0
        return result, 1.0, float(age)


class LabQueue:
    """Minute 0 is the first sample. Age counts from sampling, not release.

    Invalid values represent missed samples. Use private streams so enabling
    the extension has no effect on the plant, disturbances or other meters.
    """

    def __init__(self, seed: int):
        cf, beta = np.random.SeedSequence([int(seed), 3201]).spawn(2)
        self._cf = _Assay(240, 60, 1.0, np.random.default_rng(cf))
        self._beta = _Assay(480, 120, 0.005, np.random.default_rng(beta))
        self._next_minute = 0

    def observe(self, minute: int, cf_gl: float, beta: float) -> np.ndarray:
        if minute != self._next_minute:
            raise ValueError(f"Expected lab minute {self._next_minute}, got {minute}")
        cf_value, cf_valid, cf_age = self._cf.observe(minute, cf_gl)
        beta_value, beta_valid, beta_age = self._beta.observe(minute, beta)
        self._next_minute += 1
        return np.array([cf_value, beta_value, cf_valid, beta_valid, cf_age, beta_age],
                        dtype=np.float64)
