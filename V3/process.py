"""One-minute bridge to the selected physics. Keep truth off the policy path."""
from __future__ import annotations

from copy import deepcopy
import numpy as np
from .feeds34 import CausalFeed
from ._baseline.disturbances import RegimeWeekGenerator
from ._baseline.instrumentation import BypassPHSensor, DualSpentAcidActuator
from ._baseline.leach_plant import PlantStepInputs, ZhuyeThreeTankPlant
from .config import Config
from .instruments import LabQueue, PairedFlowSensors
from .plant import Plant


class MinuteProcess:
    def __init__(self, options: Config, overlay=None):
        from .stress34 import FlowReplay
        if isinstance(overlay, FlowReplay) and (
            overlay.start + len(overlay.rows) <= options.warmup_min + options.episode_steps * 5
        ):
            raise ValueError("Replay must cover the final decision boundary, including warmup")
        self.options = options
        self._template = deepcopy(overlay)
        cfg = options.process_config()
        self.plant = (ZhuyeThreeTankPlant(cfg.plant) if options.physics == "v32" else
                      Plant(cfg.plant, global_activity=options.physics == "flux"))
        self.feeds = (RegimeWeekGenerator(cfg.plant, cfg.disturbance,
                                          total_minutes=options.plan_minutes)
                      if options.disturbances == "legacy" else
                      CausalFeed(options.load_weights, options.beta_theta_corr, options.sensitivity))
        self.valves = DualSpentAcidActuator(cfg.plant, cfg.instrument)
        self.ph = BypassPHSensor(cfg.instrument)
        self.flow = PairedFlowSensors(cfg.instrument)

    def reset(self, seed: int) -> np.ndarray:
        # Keep the V2.8 exogenous stream index. Never initialize the controller
        # with a feed-specific command derived from unobserved concentration.
        _, exo, ph, flow, lab = np.random.SeedSequence(seed).spawn(5)
        self._exo_rng = np.random.default_rng(exo)
        self._ph_rng = np.random.default_rng(ph)
        self._flow_rng = np.random.default_rng(flow)
        self.overlay = deepcopy(self._template)
        self._feed = self._apply(0, self.feeds.reset(self._exo_rng))
        p0 = self.plant.reset()["pH3_true"]
        self.ph.reset(self._ph_rng, p0, enable_drift=True)
        self.flow.reset(self._flow_rng, enable_drift=True)
        self.minute = 0
        self._lab = LabQueue(int(lab.generate_state(1)[0])) if self.options.labs else None
        self._sample_lab()
        return np.array(self.valves.reset(), dtype=np.float64)

    def _apply(self, minute, f):
        return self.overlay.apply(minute, f) if self.overlay is not None else f

    def redraw(self, seed, mode, *, resample_sensors=True):
        """Change future innovations only. Boundary sample and pending assays are committed."""
        if not isinstance(self.feeds, CausalFeed):
            raise ValueError("Conditional resampling requires causal disturbances")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("Use a nonnegative independent branch seed")
        exo, ph, flow, acid, beta = np.random.SeedSequence(
            [3401, self.minute, int(seed)]).spawn(5)
        self.feeds.redraw(exo, mode)
        if resample_sensors:
            self._ph_rng, self._flow_rng = np.random.default_rng(ph), np.random.default_rng(flow)
            if self._lab is not None:
                self._lab._cf.rng = np.random.default_rng(acid)
                self._lab._beta.rng = np.random.default_rng(beta)

    def _sample_lab(self):
        f = self._feed
        self.report = (self._lab.observe(self.minute, f.cf_true_gl, f.beta_sol_true)
                       if self._lab is not None else None)

    def advance(self, command):
        f = self._feed
        _, q1, q2 = self.valves.step(*command)
        # Preserve the input schedule. V3.3 interprets mult_slow as inlet activity.
        inputs = PlantStepInputs(
            fa1_m3h=q1, fa2_m3h=q2, fsup_m3h=f.fsup_true_m3h, fmix_m3h=f.fmix_true_m3h,
            m1_th=f.m1_true_th, m2_th=f.m2_true_th, m3_th=f.m3_true_th,
            cf_gl=f.cf_true_gl, csup_gl=f.csup_true_gl, cmix_gl=f.cmix_true_gl,
            beta_sol=f.beta_sol_true, temp_c=f.temp_true_c,
            theta_fast_zno=f.theta_fast_true, mult_fast=f.mult_fast_true,
            mult_slow=f.mult_slow_true, fe3_sup_gl=f.fe3_sup_true_gl,
            f_unmeas_m3h=f.f_unmeas_true_m3h if self.options.sensitivity == "return" else 0.,
        )
        true_ph = self.plant.step_one_minute(inputs)["pH3_true"]
        y = self.ph.measure(self._ph_rng, true_ph, enable_drift=True)
        m = self.flow.measure_flows(self._flow_rng, fa1_true=q1, fa2_true=q2, exo=f)
        row = (y, m["fa1_meas"], m["fa2_meas"], m["m1_meas"], m["m2_meas"],
               m["m3_meas"], m["fsup_meas"], m["fmix_meas"])
        truth = (true_ph, q1, q2, self.valves._fa1_locked, self.valves._fa2_locked)
        self._feed = self._apply(self.minute + 1, self.feeds.step(self._exo_rng))
        self.minute += 1
        self._sample_lab()
        return row, truth
