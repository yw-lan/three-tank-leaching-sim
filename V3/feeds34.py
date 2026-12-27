"""Minute-causal V3.4 feed model. No episode length or future tape as input.

The sample at a decision boundary is committed (and may already have
been sampled by a lab). The first redrawable innovations are one tick later.
"""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np

from ._baseline.disturbances import ExogenousSample
from .ore34 import OrePlan


# mu, innovation sigma, lower, upper. Batch attributes have persistent targets.
CF = ((170., 4., 145., 195.),)
ORE = ((.91, .008, .865, .945), (.72, .015, .67, .77), (1., .03, .90, 1.10))
# Stationary OU sigma, correlation time and additional smoothing time in minutes.
NOISE = ((.24, 46, 15), (.20, 46, 15), (.10, 46, 15), (2.6, 45, 15),
         (2., 45, 15), (1.35, 110, 32), (.0022, 120, 35), (.85, 180, 40), (.42, 200, 45))
SIGMA, TAU, SMOOTH = np.array(NOISE).T
RHO = np.exp(-1 / TAU)
STEP = SIGMA * np.sqrt(1 - RHO**2)
ALPHA = 1 - np.exp(-1 / SMOOTH)
LIQUID = ((150, 370, 292., 16., 205., 388.), (145, 360, 136., 18., 76., 198.))


def _draw(rng, mu, sigma, low, high):
    for _ in range(10000):
        x = rng.normal(mu, sigma)
        if low <= x <= high:
            return x
    raise ArithmeticError("bounded draw failed")


class _Stage:
    """One renewal clock with an already committed, possibly vector-valued ramp."""
    def __init__(self, rng, bounds, ramp, initial):
        self.rng, self.bounds, self.ramp = rng, bounds, ramp
        self.start = 0
        self.source = self.value = self.target = initial
        self.duration = 0
        self.redraw(rng, 0)

    def redraw(self, rng, now):
        lo, hi = self.bounds
        self.rng = rng
        # Discrete D|D>age. Do not reset the platform's start or the running ramp.
        self.due = self.start + int(rng.integers(max(lo, now - self.start + 1), hi + 1))

    def advance(self, now, propose):
        if now == self.due:
            self.source = self.value
            self.target = propose(self.target)
            self.start = now
            self.duration = int(self.rng.integers(self.ramp[0], self.ramp[1] + 1))
            self.redraw(self.rng, now)
        age = now - self.start
        if age < self.duration:
            w = .5 * (1 - math.cos(math.pi * age / self.duration))
            self.value = tuple(a + w * (b - a) for a, b in zip(self.source, self.target))
        else:
            self.value = self.target


class CausalFeed:
    def __init__(self, weights=(.70, .15, .15), beta_theta_corr=0., sensitivity="none"):
        self.sensitivity = sensitivity
        self.weights, self.corr = weights, beta_theta_corr

    def _attributes(self, specs, previous=None):
        rng = self.acid_rng if specs is CF else self.ore_rng
        for _ in range(10000):
            z = rng.standard_normal(len(specs))
            if len(z) > 1 and self.corr:
                z[1] = self.corr * z[0] + math.sqrt(1-self.corr**2) * z[1]
            x = tuple(float(mu + sd * z[j] / .6 if previous is None else
                            mu + .8 * (previous[j] - mu) + sd * z[j])
                      for j, (mu, sd, _, _) in enumerate(specs))
            if all(lo <= v <= hi for v, (_, _, lo, hi) in zip(x, specs)):
                return x
        raise ArithmeticError("batch proposal exhausted")

    def reset(self, rng):
        self.minute = 0
        self._fixed = None
        seed = np.random.SeedSequence(rng.integers(0, 2**32, 4, dtype=np.uint32))
        plan, sup, mix, acid, batch, self.acid_rng, self.ore_rng, self.noise_rng = (
            np.random.default_rng(s) for s in seed.spawn(8))
        self.ore = OrePlan(plan, self.weights)
        self.extra_rng = np.random.default_rng(seed.spawn(1)[0])
        self.extra = self.filtered = 0.
        self.liquid = []
        for r, (lo, hi, mu, sd, a, b) in zip((sup, mix), LIQUID):
            self.liquid.append(_Stage(r, (lo, hi), (10, 18), (_draw(r, mu, sd, a, b),)))
        self.acid = _Stage(acid, (720, 1560), (30, 90), self._attributes(CF))
        self.calcine = _Stage(batch, (720, 1560), (45, 120), self._attributes(ORE))
        self.raw = SIGMA * self.noise_rng.standard_normal(len(NOISE))
        self.smooth = self.raw.copy()
        self.counts = {}
        sample = self._sample()
        self.past_ore = sample.m_tot_th
        return sample

    def redraw(self, seed, mode):
        """Redraw innovations, optionally conditional on the original planned path.

        The fixed path is itself evolved one tick at a time. It supplies the
        liquid targets based on its own lagged ore average. Never pre-scan it.
        """
        if mode not in ("plan", "main"):
            raise ValueError("Expected plan or main")
        if mode == "plan" and self._fixed is None:
            self._fixed = deepcopy(self)
        plan, sup, mix, acid, batch, self.acid_rng, self.ore_rng, self.noise_rng = (
            np.random.default_rng(s) for s in seed.spawn(8))
        self.extra_rng = np.random.default_rng(seed.spawn(1)[0])
        if mode == "main":
            self._fixed = None
            self.ore.redraw(plan)
            for stage, rng in zip([*self.liquid, self.acid, self.calcine], (sup, mix, acid, batch)):
                stage.redraw(rng, self.minute)

    def _clip(self, name, x, lo, hi):
        if x < lo or x > hi:
            self.counts[name] = self.counts.get(name, 0) + 1
            return lo if x < lo else hi
        return float(x)

    def _sample(self):
        x, y, z = self.ore.values
        n = self.smooth
        a, b = max(0., x+n[0]), max(0., y+n[1])
        # Taper the small M3 noise at the start and end of each ramp.
        c = max(0., z + min(1., z / 5.) * n[2]) if z > 0 else 0.
        tot = a + b + c
        sup, mix = (self._clip(key, s.value[0]+v, spec[-2], spec[-1])
                    for key,s,v,spec in zip(("sup","mix"), self.liquid, n[3:5], LIQUID))
        cf = self.acid.value[0] + self._clip("cf_noise", n[5], -2.5, 2.5)
        beta, theta, slow = self.calcine.value
        beta += self._clip("beta_noise", n[6], -.004, .004)
        temp, ret = 70., 0.
        if self.sensitivity == "temperature":
            temp = self._clip("temperature", 70. + .85*self.filtered, 68., 72.)
        elif self.sensitivity == "return":
            ret = self._clip("return", 1.6 + .8*self.filtered, 0., 3.2)
        return ExogenousSample(
            m_tot_th=float(tot), m1_true_th=float(a), m2_true_th=float(b), m3_true_th=float(c),
            fsup_true_m3h=sup, fmix_true_m3h=mix, alpha_acid_true=.72, alpha_calc_true=float(a/tot),
            cf_true_gl=self._clip("cf", cf, 145., 195.),
            csup_true_gl=self._clip("csup", 25.+n[7], 22.3, 27.7),
            cmix_true_gl=self._clip("cmix", 2.5+n[8], 1.8, 3.2),
            beta_sol_true=self._clip("beta", beta, .865, .945), temp_true_c=temp,
            f_unmeas_true_m3h=ret,
            enable_belt_drift=True, theta_fast_true=theta, mult_slow_true=slow,
            fe3_sup_true_gl=2.45, regime_id={"low":0, "normal":1, "high":2}[self.ore.regime])

    def step(self, rng=None):
        self.minute += 1
        self.ore.step()
        if self._fixed is not None:
            self._fixed.step()
            self.liquid = deepcopy(self._fixed.liquid)
        else:
            for j, stage in enumerate(self.liquid):
                _, _, mu, sd, lo, hi = LIQUID[j]
                center = mu + 3.6 * (self.past_ore - 43.) if j == 0 else mu
                def propose(old):
                    return (_draw(stage.rng, .5*(old[0]+center), sd, lo, hi),)
                stage.advance(self.minute, propose)
        self.acid.advance(self.minute, lambda old: self._attributes(CF, old))
        self.calcine.advance(self.minute, lambda old: self._attributes(ORE, old))
        self.raw = RHO * self.raw + STEP * self.noise_rng.standard_normal(len(NOISE))
        self.smooth += ALPHA * (self.raw - self.smooth)
        if self.sensitivity != "none":
            rho = math.exp(-1/180.)
            self.extra = rho*self.extra + math.sqrt(1-rho*rho)*self.extra_rng.normal()
            self.filtered += (1-math.exp(-1/40.))*(self.extra-self.filtered)
        out = self._sample()
        self.past_ore += (1-math.exp(-1/30.)) * (out.m_tot_th - self.past_ore)
        return out
