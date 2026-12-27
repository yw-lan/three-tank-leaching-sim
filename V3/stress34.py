"""Opt-in physical inlet interventions for V3.4. No draws from normal feed streams.

Time is the zero-based minute of the interval about to enter the plant. The
first call can be at any minute up to and including start. Subsequent calls are
consecutive. Copy an unused instance for a new run, or the active instance for
an exact continuation. Status is private experiment metadata.
"""
from dataclasses import replace
import math

import numpy as np

from ._baseline.disturbances import ExogenousSample


def _minute(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("expected nonnegative integer minute")
    return int(n)


def _rise(i, width):
    """Fraction at the end of ramp interval i, zero-based."""
    if i < 0:
        return 0.
    if i >= width - 1:
        return 1.
    return .5 * (1 - math.cos(math.pi * (i + 1) / width))


def _ore(f, m1, m2, m3):
    total = m1 + m2 + m3
    return replace(f, m_tot_th=total, m1_true_th=m1, m2_true_th=m2,
                   m3_true_th=m3, alpha_calc_true=m1 / total if total else 0.)


class FlowReplay:
    """Replay consecutive *inlet* M1,M2,M3 (t/h), Fsup,Fmix (m³/h) rows.

    Use cleaned minute data, or account for any measurement errors separately.
    The two spent-acid valves remain free. Replay is conditional on the supplied
    flows. It does not refit hidden composition or the load process to the data.
    """

    def __init__(self, rows, start=0):
        self.start = _minute(start)
        x = np.array(rows, dtype=float, copy=True)
        if (x.ndim != 2 or x.shape[1] != 5 or not len(x)
                or not np.isfinite(x).all() or x.min() < 0):
            raise ValueError("expected finite nonnegative N x 5 rows")
        x.setflags(write=False)
        self.rows = x

    def apply(self, minute, sample: ExogenousSample):
        i = _minute(minute) - self.start
        if i < 0:
            return sample
        if i >= len(self.rows):
            raise IndexError("recorded joint inlet flows exhausted")
        m1, m2, m3, sup, mix = self.rows[i].tolist()
        return replace(_ore(sample, m1, m2, m3), fsup_true_m3h=sup, fmix_true_m3h=mix,
                       fmix_off_active=mix == 0.)


class Stress:
    """One predeclared event, including truncated or cancelled trials.

    Only 'acid' uses amplitude, ramp and duration. The ±5/10/20 g/L effect is
    additive over the requested window (including the optional 30-min rise).
    Record extensions beyond the main Cf range instead of clipping the dose.
    Pump and transfer durations below count the constant part of the event.
    """

    @classmethod
    def at_random(cls, kind, first, last, seed, **kwargs):
        """One uniformly timed attempt in [first,last], with no end-of-run adjustment."""
        timing, params = np.random.SeedSequence(seed).spawn(2)
        start = int(np.random.default_rng(timing).integers(_minute(first), _minute(last) + 1))
        return cls(kind, start, params, **kwargs)

    def __init__(self, kind, start, seed, *, amplitude=0., ramp=0, duration=120):
        self.start = _minute(start)
        self.kind = kind
        self._next = None
        self.status = dict(kind=kind, start=self.start, phase="pending", dose=0.,
                           extended=False, limited_minutes=0, reason=None)
        rng = np.random.default_rng(seed)

        def draw(lo, hi):
            return int(rng.integers(lo, hi + 1))

        if kind != "acid" and (amplitude or ramp or duration != 120):
            raise ValueError("only acid uses amplitude, ramp and duration")
        if kind == "transfer":
            self.target = float(rng.choice([5, 7, 8, 10]))
            self.rise, self.fall = draw(8, 12), draw(8, 12)
            self.retreat = self.rise - 1 + draw(165, 315)
            self.last = 0.
        elif kind == "pump":
            self.rise, self.fall = draw(3, 6), draw(3, 6)
            self.restart = self.rise - 1 + draw(50, 115)
            self.check = self.rise - 1 + draw(10, 24)
            self.comp = 0.
            self.request = draw(22, 48)
            self.comp_in, self.comp_out = draw(10, 17), draw(10, 17)
            self.retreat = self.restart + self.fall - 1 + draw(8, 21)
        elif kind == "acid":
            if abs(amplitude) not in (5, 10, 20) or ramp not in (0, 30):
                raise ValueError("use ±5, ±10, ±20 g/L and a 0 or 30 minute ramp")
            self.duration = _minute(duration)
            if self.duration < max(1, ramp):
                raise ValueError("window must include the rise")
            self.rise, self.target = int(ramp), float(amplitude)
        else:
            raise ValueError("kind must be transfer, pump or acid")

    def apply(self, minute, sample: ExogenousSample):
        t = _minute(minute)
        if (self._next is None and t > self.start) or (self._next is not None and t != self._next):
            raise ValueError("apply exactly once per minute, beginning no later than start")
        self._next = t + 1
        i = t - self.start
        if i < 0 or self.status["phase"] in ("done", "cancelled"):
            return sample
        if self.kind == "transfer":
            return self._transfer(i, sample)
        if self.kind == "pump":
            return self._pump(i, sample)
        if i >= self.duration:
            return self._finish(sample)
        dose = self.target * _rise(i, self.rise)
        cf = sample.cf_true_gl + dose
        self.status.update(phase="active", dose=dose,
                           extended=self.status["extended"] or not 145 <= cf <= 195)
        return replace(sample, cf_true_gl=cf)

    def _finish(self, f):
        self.status.update(phase="done", dose=0.)
        return f

    def _transfer(self, i, f):
        m1, m2, m3 = f.m1_true_th, f.m2_true_th, f.m3_true_th
        # The legacy gross lower limits are 13 and 9 t/h. Use one common
        # scaling factor to preserve the current M1:M2 split when limited.
        available = max(0., min(1 - 13 / m1, 1 - 9 / m2)) if m1 and m2 else 0.
        cap = min(available * (m1 + m2), max(0., 12 - m3))
        if i == 0 and (m3 > 0 or cap <= 0):
            self.status.update(phase="cancelled", reason="M3 on" if m3 else "no headroom")
            return f
        if m3 > 0 and i < self.retreat:
            self.retreat, self.target = i, self.last
            self.status["reason"] = "M3 started"
        if i >= self.retreat + self.fall - 1:
            return self._finish(f)
        requested = self.target * (_rise(i, self.rise) if i < self.retreat
                                   else 1 - _rise(i - self.retreat, self.fall))
        d = min(cap, requested)
        self.status["limited_minutes"] += int(d < requested)
        self.status.update(phase="active" if i < self.retreat else "retreat", dose=d)
        self.last = d
        if not d:
            return f
        a = d * m1 / (m1 + m2)
        return _ore(f, m1 - a, m2 - (d - a), m3 + d)

    def _pump(self, i, f):
        if i >= self.retreat + self.comp_out:
            return self._finish(f)
        mix = f.fmix_true_m3h
        sup = f.fsup_true_m3h
        if i == self.check:
            # Only the present reading decides whether to start compensation.
            if sup < 342:
                self.comp = min(self.request, 388 - sup)
            else:
                self.status["reason"] = "no compensation at check"
        off = (_rise(i, self.rise) if i < self.restart
               else 1 - _rise(i - self.restart, self.fall))
        gain = _rise(i - self.check, self.comp_in) - _rise(i - self.retreat, self.comp_out)
        add = min(gain * self.comp, max(0., 388 - sup))
        self.status["limited_minutes"] += int(add < gain * self.comp)
        self.status.update(phase="active" if i < self.restart else "retreat",
                           dose=-off * mix, compensation=add)
        return replace(f, fmix_true_m3h=(1 - off) * mix, fsup_true_m3h=sup + add,
                       fmix_off_active=off == 1.)
