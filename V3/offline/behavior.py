"""Frozen V3.5b-2 routine and V3.5b-3 light collectors. Delta request; do not use for plant operation.
Usage: actor = Routine(seed); du = actor.act(t, observation['window'])
Give each trajectory a fresh actor. Call once per five-minute interval in order.
"""
from dataclasses import dataclass

import numpy as np


class Routine:
    # Review period (steps), deadband, fraction of feed change, split bias, P(only 1), P(only 2)
    rules = ((4, 2., 0., -4., 0.15, 0.35),
             (5, 2., 0., 0., 0.25, 0.25),
             (6, 2.25, 0.15, 4., 0.35, 0.15))

    def __init__(self, seed, repetition=0):
        a, b = np.random.SeedSequence([35022, seed, repetition]).spawn(2)
        self.roster = np.random.default_rng(a).permutation([0, 1, 2]*5)
        self.draw = np.random.default_rng(b).random((1440, 2))[:, 0]
        self.last_total = self.last_swap = -100
        self.last_feed = None
        self.t = 0

    def act(self, t, window):
        if t != self.t or t >= 1440:
            raise ValueError('Use sequentially for a single 120 h run.')
        w = np.asarray(window, dtype=float)
        if w.shape != (24, 8) or not np.isfinite(w).all():
            raise ValueError('Expected 24 completed five-minute means over 8 observed channels.')
        self.t += 1
        period, dead, comp, bias, p1, p2 = self.rules[self.roster[t//96]]
        G = 132.8 + 4.27*(w[:, 3:6].sum(1)-41) - 25/170*(w[:, 6]-285) - 2.5/170*(w[:, 7]-135)
        raw = w[-1, 0]-3.25
        p = 0.8*w[-1, 0]+0.2*w[-2, 0]
        e = p-3.25
        total = w[:, 1]+w[:, 2]
        alarm = abs(raw) >= 0.36 or G[-1]-G[-4] <= -18 or G[-1]-G[-4] >= 30
        due = t % period == 0 and t-self.last_total >= 3
        if self.last_feed is None:
            self.last_feed = G[-3:-1].mean()
        if not (alarm or due):
            return np.zeros(2)
        g = G[-2:].mean()
        if alarm:
            trend = np.clip(p-w[-5:-3, 0].mean(), -0.22, 0.22)
            offset = np.clip((total[-18:]-G[-18:]).mean(), -36, 36)
            D = 0.8*G[-1]+0.2*G[-2]+offset+20*e+18*trend-total[-1]
            dead, cap = 1.5, 9.
        else:
            D = 9*e + comp*(g-self.last_feed)
            cap = 3.
        self.last_feed = g
        if abs(raw) > 0.25 and D*raw < 0:
            D = 0.
        move = round(2*float(np.clip(D, -cap, cap)))/2 if abs(D) >= dead else 0.
        m1, m2 = w[-3:, 3:5].mean(0)
        gap = 0.72*total[-1]+bias+0.7*(m1-0.55*(m1+m2))-12*e-w[-1, 1]
        if move:
            self.last_total = t
            r = self.draw[t]
            if r < p1:
                x = move
            elif r < p1+p2:
                x = 0.
            elif abs(move) < 2:
                x = move if gap*move > 0 else 0.
            else:
                frac = np.clip(0.72+0.04*gap*np.sign(move), 0.3, 0.75)
                lower = (1.5 if abs(move) >= 3 else 1.)/abs(move)
                x = round(2*float(np.clip(frac, lower, 1-lower)*move))/2
            return np.array([x, move-x])
        if not alarm and abs(gap) >= 2.5 and (abs(e) <= 0.10 or gap*e < 0) and t-self.last_swap >= 3:
            self.last_swap = t
            x = round(2*float(np.clip(gap, -5., 5.)))/2
            return np.array([x, -x])
        return np.zeros(2)


@dataclass(frozen=True)
class Recipe:
    wait: int = 12  # minimum 5-min steps between additions
    chance: float = 0.65  # gate at a review, once other preconditions pass
    limit: int = 4  # additions per 8 h shift
    sync: float = 0.68
    near: float = 0.155
    threshold: float = 0.050
    trend: float = 0.10
    swapsize: float = 2.
    step: float = 1.5
    cadence: int = 3


class Enhanced(Routine):
    def __init__(self, seed):
        super().__init__(seed)
        self.cfg = Recipe()
        self.rng = np.random.default_rng([35035, seed]).random((1440, 4))
        self.rebalance = np.random.default_rng([35036, seed]).choice([-1, 1], 60)
        self.count = 0
        self.last_extra = -100
        self.extra = 0

    def act(self, t, window):
        if t % 96 == 0:
            self.count = 0
        st = self.cfg
        _, _, _, bias, _, _ = self.rules[self.roster[t//96]]
        self.extra = 0
        self.eligible = 0
        last = max(self.last_total, self.last_swap)
        # The routine runs first, including its roster, last review and cooldown.
        nominal = super().act(t, window)
        if (t%st.cadence or t < 6 or t-last < 4 or t-self.last_extra < st.wait or
            self.count >= st.limit or np.any(nominal)):
            return nominal
        w = window
        raw = w[-1, 0]-3.25
        p = 0.8*w[-1, 0]+0.2*w[-2, 0]
        e = p-3.25
        v = p-w[-5:-3, 0].mean()
        if abs(raw) > st.near or abs(e) > st.near or abs(v) > st.trend or np.max(abs(w[-4:, 0]-3.25)) > 0.2:
            return nominal
        M = w[:, 3:6].sum(1)
        G = 132.8+4.27*(M-41)-25/170*(w[:, 6]-285)-2.5/170*(w[:, 7]-135)
        q = w[-1, 1:3]
        a = q.sum()
        dg = G[-1]-G[-4]
        if (abs(dg) > 7 or abs(M[-1]-M[-7]) > 2 or np.ptp(G[-4:]) > 8 or
            q[0] < 25 or q[0] > 170 or q[1] < 5 or q[1] > 100 or not 0.60 <= q[0]/a <= 0.83):
            return nominal
        r = self.rng[t]
        # Earlier correction of mild pH error with same-direction visible drift.
        score = e+0.65*v+0.012*dg
        sd = np.sign(score)
        can_sync = (abs(score) >= st.threshold
                  and sd*raw >= -0.015 and sd*v >= -0.040)
        # A local split preference held for a two-hour operating block.
        m1, m2 = w[-3:, 3:5].mean(0)
        gap = 0.72*a+bias+0.7*(m1-0.55*(m1+m2))-12*e-q[0]
        alt = gap+5*self.rebalance[t//24]
        x = float(st.swapsize*np.sign(alt))
        can_swap = (abs(alt) >= st.swapsize and (abs(e) <= 0.10 or x*e < 0)
                  and (abs(gap-x) < 2.45 or abs(gap-x) < abs(gap))
                  and 0.60 <= (q[0]+x)/a <= 0.83)
        # Avoid immediately undoing the normal split target.
        can_swap = can_swap and t-last >= 6 and (abs(gap-x) <= 1.60 or abs(gap-x) < abs(gap)-1.)
        self.eligible = int(can_sync)+2*int(can_swap)
        if not self.eligible or r[0] >= st.chance:
            return nominal
        self.last_extra = t
        self.count += 1
        if can_sync and (not can_swap or r[1] < st.sync):
            self.extra = 1 if sd > 0 else 2
            self.last_total = t
            return np.array([sd*st.step, sd*st.step])
        self.last_swap = t
        self.extra = 3 if x > 0 else 4
        return np.array([x, -x])
