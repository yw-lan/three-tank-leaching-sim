"""Minute-by-minute dry calcine plan (t/h), before OU noise or stress tests.

The load class is an intent. Switching classes does not teleport the feeders.
A single planner owns all issued setpoints, including staggered moves. Only
the current plan is stored, never the requested duration of the experiment.
"""
from __future__ import annotations

import math


REGIMES = ("normal", "low", "high")
PAIRS = {
    "normal": tuple((x, y) for x in range(20, 27) for y in range(15, 25)
                    if 36.5 < x + y < 50),
    "low": tuple((x, y) for x in range(16, 21) for y in range(12, 17)),
    "high": tuple((x, y) for x in range(25, 31) for y in range(25, 27)),
}
LOAD_DWELL = (840, 1560)
PAIR_DWELL = (185, 460)
REVIEW_DWELL = (115, 300)
ON_WAIT = (16, 35)
OFF_WAIT = (15, 31)


def _due(rng, limits, start, now):
    """Uniform integer dwell D conditioned on D > observed age, not D >= age."""
    lo, hi = limits
    return start + int(rng.integers(max(lo, now - start + 1), hi + 1))


class _Feeder:
    def __init__(self, value):
        self.value = float(value)
        self.moves = []  # (start minute, end minute, initial setpoint, goal)

    def advance(self, now):
        if not self.moves or now < self.moves[0][0]:
            return
        start, end, x, y = self.moves[0]
        if now >= end:
            self.value = y
            self.moves.pop(0)
        else:
            u = (now - start) / (end - start)
            self.value = x + (y - x) * (1 - math.cos(math.pi * u)) / 2

    def replace(self, now):
        """Supersede unissued steps only. Return the earliest new start and level."""
        if self.moves and self.moves[0][0] <= now:
            del self.moves[1:]
            return self.moves[0][1], self.moves[0][3]
        self.moves.clear()
        return now, self.value

    def schedule(self, rng, start, old, new):
        new = float(new)
        if abs(old - new) > 6:
            mid = (old + new) / 2
            self.moves.append((start, start + int(rng.integers(8, 15)), old, mid))
            start += int(rng.integers(45, 76))
            old = mid
        if old != new:
            self.moves.append((start, start + int(rng.integers(8, 15)), old, new))


class OrePlan:
    """Private feed scheduler. All platform starts/due times are absolute minutes."""

    def __init__(self, rng, weights=(.70, .15, .15)):
        self.rng = rng
        self.weights = tuple(float(x) for x in weights)
        if (len(self.weights) != 3 or not all(math.isfinite(x) and x >= 0 for x in self.weights)
                or abs(sum(self.weights) - 1.) > 1e-10):
            raise ValueError("Expected three nonnegative class probabilities summing to one")
        self.minute = self.regime_start = self.pair_start = 0
        self.regime = self._load_class()
        self.regime_due = _due(rng, LOAD_DWELL, 0, 0)
        self.target = self._pair(initial=True)
        self.pair_due = _due(rng, PAIR_DWELL, 0, 0)
        self._lanes = tuple(_Feeder(x) for x in (*self.target, 0))
        self.m3_on = False
        self.m3_target = 0
        self.review_start = self.review_due = None
        self.wait_start = self.wait_due = None
        self._overflow(sum(self.target))
        self.values = tuple(f.value for f in self._lanes)

    def _load_class(self):
        return REGIMES[int(self.rng.choice(3, p=self.weights))]

    def _pair(self, initial=False):
        options = PAIRS[self.regime]
        if initial:
            return options[int(self.rng.integers(len(options)))]
        # The 75% probability applies to the proposal. Both proposal types
        # permit keeping the old pair; realized frequencies can differ.
        changes = 1 if self.rng.random() < .75 else 2
        x, y = self.target
        candidates = [(a, b) for a, b in options if (a != x) + (b != y) in (0, changes)]
        weights = [math.exp(-(abs(a-x) + abs(b-y))/3) for a, b in candidates]
        total = sum(weights)
        return candidates[int(self.rng.choice(len(candidates), p=[w/total for w in weights]))]

    def _dispatch(self, pair):
        n, rng = self.minute, self.rng
        self.target = pair
        self.pair_start = n
        self.pair_due = _due(rng, PAIR_DWELL, n, n)
        ready = [lane.replace(n) for lane in self._lanes[:2]]
        times = [r[0] for r in ready]
        if all(r[1] != goal for r, goal in zip(ready, pair)):
            second = int(rng.integers(2))
            times[second] = times[1-second] + int(rng.integers(45, 106))
        for i, goal in enumerate(pair):
            self._lanes[i].schedule(rng, times[i], ready[i][1], goal)

    def _set_overflow(self, enable):
        n, rng = self.minute, self.rng
        self.m3_on = enable
        if enable:
            self.review_start = n
            self.review_due = _due(rng, REVIEW_DWELL, n, n)
            self.m3_target = int(rng.choice((5, 7, 10, 12)))
        else:
            self.review_start = self.review_due = None
            self.m3_target = 0
        lane = self._lanes[2]
        start, old = lane.replace(n)
        lane.schedule(rng, start, old, self.m3_target)

    def _overflow(self, base):
        # Use only the current ramped plan, excluding micro-noise, M3 and
        # transfers. A threshold reversal cancels the pending confirmation.
        n = self.minute
        crossing = base < 49 if self.m3_on else base >= 50
        if not crossing:
            self.wait_start = self.wait_due = None
        elif self.wait_start is None:
            self.wait_start = n
            self.wait_due = _due(self.rng, OFF_WAIT if self.m3_on else ON_WAIT, n, n)
        elif n == self.wait_due:
            self.wait_start = self.wait_due = None
            self._set_overflow(not self.m3_on)
            return
        if self.m3_on and n == self.review_due:
            self._set_overflow(True)

    def step(self):
        self.minute += 1
        n = self.minute
        for lane in self._lanes:
            lane.advance(n)
        if n == self.regime_due:
            previous = self.regime
            self.regime = self._load_class()
            self.regime_start = n
            self.regime_due = _due(self.rng, LOAD_DWELL, n, n)
            # Consecutive segments of the same class need not disturb a
            # feeder plateau. A class change starts a new pair dwell.
            if self.regime != previous:
                self._dispatch(self._pair(initial=True))
        if n == self.pair_due:
            self._dispatch(self._pair())
        first, second, third = self._lanes
        self._overflow(first.value + second.value)
        self.values = first.value, second.value, third.value
        return self.values

    def redraw(self, rng):
        """Resample only uncommitted clocks. Staged moves retain their parameters."""
        self.rng = rng
        n = self.minute
        self.regime_due = _due(rng, LOAD_DWELL, self.regime_start, n)
        self.pair_due = _due(rng, PAIR_DWELL, self.pair_start, n)
        if self.review_start is not None:
            self.review_due = _due(rng, REVIEW_DWELL, self.review_start, n)
        if self.wait_start is not None:
            limits = OFF_WAIT if self.m3_on else ON_WAIT
            self.wait_due = _due(rng, limits, self.wait_start, n)
