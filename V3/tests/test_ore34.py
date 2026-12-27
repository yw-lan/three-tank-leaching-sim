"""Causal dry-ore schedule and conditional dwell tests, independent of chemistry."""
from copy import deepcopy
import unittest

import numpy as np

from V3.ore34 import OrePlan, _Feeder, _due


class OrePlanTests(unittest.TestCase):
    def test_regime_bands_and_dwell(self):
        for label, weights in (("normal", (1,0,0)), ("low", (0,1,0)), ("high", (0,0,1))):
            p = OrePlan(np.random.default_rng(11), weights)
            for _ in range(5000):
                self.assertEqual(p.regime, label)
                x, y = p.target
                if label == "normal":
                    self.assertTrue(20 <= x <= 26 and 15 <= y <= 24 and 36.5 < x+y < 50)
                elif label == "low":
                    self.assertTrue(16 <= x <= 20 and 12 <= y <= 16)
                else:
                    self.assertTrue(25 <= x <= 30 and 25 <= y <= 26)
                self.assertTrue(840 <= p.regime_due - p.regime_start <= 1560)
                self.assertTrue(185 <= p.pair_due - p.pair_start <= 460)
                if label != "high":
                    self.assertEqual(p.values[2], 0.)
                self.assertEqual(p.step(), p.values)
        for weights in ((1,0), (-.2,.7,.5), (.2,.3,.6), (0,float("nan"),1)):
            with self.assertRaises(ValueError):
                OrePlan(np.random.default_rng(0), weights)

    def test_overflow_requires_continuous_confirmation_and_hysteresis(self):
        p = OrePlan(np.random.default_rng(2), (1,0,0))
        p._overflow(50)
        self.assertTrue(16 <= p.wait_due <= 35)
        p.minute = p.wait_due - 1
        p._overflow(49.9)
        self.assertIsNone(p.wait_due)
        self.assertFalse(p.m3_on)
        p._overflow(50)
        p.minute = p.wait_due
        p._overflow(50)
        self.assertTrue(p.m3_on)
        self.assertIn(p.m3_target, (5,7,10,12))
        self.assertTrue(115 <= p.review_due - p.minute <= 300)
        p._overflow(49)
        self.assertIsNone(p.wait_due)
        p._overflow(48.9)
        self.assertTrue(15 <= p.wait_due - p.minute <= 31)
        p.minute = p.wait_due
        p._overflow(48.9)
        self.assertFalse(p.m3_on)
        self.assertIsNone(p.review_due)

    def test_two_lane_dispatch_and_midpoint(self):
        p = OrePlan(np.random.default_rng(11), (0,1,0))
        p.regime = "high"
        p._dispatch((30,26))
        starts = []
        for lane in p._lanes[:2]:
            first, last = lane.moves
            starts.append(first[0])
            self.assertTrue(45 <= last[0] - first[0] <= 75)
            self.assertEqual(first[3], (first[2]+last[3])/2)
            self.assertEqual(last[2], first[3])
            for start, end, _, _ in lane.moves:
                self.assertTrue(8 <= end - start <= 14)
        self.assertTrue(45 <= abs(starts[0]-starts[1]) <= 105)
        lane = _Feeder(16)
        lane.schedule(p.rng, 0, 16, 26)
        lane.advance(4)
        self.assertTrue(16 < lane.value < 21)
        end, value = lane.replace(4)
        self.assertEqual(len(lane.moves), 1)  # keep only the started ramp
        self.assertEqual(value, 21)
        lane.advance(end)
        self.assertEqual(lane.value, 21)

    def test_redraw_preserves_unfinished_ramps_and_current_values(self):
        p = OrePlan(np.random.default_rng(42), (0,1,0))
        p.regime = "high"
        p._dispatch((30,26))
        for _ in range(4):
            p.step()
        q = deepcopy(p)
        q.redraw(np.random.default_rng(43))
        self.assertEqual(p.values, q.values)
        self.assertEqual(p.target, q.target)
        self.assertNotEqual((p.regime_due, p.pair_due), (q.regime_due, q.pair_due))
        for _ in range(140):
            self.assertEqual(p.step()[:2], q.step()[:2])
        q = deepcopy(p)
        for _ in range(1700):
            self.assertEqual(p.step(), q.step())

    def test_survival_conditioning(self):
        rng = np.random.default_rng(12)
        # At age 457 the three remaining mass points are 458, 459, 460.
        counts = np.bincount([_due(rng, (185,460), 321, 778)-778 for _ in range(9000)])
        self.assertEqual(len(counts), 4)
        self.assertEqual(counts[0], 0)
        np.testing.assert_allclose(counts[1:], 3000, atol=200)
        p = OrePlan(rng, (0,0,1))
        while p.minute < 10000:
            if p.minute % 17 == 0:
                p.redraw(np.random.default_rng(p.minute))
                for due in (p.regime_due, p.pair_due, p.review_due, p.wait_due):
                    if due is not None:
                        self.assertGreater(due, p.minute)
            p.step()


if __name__ == "__main__":
    unittest.main()
