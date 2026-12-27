"""Check V3.4's causal inlet laws without a plant, policy or measurement noise."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

import numpy as np

from V3.feeds34 import CausalFeed


def _start(seed=42, **kwargs):
    feed = CausalFeed(**kwargs)
    sample = feed.reset(np.random.default_rng(seed))
    return feed, sample


class FeedTests(unittest.TestCase):
    def test_supernatant_uses_only_completed_tonnage_ema(self):
        feed, sample = _start()
        ema = sample.m_tot_th
        due = feed.liquid[0].due
        for _ in range(due - 1):
            total = feed.step().m_tot_th
            ema += (1 - math.exp(-1 / 30)) * (total - ema)
        self.assertAlmostEqual(feed.past_ore, ema, places=12)
        # A *current* ore perturbation may change the next EMA, never this target.
        other = deepcopy(feed)
        other.smooth[0] += 4.
        expected = .5 * (feed.liquid[0].target[0] + 292 + 3.6 * (ema - 43))
        with patch("V3.feeds34._draw", side_effect=lambda rng, mu, sd, lo, hi: mu):
            feed.step()
            other.step()
        self.assertEqual(feed.liquid[0].start, due)
        self.assertAlmostEqual(feed.liquid[0].target[0], expected, places=12)
        self.assertEqual(feed.liquid[0].target, other.liquid[0].target)
        self.assertNotEqual(feed.past_ore, other.past_ore)

    def test_main_fork_preserves_active_liquid_and_batch_ramps(self):
        feed, _ = _start()
        # Align four switches at a legal common observation time by giving
        # the clocks different ages. Verify every committed ramp independently.
        for stage in (*feed.liquid, feed.acid, feed.calcine):
            stage.start = 1 - stage.bounds[0]
            stage.due = 1
        feed.step()
        for _ in range(3):
            feed.step()
        branch = deepcopy(feed)
        branch.redraw(np.random.SeedSequence(36), "main")
        original = [*feed.liquid, feed.acid, feed.calcine]
        redrawn = [*branch.liquid, branch.acid, branch.calcine]
        self.assertNotEqual([s.due for s in original], [s.due for s in redrawn])
        for k in range(3, 121):
            for a, b in zip(original, redrawn):
                self.assertEqual((a.value, a.target, a.duration, a.start),
                                 (b.value, b.target, b.duration, b.start))
                p = .5 * (1 - math.cos(math.pi * min(1., k / a.duration)))
                expected = [x + p * (y - x) for x, y in zip(a.source, a.target)]
                np.testing.assert_allclose(b.value, expected, rtol=0, atol=1e-12)
            feed.step()
            branch.step()
        self.assertFalse(np.array_equal(feed.raw, branch.raw))

    def test_main_clock_survival_not_a_fresh_full_platform(self):
        feed, _ = _start()
        stages = [*feed.liquid, feed.acid, feed.calcine]
        # Three admissible residual minutes in each of four distinct clocks.
        for s in stages:
            s.start = feed.minute - (s.bounds[1] - 3)
            s.due = feed.minute + 1
        starts = [s.start for s in stages]
        draws = []
        for seed in np.random.SeedSequence(123).spawn(2000):
            feed.redraw(seed, "main")
            draws.append([s.due - feed.minute for s in stages])
        self.assertEqual(starts, [s.start for s in stages])
        for col in np.asarray(draws).T:
            self.assertEqual(set(col), {1, 2, 3})
            np.testing.assert_allclose(np.bincount(col)[1:], 2000 / 3, atol=90)
        self.assertGreater(len(set(map(tuple, draws))), 70)

    def test_plan_preserves_all_timings_and_targets_except_future_batch_values(self):
        ref, _ = _start(3)
        for _ in range(65):
            ref.step()
        f = deepcopy(ref)
        f.redraw(np.random.SeedSequence(202), "plan")
        np.testing.assert_array_equal(f.smooth, ref.smooth)
        for i in range(1600):
            a, b = ref.step(), f.step()
            if i == 0:
                self.assertNotEqual(a.m1_true_th, b.m1_true_th)
                self.assertNotEqual(a.cf_true_gl, b.cf_true_gl)
            self.assertEqual(f.ore.values, ref.ore.values)
            for x, y in zip(f.liquid, ref.liquid):
                self.assertEqual((x.due, x.value, x.target), (y.due, y.value, y.target))
            for x, y in ((f.acid, ref.acid), (f.calcine, ref.calcine)):
                self.assertEqual((x.due, x.start, x.duration), (y.due, y.start, y.duration))
        self.assertNotEqual(f.acid.target, ref.acid.target)
        self.assertNotEqual(f.calcine.target, ref.calcine.target)

    def test_micro_innovation_pulse_is_filtered_locally_and_decays(self):
        # Feed a one-sigma innovation into Cf only, followed by zeros. Recompute
        # both exact OU and discrete low-pass response from engineering priors.
        feed, _ = _start()
        feed.raw[:] = 0.
        feed.smooth[:] = 0.
        pulse, zero = np.zeros(9), np.zeros(9)
        pulse[5] = 1.
        rho = math.exp(-1/110)
        lag = 1 - math.exp(-1/32)
        filtered = 0.
        with patch.object(feed, "noise_rng") as noise:
            noise.standard_normal.side_effect = [pulse] + [zero] * 119
            for k in range(120):
                sample = feed.step()
                raw = 1.35 * math.sqrt(1-rho*rho) * rho**k
                filtered += lag * (raw - filtered)
                self.assertAlmostEqual(sample.cf_true_gl, feed.acid.value[0] + filtered)
                self.assertAlmostEqual(feed.raw[5], raw, places=12)
                self.assertEqual(np.count_nonzero(feed.smooth), 1)
                self.assertEqual(sample.beta_sol_true, feed.calcine.value[0])

    def test_input_bounds_and_exact_m3_shutdown(self):
        for j in range(3):
            weights = tuple(float(i == j) for i in range(3))
            feed, _ = _start(j, weights=weights)
            for _ in range(1850):
                s = feed.step()
                m1, m2, m3 = feed.ore.values
                self.assertTrue(16 <= m1 <= 30 and 12 <= m2 <= 26 and 0 <= m3 <= 12)
                if not m3:
                    self.assertEqual(s.m3_true_th, 0.)
                self.assertAlmostEqual(s.m_tot_th, s.m1_true_th + s.m2_true_th + s.m3_true_th)
                self.assertTrue(205 <= s.fsup_true_m3h <= 388)
                self.assertTrue(76 <= s.fmix_true_m3h <= 198)
                self.assertTrue(145 <= s.cf_true_gl <= 195)
                self.assertTrue(22.3 <= s.csup_true_gl <= 27.7)
                self.assertTrue(1.8 <= s.cmix_true_gl <= 3.2)
                self.assertTrue(.865 <= s.beta_sol_true <= .945)
                self.assertTrue(.67 <= s.theta_fast_true <= .77)
                self.assertTrue(.90 <= s.mult_slow_true <= 1.10)
                self.assertEqual((s.temp_true_c, s.f_unmeas_true_m3h), (70., 0.))
                self.assertLessEqual(abs(s.cf_true_gl-feed.acid.value[0]), 2.5 + 1e-12)
                self.assertLessEqual(abs(s.beta_sol_true-feed.calcine.value[0]), .004 + 1e-12)

    def test_clipping_counts_and_shared_batch_small_innovations(self):
        feed, _ = _start()
        feed.smooth[3:] = [300, -300, 20, -.2, -20, 10]
        feed.acid.value = (194.,)
        feed.calcine.value = (.866, .72, 1.0)
        s = feed._sample()
        self.assertEqual((s.fsup_true_m3h, s.fmix_true_m3h), (388., 76.))
        self.assertEqual((s.cf_true_gl, s.beta_sol_true), (195., .865))
        self.assertEqual((s.csup_true_gl, s.cmix_true_gl), (22.3, 3.2))
        for name in ("sup", "mix", "cf", "beta", "csup", "cmix", "beta_noise", "cf_noise"):
            self.assertGreaterEqual(feed.counts[name], 1)
        feed.calcine.target = feed.calcine.value = (.91, .72, 1.)
        feed.calcine.due = 1
        with patch.object(feed, "ore_rng") as rng:
            rng.standard_normal.return_value = np.array([.001, -.001, .001])
            feed.step()
            np.testing.assert_allclose(feed.calcine.target, [.910008, .719985, 1.00003])
            rng.standard_normal.assert_called_once()


if __name__ == "__main__":
    unittest.main()
