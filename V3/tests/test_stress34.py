"""Isolated inlet replay and pressure experiments."""
from copy import deepcopy
from dataclasses import replace
import unittest

from V3._baseline.disturbances import ExogenousSample
from V3.stress34 import FlowReplay, Stress


F = ExogenousSample(41., 22.5, 18.5, 0., 285., 135., .72, 22.5 / 41,
                    170., 25., 2.5, .91, 70., True)


class StressTests(unittest.TestCase):
    def test_transfer_conservation_and_duration(self):
        s = Stress("transfer", 4, 8)
        count = 0
        for i in range(420):
            x = s.apply(i, F)
            self.assertAlmostEqual(x.m_tot_th, 41.)
            self.assertAlmostEqual(x.m1_true_th / x.m2_true_th, 22.5 / 18.5)
            self.assertEqual(x.fsup_true_m3h, F.fsup_true_m3h)
            count += x.m3_true_th == s.target
        self.assertTrue(165 <= count <= 315)
        self.assertEqual(s.status["phase"], "done")
        self.assertEqual(x, F)

    def test_transfer_low_headroom_and_overflow(self):
        s = Stress("transfer", 0, 1)
        scarce = replace(F, m1_true_th=13.2, m2_true_th=15., m_tot_th=28.2)
        for i in range(20):
            x = s.apply(i, scarce)
            self.assertGreaterEqual(x.m1_true_th, 13. - 1e-12)
            self.assertAlmostEqual(x.m_tot_th, 28.2)
        self.assertGreater(s.status["limited_minutes"], 0)
        high = replace(F, m3_true_th=12., m_tot_th=53.)
        for i in range(20, 40):
            self.assertEqual(s.apply(i, high).m3_true_th, 12.)
        self.assertEqual(s.status["reason"], "M3 started")
        blocked = Stress("transfer", 0, 1)
        self.assertEqual(blocked.apply(0, high), high)
        self.assertEqual(blocked.status["phase"], "cancelled")
        self.assertEqual(blocked.apply(1, F), F)

    def test_pump_compensation_uses_only_check_minute(self):
        s = Stress("pump", 0, 10)
        n = 0
        for i in range(s.check):
            n += s.apply(i, F).fmix_true_m3h == 0.
        skip = deepcopy(s)
        extra = 0.
        for i in range(s.check, 220):
            x = s.apply(i, F)
            sup = 342 if i == s.check else 285
            z = skip.apply(i, replace(F, fsup_true_m3h=sup))
            self.assertEqual(z.fsup_true_m3h, sup)
            self.assertEqual(x.fmix_true_m3h, z.fmix_true_m3h)
            n += x.fmix_true_m3h == 0.
            extra = max(extra, x.fsup_true_m3h - 285)
        self.assertTrue(50 <= n <= 115)
        self.assertTrue(22 <= extra <= 48)
        self.assertEqual(x, F)

    def test_pump_caps_and_replays(self):
        s = Stress.at_random("pump", 3, 10, 23)
        copy = deepcopy(s)
        for t in range(250):
            x = F if t < 43 else replace(F, fsup_true_m3h=383.)
            out = s.apply(t, x)
            self.assertEqual(copy.apply(t, x), out)
            self.assertLessEqual(out.fsup_true_m3h, 388.)
        self.assertGreater(s.status["limited_minutes"], 0)
        with self.assertRaises(ValueError):
            s.apply(251, F)

    def test_acid_extended_dose_and_duration(self):
        f = replace(F, cf_true_gl=180.)
        s = Stress("acid", 100, 5, amplitude=20, ramp=30, duration=120)
        vals = [s.apply(t, f).cf_true_gl for t in range(99, 221)]
        self.assertEqual(vals[0], 180.)
        self.assertAlmostEqual(vals[15], 190.)
        self.assertEqual(vals[30:121], [200.] * 91)
        self.assertTrue(s.status["extended"])
        self.assertEqual(vals[-1], f.cf_true_gl)
        s = Stress("acid", 0, 7, amplitude=-5)
        self.assertEqual(s.apply(0, F), replace(F, cf_true_gl=165.))
        with self.assertRaises(ValueError):
            Stress("acid", 0, 7, amplitude=-15)

    def test_joint_flow_replay(self):
        rows = [[21, 16, 7, 333, 0], [22, 17, 5, 305, 102]]
        replay = FlowReplay(rows, start=1)
        rows[0][0] = 0
        self.assertEqual(replay.apply(0, F), F)
        x = replay.apply(1, F)
        self.assertEqual((x.m1_true_th, x.m_tot_th, x.fsup_true_m3h), (21., 44., 333.))
        self.assertEqual(x.alpha_calc_true, 21 / 44)
        self.assertEqual(x.cf_true_gl, F.cf_true_gl)
        self.assertEqual(replay.apply(2, F).fmix_true_m3h, 102.)
        with self.assertRaises(IndexError):
            replay.apply(3, F)
        with self.assertRaises(ValueError):
            FlowReplay([[0, 1, 2, 3, float("nan")]])
