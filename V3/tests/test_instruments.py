"""Instrument-level acceptance checks for V3.2."""
import math
import unittest
from dataclasses import replace

import numpy as np

from V3._baseline.disturbances import ExogenousSample
from V3._baseline.instrumentation import BypassPHSensor, DCSFlowSensorBank, DualSpentAcidActuator
from V3._baseline.config import make_v22_2d_config
from V3.instruments import LAB_FIELDS, LabQueue, PairedFlowSensors


FEED = ExogenousSample(
    m_tot_th=46.0, m1_true_th=22.5, m2_true_th=18.5, m3_true_th=5.0,
    fsup_true_m3h=285.0, fmix_true_m3h=135.0, alpha_acid_true=0.72,
    alpha_calc_true=22.5 / 46, cf_true_gl=170.0, csup_true_gl=25.0,
    cmix_true_gl=2.5, beta_sol_true=0.91, temp_true_c=70.0, enable_belt_drift=True,
)


class SensorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = make_v22_2d_config()

    def test_valves_stiction_rate_reversal_and_seating(self):
        valves = DualSpentAcidActuator(self.cfg.plant, self.cfg.instrument)
        valves.reset(95, 37)
        self.assertEqual(valves.step(95.5, 37.3), (132, 95, 37))
        total, q1, q2 = valves.step(107, 25)
        maximum = 12 * (1 - math.exp(-2))
        self.assertAlmostEqual(q1, 95 + maximum)
        self.assertAlmostEqual(q2, 37 - maximum)
        self.assertAlmostEqual(total, 132)
        _, q1r, q2r = valves.step(95, 37)
        self.assertLess(q1r, q1)
        self.assertGreater(q2r, q2)
        valves.reset(95, 0.5)
        self.assertEqual(valves.step(95, 0.49)[2], 0)
        self.assertGreater(valves.step(95, 0.5)[2], 0)

    def test_ph_three_minute_delay_then_cell_response(self):
        cfg = self.cfg.instrument
        cfg.ph_noise_sigma = 0
        probe = BypassPHSensor(cfg)
        rng = np.random.default_rng(1)
        probe.reset(rng, 3.25, enable_drift=False)
        ys = [probe.measure(rng, v, enable_drift=False) for v in [3.0] + [3.25] * 4]
        self.assertEqual(ys[:3], [3.25] * 3)
        self.assertAlmostEqual(ys[3], 3.25 - 0.25 * (1 - math.exp(-0.5)))
        self.assertAlmostEqual(ys[4], 3.25 + (ys[3] - 3.25) * math.exp(-0.5))

    def test_all_on_matches_legacy_meter_distributions_and_values(self):
        old = DCSFlowSensorBank(self.cfg.instrument)
        new = PairedFlowSensors(self.cfg.instrument)
        a, b = np.random.default_rng(31), np.random.default_rng(31)
        old.reset(a)
        new.reset(b)
        for _ in range(30):
            params = dict(fa1_true=94.0, fa2_true=38.0, exo=FEED)
            self.assertEqual(old.measure_flows(a, **params), new.measure_flows(b, **params))

    def test_zero_flows_do_not_shift_other_or_later_measurements(self):
        a, b = np.random.default_rng(2), np.random.default_rng(2)
        left = PairedFlowSensors(self.cfg.instrument)
        right = PairedFlowSensors(self.cfg.instrument)
        left.reset(a)
        right.reset(b)
        stopped = replace(FEED, m3_true_th=0, fmix_true_m3h=0)
        for t in range(50):
            off = t % 3 == 0
            x = left.measure_flows(a, fa1_true=95, fa2_true=37, exo=FEED)
            y = right.measure_flows(b, fa1_true=95, fa2_true=0 if off else 37,
                                    exo=stopped if off else FEED)
            if off:
                x.update(fa2_meas=0.0, m3_meas=0.0, fmix_meas=0.0)
            self.assertEqual(x, y)
        self.assertEqual(a.random(), b.random())

    def test_drift_switches_do_not_shift_white_noise(self):
        a, b = np.random.default_rng(9), np.random.default_rng(9)
        left = PairedFlowSensors(self.cfg.instrument)
        right = PairedFlowSensors(replace(self.cfg.instrument, belt_bias_sigma=0.0))
        left.reset(a)
        right.reset(b, enable_drift=False)
        for t in range(10):
            x = left.measure_flows(a, fa1_true=95, fa2_true=37, exo=FEED)
            y = right.measure_flows(b, fa1_true=95, fa2_true=37,
                                    exo=replace(FEED, enable_belt_drift=False),
                                    advance_drift=t % 2 == 0)
            for key in ("fa1_meas", "fa2_meas", "fmix_meas", "fsup_meas"):
                self.assertEqual(x[key], y[key])
            self.assertEqual(y["belt_bias_m1"], 0.0)
        self.assertEqual(a.random(), b.random())


class LabTests(unittest.TestCase):
    def test_release_and_sample_ages(self):
        lab = LabQueue(1)
        with self.assertRaises(ValueError):
            lab.observe(1, 170, 0.91)
        table = np.stack([lab.observe(t, 170 + t / 100, 0.91) for t in range(601)])
        self.assertEqual(table.shape, (601, len(LAB_FIELDS)))
        self.assertEqual(table.dtype, np.float64)
        np.testing.assert_array_equal(table[:60], 0)
        np.testing.assert_array_equal(table[60, 2:], [1, 0, 60, 0])
        np.testing.assert_array_equal(table[120, 2:], [1, 1, 120, 120])
        np.testing.assert_array_equal(table[60:300, 0], table[60, 0])
        np.testing.assert_array_equal(table[300, 2:], [1, 1, 60, 300])
        np.testing.assert_array_equal(table[120:600, 1], table[120, 1])
        np.testing.assert_array_equal(table[600, 2:], [1, 1, 120, 120])

    def test_unreleased_differences_remain_hidden(self):
        a, b = LabQueue(9), LabQueue(9)
        for t in range(601):
            x = a.observe(t, 170.0, 0.91)
            y = b.observe(t, 180.0 if t >= 240 else 170.0, 0.88 if t >= 480 else 0.91)
            self.assertAlmostEqual(y[0] - x[0], 10.0 if t >= 300 else 0.0)
            self.assertAlmostEqual(y[1] - x[1], -0.03 if t >= 600 else 0.0)
            np.testing.assert_array_equal(x[2:], y[2:])

    def test_missed_samples_expire_after_two_periods(self):
        lab = LabQueue(12)
        lab.observe(0, 170, 0.91)
        for t in range(1, 962):
            row = lab.observe(t, math.nan, math.nan)
            self.assertEqual(bool(row[2]), 60 <= t <= 480)
            self.assertEqual(bool(row[3]), 120 <= t <= 960)
        np.testing.assert_array_equal(row, 0)
