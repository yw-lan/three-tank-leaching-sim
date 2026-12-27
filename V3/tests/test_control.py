import json
import unittest

import numpy as np

from V3.control import FixedPI, handover, metrics, project_command, reward, validate_pair


class DispatchTests(unittest.TestCase):
    def test_reject_invalid_action_before_dispatch(self):
        for bad in (1, [], [3], [[0, 1]], [4, 5, 6], [np.inf, 1], [0, np.nan],
                    [1j, 4], ["1", "2"], [True, True]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_pair(bad)
        for bad in ([19, 0], [176, 0], [30, -1], [30, 0.3], [30, 106]):
            with self.subTest(previous=bad), self.assertRaises(ValueError):
                project_command(bad, [60, 20])

    def test_slew_and_shutoff(self):
        previous = np.array([166, 12.1])
        request = np.array([182, 0.1])
        projected = project_command(previous, request)
        np.testing.assert_array_equal(projected, [175, 0.5])
        np.testing.assert_array_equal(previous, [166, 12.1])
        np.testing.assert_array_equal(request, [182, 0.1])
        for before, wanted, expected in [
            ([24, 12], [0, 0.499], [20, 0]),
            ([100, 20], [1, -100], [88, 8]),
            ([100, 0], [200, 100], [112, 12]),
            ([175, 0], [175, 0.5], [175, 0.5]),
            ([20, 104], [19, 106], [20, 105]),
        ]:
            with self.subTest(before=before, wanted=wanted):
                np.testing.assert_array_equal(project_command(before, wanted), expected)

    def test_repeated_dispatch_has_no_origin_lock(self):
        previous = [20, 105]
        for _ in range(14):
            previous = project_command(previous, [175, 0])
            np.testing.assert_array_equal(project_command(previous, previous), previous)
        np.testing.assert_array_equal(previous, [175, 0])

    def test_handover_is_nearest_without_slew(self):
        np.testing.assert_array_equal(handover([19.9, 0.25]), [20, 0])
        np.testing.assert_array_equal(handover([100, 0.4]), [100, 0.5])
        np.testing.assert_array_equal(handover([176, 106]), [175, 105])


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.u0 = np.array([0.72, 0.28]) * 132.8
        self.y = np.array([3.25, *self.u0, 22.5, 18.5, 0, 285, 135])

    def test_bumpless_transfer_filter_sign_deadband_and_reset(self):
        pi = FixedPI()
        np.testing.assert_allclose(pi.request(self.y, self.u0), 0, atol=1e-12)
        perturbed = self.y.copy()
        perturbed[0] += 0.01
        pi.request(perturbed, self.u0)
        self.assertAlmostEqual(pi.integral, 0)
        perturbed[0] = 3.5
        delta = pi.request(perturbed, self.u0)
        error = 0.8 * 0.25 + 0.2 * 0.01
        self.assertAlmostEqual(pi.integral, 0.042 * 5 * error)
        self.assertAlmostEqual(delta.sum(), 12 * error + pi.integral)
        self.assertAlmostEqual(delta[0] / delta.sum(), 0.72)
        pi.reset()
        np.testing.assert_allclose(pi.request(perturbed, self.u0), 0, atol=1e-12)

    def test_antiwindup_and_invalid_input(self):
        pi = FixedPI()
        pi.request(self.y, self.u0)
        for ph, m3 in [(3.50, 12), (3.00, -12)]:
            row = self.y.copy()
            row[0], row[3] = ph, row[3] + m3
            self.assertGreater(abs(pi.request(row, self.u0)[0]), 12)
            self.assertAlmostEqual(pi.integral, 0)
        with self.assertRaises(ValueError):
            pi.request([np.nan] * 8, self.u0)
        self.assertAlmostEqual(pi.integral, 0)


class ScoringTests(unittest.TestCase):
    def test_closed_band_and_mean_only(self):
        self.assertEqual(reward([3.25] * 5), 0)
        self.assertEqual(reward([3.0] * 5), -0.25)
        self.assertEqual(reward([3.5] * 5), -0.25)
        ph = [2.75, 3.75, 3.25, 3.25, 3.25]
        self.assertEqual(reward(ph), -1.0)
        self.assertEqual(reward(ph, mean_only=True), 0)
        self.assertEqual(reward([3.5], mean_only=True), -0.25)
        for bad in ([3.25], [3.25] * 6, [np.nan] * 5):
            with self.assertRaises(ValueError):
                reward(bad)

    def test_explicit_valve_metrics_and_inclusive_edges(self):
        ph = [3.0, 3.5, 2.75, 3.75, 3.25] + [3.25] * 15
        u = [[20, 0], [22, 2], [24, 0], [24, 0]]
        kpi = metrics(ph, u, [22, 0])
        json.dumps(kpi, allow_nan=False)
        self.assertEqual(kpi["in_band_rate"], 0.9)
        self.assertEqual(kpi["low_rate"], 0.05)
        self.assertEqual(kpi["high_rate"], 0.05)
        self.assertEqual(kpi["mae"], 1.5 / 20)
        self.assertEqual(kpi["violation_area"], 0.5)
        self.assertEqual(kpi["longest_violation_min"], 2)
        self.assertEqual(kpi["recovery_min"], 2)
        self.assertFalse(kpi["recovery_censored"])
        self.assertEqual(kpi["tv"], 10)
        self.assertEqual(kpi["fa1_saturation_rate"], 0.25)
        self.assertEqual(kpi["fa2_saturation_rate"], 0)
        self.assertEqual(kpi["fa2_zero_rate"], 0.75)

    def test_censored_or_no_violation(self):
        kpi = metrics([3.6] + [3.25] * 14, [[120, 105]] * 3, [120, 105])
        self.assertIsNone(kpi["recovery_min"])
        self.assertTrue(kpi["recovery_censored"])
        self.assertEqual(kpi["fa2_saturation_rate"], 1)
        kpi = metrics([3.25] * 5, [[95, 37]], [95, 37])
        self.assertIsNone(kpi["recovery_min"])
        self.assertFalse(kpi["recovery_censored"])
        with self.assertRaises(ValueError):
            metrics([3.25] * 4, [[95, 37]], [95, 37])
