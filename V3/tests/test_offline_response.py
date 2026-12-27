import unittest

import numpy as np

from V3.offline.design import N, TEST
from V3.offline.probes import PLANS, starts
from V3.offline.response import CENTER, WIDTH, _fit, forecast, scores


class ResponseTests(unittest.TestCase):
    def test_strata_and_plans(self):
        for seed in TEST:
            t = starts(seed)
            np.testing.assert_array_equal((t - 48) // 57, np.arange(24))
            self.assertLessEqual(t[-1] + 24, N)
        np.testing.assert_array_equal(PLANS[:, 1:], 0.)
        np.testing.assert_array_equal(PLANS[:, 0].sum(1), [0., 3., -3., 0., 0.])

    def test_unobserved_history_and_total_only_invariance(self):
        x = np.tile(CENTER, (1, 48, 1))
        rng = np.random.default_rng(35)
        a = rng.normal(size=(200, 2*WIDTH+1))
        beta = _fit(a.T @ a, "total")
        p = forecast(x, PLANS[None], beta)
        np.testing.assert_allclose(p[:, 0], p[:, 3], atol=1e-10)
        np.testing.assert_allclose(p[:, 0], p[:, 4], atol=1e-10)
        np.testing.assert_allclose(p[0, :, 0], p[0, 0, 0])
        x[:, :24] += 10.
        np.testing.assert_array_equal(p, forecast(x, PLANS[None], beta))

    def test_swap_ties_and_minute_risk(self):
        pred = np.full((1, 5, 24), 3.25)
        truth = np.full((1, 5, 120), 3.25)
        truth[0, 3, 0] = 3.55
        result = scores(pred, truth)
        self.assertAlmostEqual(result["unsafe"], .2)
        self.assertEqual(result["miss"], 1.)
        self.assertEqual(result["swap_pair_error"], .5)
        self.assertGreater(result["swap_rmse"], 0.)
        self.assertEqual(result["sync_rmse"], 0.)
