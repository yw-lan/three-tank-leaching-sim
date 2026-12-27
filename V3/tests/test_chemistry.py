"""Material allocation, M5 reduction and chemical invariants for V3.3."""
from dataclasses import replace
import unittest

import numpy as np

from V3._baseline.config import make_v22_2d_config
from V3._baseline.leach_plant import (
    M_FE, M_FE2O3, M_FEOH3, M_ZN, M_ZNO, ZhuyeThreeTankPlant,
)
from V3.chemistry import ACTIVITIES, Kinetics, activity_weights, feed_fluxes


def collapse(x):
    return (x[0], sum(x[1:4]), *x[4:])


class ChemistryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = make_v22_2d_config().plant
        self.legacy = ZhuyeThreeTankPlant(self.cfg)
        self.u = self.legacy.nominal_inputs()
        self.x = (0.4, 0.1, 0.6, 0.3, 1.0, 0.01, 0.012, 140., 2.0, 2.3)

    def test_partition_and_local_feeds(self):
        for a in (0.90, 0.93, 1., 1.04, 1.10):
            weights = activity_weights(a)
            self.assertGreaterEqual(min(weights), 0)
            self.assertAlmostEqual(sum(weights), 1)
            self.assertAlmostEqual(np.dot(ACTIVITIES, weights), a)
            self.assertEqual(weights[0] * weights[2], 0)
            u = replace(self.u, m3_th=7.0, mult_slow=a)
            q, j = feed_fluxes(self.cfg, u)
            q_old, j_old = self.legacy._tank_feed_fluxes(u)
            np.testing.assert_allclose(q, q_old)
            np.testing.assert_allclose([collapse(row) for row in j], j_old)
            # Tank 3 receives solids even with no local liquid stream.
            self.assertEqual(q[2], 0.0)
            self.assertGreater(j[2, 1:4].sum(), 0.0)
            for row in j:
                np.testing.assert_allclose(row[1:4] / row[1:4].sum(), weights)
        np.testing.assert_allclose(activity_weights(1.04), [0.0, 0.6, 0.4])

    def test_no_oxide_floor_or_invalid_mass(self):
        beta = (self.cfg.w_zn_sulf + 0.0001) / self.cfg.w_zn_tot
        _, j = feed_fluxes(self.cfg, replace(self.u, beta_sol=beta))
        self.assertAlmostEqual(j[0, :4].sum(), 0.0001 * M_ZNO / M_ZN * 22.5 * 1000 / 60)
        for bad in (dict(beta_sol=0.001), dict(theta_fast_zno=1.01), dict(m1_th=-0.1),
                    dict(mult_slow=1.11), dict(fsup_m3h=np.nan)):
            with self.assertRaises(ValueError):
                feed_fluxes(self.cfg, replace(self.u, **bad))

    def test_single_bin_recovers_m5_source_and_ph(self):
        for t in (68., 70., 72.):
            for a in ACTIVITIES:
                x = (self.x[0], *activity_weights(a), *self.x[4:])
                u = replace(self.u, temp_c=t, mult_slow=a)
                kin = Kinetics(self.cfg, u)
                source, ph, _ = self.legacy.reaction_rates_and_sources(
                    np.array(collapse(x)), t, mult_slow=a)
                np.testing.assert_allclose(collapse(kin.source(x)), source, rtol=1e-10, atol=1e-12)
                self.assertAlmostEqual(kin.ph(x), ph, places=10)

    def test_shared_area_selective_consumption_and_no_relabel(self):
        k = Kinetics(self.cfg, self.u)
        s = k.source(self.x)
        np.testing.assert_allclose(np.array(s[1:4]) / self.x[1:4] / s[2] * self.x[2],
                                   ACTIVITIES)
        # The symmetric low/high mix has mean activity one.
        sym = (self.x[0], 0.5, 0., 0.5, *self.x[4:])
        one = (self.x[0], 0., 1., 0., *self.x[4:])
        empty = (self.x[0], 0., 0., 0., *self.x[4:])
        np.testing.assert_allclose(collapse(k.source(sym)), collapse(k.source(one)))
        self.assertEqual(k.source(empty)[1:4], (0., 0., 0.))
        changed = replace(self.u, mult_slow=1.1)
        self.assertEqual(s, Kinetics(self.cfg, changed).source(self.x))
        self.assertNotEqual(s, Kinetics(self.cfg, changed, global_activity=True).source(self.x))

    def test_chemical_invariants_at_both_iron_regimes(self):
        k = Kinetics(self.cfg, self.u)
        # The two low-acid states are supersaturated in the M5 iron closure.
        for h, positive in ((-0.002, True), (0.003, True), (0.01, False), (0.6, False)):
            x = (*self.x[:6], h, *self.x[7:])
            s = k.source(x)
            z, ox, p = sum(s[:4]) / M_ZNO, s[4] / M_FE2O3, s[5] / M_FEOH3
            self.assertAlmostEqual(z + s[7] / M_ZN, 0, places=14)
            self.assertAlmostEqual(2 * ox + p + s[8] / M_FE, 0, places=14)
            self.assertAlmostEqual(s[6] - 2 * z - 6 * ox - 3 * p, 0, places=14)
            self.assertEqual(s[9], 0)
            self.assertEqual(s[5] > 0, positive)

    def test_signed_proton_balance_and_zero_sulfate(self):
        k = Kinetics(self.cfg, self.u)
        for total in (-0.01, 0., 0.001, 0.3, 2.0):
            for sulfate in (0., 0.001, 2.3):
                ph = k.ph((*self.x[:6], total, 140., 1., sulfate))
                h = 10 ** (-ph) / self.cfg.gamma_h
                residual = (h + self.cfg.f_free_so4 * sulfate * h / (self.cfg.ka2_ref + h)
                            - (self.cfg.kw_ref + self.cfg.kh_zn_ref * 140. / M_ZN) / h - total)
                self.assertLess(abs(residual), 1e-9)
        self.assertLess(k.max_residual, 1e-9)
