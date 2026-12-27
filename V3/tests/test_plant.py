"""Independent timing, flux and restart checks for the physical process."""
import copy
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import numpy as np

from V3.chemistry import Kinetics, feed_fluxes
from V3.config import Config
from V3.plant import Plant


class PlantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config(delay_min=2).process_config().plant
        cls.origin = Plant(cls.cfg)
        cls.origin.reset()
        cls.nominal = cls.origin.nominal_inputs()

    def setUp(self):
        self.p = copy.deepcopy(self.origin)

    def test_d2_only_upstream_feed_arrives_at_minutes_1_3_5(self):
        u = replace(self.nominal, m2_th=0., m3_th=0., mult_slow=1.10)
        self.assertEqual(self.p.state.shape, (3, 10))
        np.testing.assert_array_equal(self.p.state[:, 3], np.zeros(3))
        for minute in range(1, 6):
            self.p.step_one_minute(u)
            expected = [True, minute >= 3, minute >= 5]
            np.testing.assert_array_equal(self.p.state[:, 3] > 0, expected)

    def test_local_feeds_are_not_delayed(self):
        for tank in (1, 2):
            p = copy.deepcopy(self.origin)
            u = replace(self.nominal, m1_th=0., m2_th=7. if tank == 1 else 0.,
                        m3_th=7. if tank == 2 else 0., mult_slow=1.10)
            p.step_one_minute(u)
            np.testing.assert_array_equal(p.state[:, 3] > 0, np.arange(3) == tank)

    def test_no_new_solids_no_effect_of_changing_activity(self):
        self.p.step_one_minute(replace(self.nominal, mult_slow=1.10))
        self.assertGreater(self.p.state[0, 3], 0.)
        other = copy.deepcopy(self.p)
        no_ore = replace(self.nominal, m1_th=0., m2_th=0., m3_th=0.)
        for _ in range(8):
            a = self.p.step_one_minute(replace(no_ore, mult_slow=0.90))
            b = other.step_one_minute(replace(no_ore, mult_slow=1.10))
            self.assertEqual(a, b)
            np.testing.assert_array_equal(self.p.state, other.state)

    def test_link_carries_integral_of_sulfate_not_end_of_step_concentration(self):
        # Sulfate is passive. The first CSTR has an analytic solution at
        # constant inlet over one minute. A step in Cf makes quadrature visible.
        u = replace(self.nominal, cf_gl=190.)
        q, j = feed_fluxes(self.cfg, u)
        v, c0 = self.p.volumes[0], self.p.state[0, 9]
        css = j[0, 9] / q[0]
        expected = j[0, 9] + v * (c0 - css) * (-math.expm1(-q[0] / v))
        self.p.step_one_minute(u)
        sent = list(self.p._links[0])[-self.p.substeps:]
        integral = sum(amount[9] for _, amount in sent)
        self.assertAlmostEqual(sum(dv for dv, _ in sent), q[0], places=11)
        self.assertAlmostEqual(integral, expected, places=10)
        self.assertAlmostEqual(integral, j[0, 9] + v * (c0 - self.p.state[0, 9]), places=10)
        end = css + (c0 - css) * np.exp(-q[0] / v * np.arange(1, 25) / 24)
        self.assertGreater(abs(integral - q[0] * end.mean()), 1e-6)

    def test_checkpoint_replays_120_minutes_and_full_ledger(self):
        u = replace(self.nominal, mult_slow=0.93, m3_th=6., fsup_m3h=325.)
        self.p.step_one_minute(u)
        saved = self.p.snapshot()
        clone = Plant(self.cfg)
        clone.restore(saved)
        for minute in range(120):
            feed = u if minute % 20 < 7 else self.nominal
            self.assertEqual(self.p.step_one_minute(feed), clone.step_one_minute(feed))
        np.testing.assert_array_equal(self.p.state, clone.state)
        self.assertEqual(self.p.balance(), clone.balance())
        clone.restore(saved)
        self.assertEqual(clone.balance()["minutes"], 1)
        self.assertEqual(clone.step_one_minute(u), self._two_minutes(u))

    def _two_minutes(self, u):
        p = copy.deepcopy(self.origin)
        p.step_one_minute(u)
        return p.step_one_minute(u)

    def test_reject_incompatible_snapshot(self):
        saved = self.p.snapshot()
        with self.assertRaises(ValueError):
            self.p.restore({**saved, "schema": "V3.2:24"})
        with self.assertRaises(ValueError):
            Plant(replace(self.cfg, launder_delay_min=10.)).restore(saved)
        with self.assertRaises(ValueError):
            Plant(self.cfg, global_activity=True).restore(saved)

    def test_failed_stage_preserves_the_complete_pre_minute_snapshot(self):
        original = Kinetics.source
        count = 0
        def interrupted(kinetics, x):
            nonlocal count
            count += 1
            if count == 19:
                raise FloatingPointError("synthetic failure")
            return original(kinetics, x)
        u = replace(self.nominal, cf_gl=172.)
        with patch.object(Kinetics, "source", interrupted):
            with self.assertRaises(FloatingPointError):
                self.p.step_one_minute(u)
        record = self.p.failure_record()
        self.assertEqual((record["minute"], record["substep"], record["tank"]), (0, 1, 2))
        self.p.restore(record["snapshot"])
        ref = copy.deepcopy(self.origin)
        for _ in range(8):
            self.assertEqual(self.p.step_one_minute(record["input"]), ref.step_one_minute(u))
        self.assertEqual(self.p.balance(), ref.balance())

    def test_stiff_conservative_transfer_refines_without_advancing_fifo_clock(self):
        # Large artificial fast -> middle transfer forces an invalid RK stage.
        # Its equal-and-opposite rates preserve the modeled invariants.
        def transfer(kinetics, x):
            rate = 96. * x[0]
            return (-rate, 0., rate, 0., 0., 0., 0., 0., 0., 0.)

        u = replace(self.nominal, m2_th=0., m3_th=0., mult_slow=1.1)
        with patch.object(Kinetics, "source", transfer):
            for t in range(1, 6):
                self.p.step_one_minute(u)
                np.testing.assert_array_equal(self.p.state[:, 3] > 0, [True, t >= 3, t >= 5])
        ledger = self.p.balance()
        self.assertGreater(ledger["refinements"], 0)
        self.assertLessEqual(max(ledger["relative"].values()), 1e-8)
        self.assertEqual(ledger["minutes"], 5)
