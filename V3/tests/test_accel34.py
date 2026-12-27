"""The optional replay loop must agree exactly with the production Python path."""
from dataclasses import replace
import shutil
import sys
import unittest

from V3.accelerate34 import accelerated
from V3.config import Config
from V3.plant import Plant


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("gcc"),
                     "optional Linux/GCC replay")
class ReplayTests(unittest.TestCase):
    def test_replay_matches_reference(self):
        reference = Plant(Config().process_config().plant)
        reference.reset()
        nominal = reference.nominal_inputs()
        # Include two batch switches, variable liquid feeds, a pump stop,
        # redistribution, and a washout which requires adaptive refinements.
        inputs = [
            replace(nominal, fa1_m3h=90. + t % 7, fa2_m3h=36. + t % 6,
                    fsup_m3h=275. + t % 23,
                    fmix_m3h=0. if 60 <= t < 120 else 135.,
                    m1_th=19. if t < 180 else 0., m2_th=16. if t < 180 else 0.,
                    m3_th=6. if t < 180 else 0.,
                    mult_slow=(.934, 1.044, .96)[min(t // 60, 2)])
            for t in range(360)]
        method = Plant.step_one_minute
        with accelerated() as replay:
            fast = replay(reference.cfg)
            fast.reset()
            self.assertIs(Plant.step_one_minute, method)
            for f in inputs:
                self.assertEqual(method(reference, f), fast.step_one_minute(f))
                self.assertEqual(reference._x, fast._x)
                self.assertEqual(reference._links, fast._links)
        self.assertIs(Plant.step_one_minute, method)
        self.assertEqual(reference.balance(), fast.balance())
        self.assertGreater(fast.balance()["refinements"], 0)


if __name__ == "__main__":
    unittest.main()
