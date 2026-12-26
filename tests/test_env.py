"""Check the three delay settings and observation boundaries without offline data."""
import unittest
import numpy as np

from envs import make_env


class EnvironmentTests(unittest.TestCase):
    def test_default_and_invalid_configuration(self):
        env = make_env()
        self.assertEqual(env.cfg.plant.launder_delay_min, 10)
        self.assertEqual(env.cfg.plant.ode_substeps, 24)
        self.assertEqual(env.cfg.instrument.ph_delay_min, 3)
        self.assertEqual((env.episode_steps, env.decision_minutes), (1440, 5))
        self.assertEqual((env.cut_head_minutes, env.window_len), (240, 20))
        for kwargs in ({"delay": 0}, {"delay": float("nan")}, {"response_scale": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_env(**kwargs)
        with self.assertRaises(RuntimeError):
            env.step([95, 37])

    def test_delay_and_history(self):
        for delay in (2, 10, 20):
            with self.subTest(delay=delay):
                env = make_env(delay=delay)
                state, info = env.reset(seed=10023)
                self.assertEqual(env.base_env.plant.delay_steps, 24 * delay)
                self.assertEqual(set(state), {"window", "prev_commands", "flat"})
                self.assertEqual(set(info), {"step", "fa2d_cmd0"})
                self.assertEqual(state["window"].shape, (20, 8))
                self.assertEqual(state["prev_commands"].shape, (20, 2))
                np.testing.assert_array_equal(state["window"].ravel(), state["flat"])
                np.testing.assert_array_equal(state["prev_commands"][-1], info["fa2d_cmd0"])
                x = state["window"].copy()
                u = state["prev_commands"].copy()
                state["window"][:] = -42
                state["prev_commands"][:] = -42
                for action in ([1], [1, 2, 3], [1, np.nan], [np.inf, 1]):
                    with self.assertRaises(ValueError):
                        env.step(action)
                new, reward, term, cut, details = env.step(info["fa2d_cmd0"])
                self.assertEqual(details["step"], 1)
                self.assertFalse(term or cut)
                self.assertTrue(-1 <= reward <= 1)
                self.assertEqual(len(env.get_diagnostics()), 5)
                np.testing.assert_array_equal(new["window"][:-1], x[1:])
                np.testing.assert_array_equal(new["prev_commands"][:-1], u[1:])
                np.testing.assert_array_equal(new["prev_commands"][-1], details["fa2d_cmd_m3h"])
                nxt, *_, meta = env.step_normalized([-1, 1])
                np.testing.assert_array_equal(meta["fa2d_cmd_m3h"], [20, 105])
                np.testing.assert_array_equal(nxt["prev_commands"][-1], [20, 105])

    def test_seeded_reset(self):
        env = make_env()
        before, info = env.reset(seed=10023)
        env.step(info["fa2d_cmd0"])
        after, _ = env.reset(seed=10023)
        self.assertEqual(len(env.get_diagnostics()), 0)
        for name in before:
            np.testing.assert_array_equal(after[name], before[name])


if __name__ == "__main__":
    unittest.main()
