"""Exercise the real 24-substep process across the V3 decision boundary."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from V3 import COLUMNS, Config, FixedPI, make_env
from V3.control import reward
from V3.dataset import save_tables
from V3.freeze import check


class ConfigurationTests(unittest.TestCase):
    def test_frozen_process(self):
        self.assertEqual(check()["vendored_files"], 4)
        options = Config()
        self.assertEqual((options.delay_min, options.episode_steps, options.history_steps),
                         (2, 1440, 24))
        self.assertFalse(options.labs)
        self.assertEqual(len(COLUMNS), 8)
        for d in (2, 5, 10):
            cfg = Config(delay_min=d).process_config()
            self.assertEqual(cfg.plant.launder_delay_min, d)
            self.assertEqual(cfg.plant.ode_substeps, 24)
            self.assertEqual(cfg.instrument.ph_delay_min, 3)
            self.assertEqual(cfg.plant.tank_volumes_m3, (300.,) * 3)

    def test_invalid_time_bases(self):
        for bad in ({"history_steps": 0}, {"history_steps": 49}, {"episode_steps": -1},
                    {"delay_min": 0}, {"delay_min": 2.01}, {"delay_min": np.nan},
                    {"extra_ph_delay_min": -1}, {"warmup_min": 239}, {"labs": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Config(**bad)
        self.assertEqual(Config(episode_steps=1).plan_minutes, Config().plan_minutes)


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.origin = make_env(episode_steps=24, disturbances="legacy")
        cls.first, cls.meta = cls.origin.reset(seed=10023)

    def setUp(self):
        self.env = copy.deepcopy(self.origin)

    def test_public_whitelist_and_invalid_actions(self):
        self.assertEqual(set(self.first), {"window"})
        self.assertEqual(self.first["window"].shape, (24, 8))
        self.assertEqual(self.meta, {"step": 0, "time_min": 0})
        with self.assertRaises(RuntimeError):
            make_env().step([0, 0])
        old = self.env.command
        for bad in ([0], [[0, 0]], [1, 2, 3], [np.inf, 0], [0, np.nan], ["1", "2"]):
            with self.assertRaises(ValueError):
                self.env.step(bad)
        np.testing.assert_array_equal(self.env.command, old)
        self.assertEqual(self.env._process.minute, 240)
        with self.assertRaises(RuntimeError):
            self.env.audit()
        o, r, term, cut, info = self.env.step([50, -70])
        ref = copy.deepcopy(self.origin)
        o2, r2, *_ = ref.step([12, -12])
        np.testing.assert_array_equal(o["window"], o2["window"])
        self.assertEqual(r, r2)
        self.assertFalse(term or cut)
        self.assertEqual(set(info), {"step", "time_min", "action", "limited", "command"})
        np.testing.assert_allclose(info["action"], [12, -12])
        self.assertTrue(info["limited"].all())
        info["command"][:] = -50
        o["window"][:] = -50
        np.testing.assert_allclose(self.env.command, old + [12, -12])
        np.testing.assert_array_equal(self.env.transitions()["next_window"][0], o2["window"])
        self.assertFalse(self.env.transitions()["truncated"][0])

    def test_interval_accounting_and_termination(self):
        previous = self.first["window"]
        for i in range(24):
            delta = ([0, 0], [6, -6], [-6, 6], [-2, -2])[i % 4]
            obs, r, done, truncated, info = self.env.step(delta)
            self.assertEqual((done, truncated), (False, i == 23))
            self.assertEqual((info["step"], info["time_min"]), (i + 1, 5 * (i + 1)))
            current = obs["window"]
            np.testing.assert_array_equal(current[:-1], previous[1:])
            last = self.env.audit()["minute_measured"][-5:]
            np.testing.assert_array_equal(last.mean(axis=0), current[-1])
            self.assertEqual(r, reward(last[:, 0]))
            previous = current
        with self.assertRaises(RuntimeError):
            self.env.step([0, 0])
        audit = self.env.audit()
        t = self.env.transitions()
        np.testing.assert_array_equal(t["command_delta"], audit["action"])
        np.testing.assert_array_equal(t["reward"], audit["reward"])
        np.testing.assert_array_equal(t["time_min"], np.arange(0, 120, 5))
        self.assertEqual(t["truncated"].sum(), 1)
        self.assertFalse({"locked", "ph_true", "flow_true"} & audit.keys())
        truth = self.env.audit(include_truth=True)
        self.assertEqual(truth["ph_true"].shape, (120,))
        self.assertFalse(np.array_equal(truth["flow_true"], truth["locked"]))
        self.assertAlmostEqual(self.env.evaluate()["true"]["mae"],
                               np.abs(truth["ph_true"] - 3.25).mean())

    def test_counterfactual_zero_does_not_shift_flow_noise(self):
        b = copy.deepcopy(self.origin)
        for _ in range(6):
            a_obs, *_ = self.env.step_absolute([90, 0])
            b_obs, *_ = b.step_absolute([90, 40])
            np.testing.assert_array_equal(a_obs["window"][:, 3:], b_obs["window"][:, 3:])
        self.assertEqual(a_obs["window"][-1, 2], 0.)
        self.assertGreater(b_obs["window"][-1, 2], 39.)
        self.assertEqual(self.env.audit(include_truth=True)["flow_true"][-1, 1], 0.)

    def test_same_observation_different_future(self):
        b = copy.deepcopy(self.origin)
        # Perturb only the future precomputed tape, never the completed records.
        b._process.feeds._fsup_traj[241:250] += 15.
        request = FixedPI().request(self.first["window"][-1], self.env.command)
        other = FixedPI().request(b._observation()["window"][-1], b.command)
        np.testing.assert_array_equal(request, other)
        left = self.env.step(request)[0]["window"]
        right = b.step(other)[0]["window"]
        np.testing.assert_array_equal(left[:-1], right[:-1])
        self.assertAlmostEqual(right[-1, 6] - left[-1, 6], 12.)

    def test_reset_history_lengths_and_labs(self):
        alt = make_env(disturbances="legacy", episode_steps=12, history_steps=36, labs=True, mean_only=True)
        first, _ = alt.reset(seed=10023)
        self.assertEqual(set(first), {"window", "lab"})
        self.assertEqual(first["window"].shape, (36, 8))
        np.testing.assert_array_equal(first["window"][-24:], self.first["window"])
        np.testing.assert_array_equal(first["lab"][2:], [1, 1, 240, 240])
        first["window"][:] = -1
        first["lab"][:] = -1
        for i in range(12):
            obs, r, _, cut, _ = alt.step([0, 0])
            base = self.env.step([0, 0])[0]
            np.testing.assert_array_equal(obs["window"][-24:], base["window"])
            self.assertEqual(r, reward([obs["window"][-1, 0]], mean_only=True))
            self.assertEqual(obs["lab"][4], 60 if cut else 245 + 5 * i)
        t = alt.transitions()
        np.testing.assert_array_equal(t["lab"][1:], t["next_lab"][:-1])
        np.testing.assert_array_equal(t["reward"], alt.audit()["reward"])
        with TemporaryDirectory(dir=".") as path:
            save_tables(path, t)
            for kind in ("field", "simulation"):
                with np.load(Path(path) / (kind + ".npz"), allow_pickle=False) as data:
                    self.assertEqual(data["lab"].shape, (12, 6))
                    self.assertEqual(data["lab"][-1, 4], 295)
                    self.assertEqual(data["next_lab"][-1, 4], 60)
        again, _ = alt.reset(seed=10023)
        np.testing.assert_array_equal(again["window"][-24:], self.first["window"])
        self.assertEqual(again["lab"][4], 240)
