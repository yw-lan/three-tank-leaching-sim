"""Regression tests for causal policies and matched, minute-resolution scoring."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from V3 import make_env
from V3.offline.evaluate import evaluate, rollout, score, write_csv


class ScoreTests(TestCase):
    def setUp(self):
        self.balance = {"relative": {"Zn": 0.}, "max_ph_residual": 0.}
        self.initial = np.zeros((24, 8))
        self.audit = dict(
            ph_true=np.array([3., 3.50, 3.75, 2.75, 3.8, 2.7, 3.25, 3.25, 2.9, 2.9]),
            minute_measured=np.full((10, 8), 3.25),
            action=np.array([[1., 1.], [2., -2.]]),
            locked=np.zeros((10, 2)), flow_true=np.arange(20).reshape(10, 2),
            limited=np.array([[False, True], [False, False]]), reward=np.array([-1., -2.]))

    def test_band_edges_depth_lengths_and_tv(self):
        result = score(self.audit, self.balance, self.initial)
        self.assertEqual(result["true"], 40.)
        self.assertEqual(result["meas"], 100.)
        self.assertEqual(result["deep"], 20.)
        self.assertEqual(result["worst"], 4)
        self.assertEqual(result["stuck"], 100.)
        self.assertEqual(result["effective"], 0.)
        self.assertEqual(result["tv"], 3. * 288)
        self.assertEqual(result["tv_flow_true"], 4. * 1440)
        self.assertEqual(result["cmd_to1"], 50.)
        self.assertEqual(result["cmd_up"], 50.)
        self.assertEqual(result["limited"], 50.)
        self.assertEqual(result["reward"], -1.5)
        self.audit["ph_true"][:] = 2.7
        self.assertEqual(score(self.audit, self.balance, self.initial)["worst"], 10)
        self.audit["ph_true"][:] = 3.25
        self.assertEqual(score(self.audit, self.balance, self.initial)["worst"], 0)

    def test_faults_not_silent(self):
        with self.assertRaises(ValueError):
            score(self.audit, self.balance, self.initial, start_min=5)
        self.balance["max_ph_residual"] = 1e-5
        with self.assertRaises(RuntimeError):
            score(self.audit, self.balance, self.initial)


class RolloutTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # Small real snapshot for unit tests. The CLI always uses full mature(seed).
        env = make_env(warmup_min=120, episode_steps=36)
        obs, _ = env.reset(seed=36999)
        cls.initial = obs["window"]
        cls.snapshot = env.snapshot()

    def test_actor_isolation_and_paired_replay(self):
        calls = []

        def actor(window):
            calls.append(window.copy())
            window[:] = -1.
            return np.zeros(2)

        with patch("V3.offline.evaluate.mature", return_value=self.snapshot) as source:
            result = evaluate([36999], {"custom": lambda: actor,
                                        "hold": lambda: lambda w: np.zeros(2)},
                              hours=1, history_min=60, skip_min=10)
            source.assert_called_once_with(36999)
        self.assertEqual(len(calls), 12)
        np.testing.assert_array_equal(calls[0], self.initial[-12:])
        np.testing.assert_array_equal(calls[1][:-1], calls[0][1:])
        for key in ("true", "mae", "reward", "tv_flow_true"):
            self.assertEqual(result[0][key], result[1][key])
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "scores.csv"
            write_csv(target, result)
            with target.open(encoding="utf-8", newline="") as stream:
                self.assertEqual([row["policy"] for row in csv.DictReader(stream)], ["custom", "hold"])
            with self.assertRaises(FileExistsError):
                write_csv(target, result)

    def test_real_history_and_scoring_offset(self):
        history = []
        def act(window):
            history.append(window)
            return [0., 0.]
        out = rollout(self.snapshot, 36999, act, hours=1, history_min=240, burn_min=120)
        self.assertEqual(len(history), 12)
        self.assertEqual(history[0].shape, (48, 8))
        np.testing.assert_array_equal(history[0][:24], self.initial)
        np.testing.assert_array_equal(history[1][:-1], history[0][1:])
        self.assertEqual(out["move"], 0.)
        self.assertEqual(out["tv"], 0.)
        for name in ("rec", "light", "pi"):
            stats = rollout(self.snapshot, 36999, name, hours=1)
            self.assertAlmostEqual(stats["true"] + stats["low"] + stats["high"], 100.)

    def test_invalid_actor_and_window(self):
        for options in ({"history_min": 180}, {"hours": 120, "burn_min": 5},
                        {"hours": 1, "skip_min": 56}, {"burn_min": -5}, {"hours": True}):
            with self.subTest(**options), self.assertRaises(ValueError):
                rollout(self.snapshot, 36999, "pi", **options)
        with self.assertRaises(ValueError):
            rollout(self.snapshot, 36999, lambda window: [np.nan, 0.], hours=1)
        with self.assertRaises(ValueError):
            evaluate([1, 1], {"pi": "pi"})
