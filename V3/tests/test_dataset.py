import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from V3.dataset import build_transitions, proxy_report, save_tables


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.x = np.tile([3.25, 95.9, 37.1, 22.5, 18.5, 0, 285, 135], (26, 1))
        self.x[24:, 1:3] = [98.8, 34.2]
        self.u = np.array([[99, 34], [99, 34]])
        self.u0 = [96, 37]

    def test_exact_timing_and_label_separation(self):
        tables = build_transitions(self.x, commands=self.u, initial_command=self.u0,
                                   times_min=np.arange(485, 615, 5))
        np.testing.assert_array_equal(tables["time_min"], [600, 605])
        np.testing.assert_array_equal(tables["command_delta"], [[3, -3], [0, 0]])
        np.testing.assert_allclose(tables["proxy_delta"], [[2.9, -2.9], [0, 0]])
        np.testing.assert_array_equal(tables["window"][0], self.x[:24])
        np.testing.assert_array_equal(tables["next_window"][1], self.x[2:])
        np.testing.assert_array_equal(tables["truncated"], [False, True])
        self.x[24:, 0] = 3.6
        other = build_transitions(self.x)
        np.testing.assert_array_equal(other["window"][0], tables["window"][0])
        self.assertLess(other["reward"][0], tables["reward"][0])
        tables["next_window"][:] = -1
        self.assertTrue((tables["window"] >= 0).all())

    def test_minute_reward_and_tail_sensitivity(self):
        minutes = np.repeat(self.x[24:], 5, axis=0)
        minutes[:2, 0] = [2.9, 3.6]
        minutes[:5, 1] += [-2, -2, 0, 2, 2]
        t = build_transitions(self.x, minute_rows=minutes, commands=self.u)
        self.assertLess(t["reward"][0], 0)
        self.assertEqual(build_transitions(self.x, minute_rows=minutes,
                                           mean_only=True)["reward"][0], 0)
        np.testing.assert_allclose(t["tail_proxy_delta"][1], [-2, 0])
        np.testing.assert_array_equal(t["tail_valid"], [False, True])
        np.testing.assert_array_equal(t["command_valid"], [False, True])
        result = proxy_report(t)
        self.assertEqual(result["five_minute"]["n"], 1)
        self.assertIsNone(result["five_minute"]["fa2"]["clear_agreement"])
        self.assertEqual(result["last_two_minutes"]["fa1"]["quiet_false_alarm"], 1)
        json.dumps(result, allow_nan=False)

    def test_paired_estimates_and_field_only(self):
        t = build_transitions(self.x, commands=self.u, initial_command=self.u0)
        r = proxy_report(t)["five_minute"]
        self.assertEqual((r["swap_n"], r["swap_error"]), (1, 0))
        self.assertEqual(r["fa1"]["clear_agreement"], 1)
        self.assertAlmostEqual(r["fa2"]["bias_m3h"], 0.05)
        self.assertEqual(r["fa2"]["quiet_false_alarm"], 0)
        field = build_transitions(self.x)
        self.assertFalse(proxy_report(field)["has_commands"])
        self.assertNotIn("command_delta", field)

    def test_swap_roundoff_is_not_a_small_move(self):
        d = np.array([[3., -2.9999999999999964], [-3., 2.9999999]])
        r = proxy_report(dict(command_valid=np.ones(2, bool), command_delta=d,
                              proxy_delta=d))["five_minute"]
        self.assertEqual(r["swap_n"], 1)
        self.assertEqual(r["fa2"]["clear_n"], 1)
        self.assertEqual(r["fa2"]["small_n"], 1)

    def test_npz_exports_are_isolated(self):
        with TemporaryDirectory(dir=".") as name:
            path = Path(name)
            t = build_transitions(self.x, commands=self.u, initial_command=self.u0)
            t["privileged_ph"] = t["reward"]
            save_tables(path, t)
            with np.load(path / "field.npz", allow_pickle=False) as f, \
                    np.load(path / "simulation.npz", allow_pickle=False) as s:
                np.testing.assert_array_equal(f["action"], t["proxy_delta"])
                np.testing.assert_array_equal(s["action"], t["command_delta"])
                self.assertEqual(f["action_kind"].item(), "measured_delta")
                self.assertEqual(s["action_kind"].item(), "issued_delta")
                self.assertNotIn("command_delta", f)
                self.assertNotIn("proxy_delta", s)
                for table in (s, f):
                    self.assertNotIn("privileged_ph", table)
            field = build_transitions(self.x)
            with self.assertRaises(FileExistsError):
                save_tables(path, field)
            save_tables(path / "real", field)
            self.assertFalse((path / "real" / "simulation.npz").exists())

    def test_bad_or_discontinuous_rows(self):
        for params in (dict(history_steps=0), dict(history_steps=26),
                       dict(commands=self.u[:1]), dict(initial_command=self.u0),
                       dict(times_min=np.arange(26)), dict(minute_rows=np.zeros((10, 8)))):
            with self.subTest(params=list(params)), self.assertRaises(ValueError):
                build_transitions(self.x, **params)
        self.x[22, 0] = np.nan
        with self.assertRaises(ValueError):
            build_transitions(self.x)
