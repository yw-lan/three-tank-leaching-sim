import unittest
from unittest.mock import patch

import numpy as np

from V3.offline.coverage import _counts, _features, _labels, _sample, coverage


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.tile([3.25, 96., 37., 22.5, 18.5, 0., 285., 135.], (25, 1))

    def test_measured_labels_and_total_tolerance(self):
        moves = np.array([[2, -2.5], [-2, 2], [1, 1], [-1, -1],
                          [0, 0], [1, -2], [.8, .8], [-.8, .8]])
        np.testing.assert_array_equal(_labels(moves, 1.), [0, 1, 2, 3, -1, -1, -1, -1])
        np.testing.assert_array_equal(_labels(moves, .75), [0, 1, 2, 3, -1, -1, 2, 1])

    def test_causal_matching_and_fixed_queries(self):
        initial = _features(self.rows)
        self.rows[-1] += [1., .8, -.8, 5, 10, 0, 0, 0]
        np.testing.assert_array_equal(initial, _features(self.rows))
        query = _sample([self.rows], query=True, threshold=.75)
        self.assertFalse(query[3][0])  # Filter uses 1 even when training uses .75.
        self.assertTrue(query[4][0])   # The center condition is pre-action.
        self.assertEqual(_sample([self.rows], threshold=.75)[1][0], 0)

    def test_nested_tolerances_and_duplicate_training_sources(self):
        q = _features(self.rows)
        x = np.repeat(q, 5, axis=0)
        x[-1, 21] += .11  # Only W60 rules this row out.
        source = np.array([0, 0, 1, 1, 1])
        labels = np.array([0, 0, 2, 3, 1])
        c = _counts((x, labels, source), q, [1, 2])
        np.testing.assert_array_equal(c[0, 0, 0], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(c[1, 1, 0], [1, 1, 1, 1, 1])
        np.testing.assert_array_equal(c[1, 2, 0], [1, 0, 1, 1, 1])

    @patch("V3.offline.coverage.load_split")
    def test_paired_rates_and_overlap_rejection(self, load):
        test = self.rows[None].copy()
        test[0, -1, 1:3] += [2, -2]
        mix = np.repeat(test, 16, axis=0)
        mix[:, :, 0] += .001 * np.arange(1, 17)[:, None]
        mix[1, -1, 1:3] += [-4, 4]
        mix[2, -1, 1:3] += [0, 4]
        rec = mix.copy()
        rec[2, -1] = rec[2, -2]
        load.side_effect = lambda _, split="train", regular=False: {
            "rows": test if split == "test" else rec if regular else mix
        }
        rows = coverage("ignored")
        for query in ("swap", "clock_center"):
            selected = {r["metric"]: r for r in rows
                        if r["query"] == query and r["window"] == "W60" and r["min_seeds"] == 1}
            self.assertEqual(selected["three"]["rec"], 0)
            self.assertEqual(selected["three"]["mix"], 1)
            self.assertEqual(selected["three"]["ci_lo"], 1)
            self.assertEqual(selected["four"]["mix"], 0)
        with self.assertRaises(ValueError):
            coverage("ignored", sizes=[32])
        test[0] = mix[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            coverage("ignored")
