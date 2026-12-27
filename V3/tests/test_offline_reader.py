from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from V3.offline.reader import (
    H, N, SHAPE, from_total_split, load, load_split, paired_regular, summary,
    to_total_split, transitions,
)


def sample(count):
    """Measured-only fixture. Include a within-block excursion at the setpoint."""
    rows = np.tile([3.25, 96., 37., 23., 17., 1., 285., 135.], (count, H + N, 1))
    rows[..., 1] += np.arange(H + N) * 0.01
    rows[..., 3] += np.arange(count)[:, None]
    minute = np.repeat(rows[:, H:], 5, axis=1)
    minute[:, :2, 0] = [2.75, 3.75]
    rewards = np.zeros((count, N))
    rewards[:, 0] = -1.0
    delta = np.diff(rows[:, H - 1:, 1:3], axis=1)
    tail = delta.copy()
    tail[:, 0] = 0
    flag = np.tile(np.arange(N), (count, 1))
    return dict(rows=rows, minute=minute, proxy_delta=delta, tail_proxy_delta=tail,
                tail_valid=flag > 0, reward=rewards, terminated=flag < 0,
                truncated=flag == N - 1)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = sample(2)
        np.savez(self.root / "train.npz", **self.data)
        (self.root / "SMOKE").touch()

    def test_history_windows_and_labels(self):
        d = load_split(self.root)
        self.assertEqual(set(d), set(SHAPE))
        self.assertFalse(any(a.flags.writeable for a in d.values()))
        self.assertIn("2,880", summary(d))
        for minutes in (5, 60, 120, 180, 240):
            h = minutes // 5
            start = max(0, h - H)
            tab = transitions(d, 1, minutes)
            self.assertEqual(tab["window"].shape, (N - start, h, 8))
            np.testing.assert_array_equal(tab["time_min"], np.arange(start, N) * 5)
            for i in (0, N - start - 1):
                end = H + start + i
                np.testing.assert_array_equal(tab["window"][i], d["rows"][1, end-h:end])
                np.testing.assert_array_equal(tab["next_window"][i], d["rows"][1, end-h+1:end+1])
                for k in set(d) - {"rows", "minute"}:
                    np.testing.assert_array_equal(tab[k][i], d[k][1, i + start])
        for minutes in (False, 0, -5, 17, 120.0, 5 * (H + N)):
            with self.assertRaises(ValueError):
                transitions(d, 0, minutes)
        with self.assertRaises(IndexError):
            transitions(d, -1)

    def test_matched_replacement_and_alignment(self):
        (self.root / "pair_index.txt").write_text("1\n")
        other = {k: a[1:].copy() for k, a in self.data.items()}
        other["rows"][:, H:, 2] -= 2
        other["minute"][:, :, 2] -= 2
        other["proxy_delta"][:, 0, 1] -= 2
        np.savez(self.root / "replacements.npz", **other)
        routine = paired_regular(self.root)
        mixed = load_split(self.root)
        for k in SHAPE:
            np.testing.assert_array_equal(routine[k][0], mixed[k][0])
            np.testing.assert_array_equal(routine[k][1], other[k][0])
        self.assertEqual(routine["proxy_delta"][1, 0, 1], -2)
        self.assertEqual(mixed["proxy_delta"][1, 0, 1], 0)
        other["minute"][:, :, 3] += 1
        other["rows"][:, H:, 3] += 1
        np.savez(self.root / "replacements.npz", **other)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            paired_regular(self.root)
        (self.root / "pair_index.txt").write_text("-1\n")
        with self.assertRaisesRegex(ValueError, "pair_index"):
            paired_regular(self.root)

    def test_invalid_metadata_and_data(self):
        for opts in (dict(split="other"), dict(split="test", regular=True),
                     dict(n=16), dict(n=True), dict(split="valid", n=2)):
            with self.assertRaises(ValueError):
                load_split(self.root, **opts)
        (self.root / "SMOKE").unlink()
        with self.assertRaises(ValueError):
            load_split(self.root)
        path = self.root / "broken.npz"
        for change in (dict(truth=self.data["reward"]), dict(rows=np.zeros(1)),
                       dict(reward=np.zeros((2, N))), dict(proxy_delta=np.zeros((2, N, 2))),
                       dict(terminated=self.data["truncated"]), dict(minute=self.data["minute"] + 1)):
            np.savez(path, **{**self.data, **change})
            with self.assertRaises(ValueError):
                load(path)

    def test_nested_prefix_and_action_coordinates(self):
        (self.root / "SMOKE").unlink()
        table = sample(32)
        np.savez_compressed(self.root / "train.npz", **table)
        prefix = load_split(self.root, n=16)
        for k in SHAPE:
            np.testing.assert_array_equal(prefix[k], table[k][:16])
        with self.assertRaises(ValueError):
            load_split(self.root, n=48)
        a = np.array([[1.5, 1.5], [2., -2.]])
        np.testing.assert_allclose(to_total_split(a), [[3., -.66], [0., 2.]])
        np.testing.assert_allclose(from_total_split(to_total_split(a)), a)
        for bad in (1, [1], [np.nan, 3.], [0., 1., 2.]):
            with self.assertRaises(ValueError):
                to_total_split(bad)


if __name__ == "__main__":
    unittest.main()
