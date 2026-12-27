from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from V3.offline.baseline import (
    HIST, Net, action, features, forward, load_actor, pack, save_actor, train,
)
from V3.tests.test_offline_reader import sample


class BaselineTests(unittest.TestCase):
    def test_pack_keeps_labels_and_episode_boundaries(self):
        data = sample(2)
        main = pack(data)
        self.assertEqual(main.shape, (2880, 111))
        self.assertEqual(main.dtype, np.float32)
        for i in range(2):
            row = data["rows"][i]
            t = main[1440*i:1440*(i+1)]
            np.testing.assert_array_equal(t[0, :54], features(row[:24]))
            np.testing.assert_array_equal(t[-1, 54:108], features(row[-24:]))
            np.testing.assert_array_equal(t[:, -3:-1], data["proxy_delta"][i].astype("f"))
            np.testing.assert_array_equal(t[:, -1], data["reward"][i])
        for h in HIST:
            x = pack(data, h)
            self.assertEqual(x.shape, (2832, 147))
            np.testing.assert_array_equal(x[0, :72], features(data["rows"][0, :48], h))
            np.testing.assert_array_equal(x[:1416, -3:], main[24:1440, -3:])
            np.testing.assert_array_equal(x[1416:, -3:], main[1464:, -3:])
        data["terminated"][0, 4] = True
        with self.assertRaises(ValueError):
            pack(data)

    def test_feature_history_and_no_future(self):
        rng = np.random.default_rng(123)
        w = rng.normal(size=(48, 8))
        for h in HIST:
            np.testing.assert_array_equal(features(w, h), features(w[-(h//5):], h))
        self.assertEqual(features(w).shape, (54,))
        self.assertEqual(features(w, 120).shape, (72,))
        np.testing.assert_array_equal(features(w, 60)[45:], np.zeros(27))
        with self.assertRaises(ValueError):
            features(w[:12])
        data = sample(1)
        before = pack(data)
        data["rows"][0, 24:, 0] = 3.7
        data["reward"][0, 0] = -3.
        after = pack(data)
        np.testing.assert_array_equal(before[0, :54], after[0, :54])
        self.assertFalse(np.array_equal(before[0, 54:], after[0, 54:]))

    def test_paired_training_and_actor_roundtrip(self):
        data = sample(1)
        for h in (None, 60):
            x = pack(data, h)
            a, b, log = train(x, 11, steps=8)
            other, omitted, _ = train(x, 11, steps=8, also_bc=False)
            self.assertEqual(omitted, [])
            self.assertEqual(log[-1]["step"], 8)
            for p, q in zip(a, other):
                np.testing.assert_array_equal(p, q)
            self.assertTrue(any(not np.array_equal(p, q) for p, q in zip(a, b)))
            with TemporaryDirectory(dir=".") as root:
                path = Path(root) / "actor.npz"
                save_actor(path, a)
                w = load_actor(path)
            obs = data["rows"][0, :24]
            np.testing.assert_array_equal(action(a, obs, h), action(w, obs, h))
            with self.assertRaises(ValueError):
                action(w, obs, 120 if h is None else None)
            w[-1][:] = [1.e3, -1.e3]
            np.testing.assert_array_equal(action(w, obs, h), [9., -9.])
        with self.assertRaises(ValueError):
            train(x, 11, steps=0)

    def test_backprop_against_finite_differences(self):
        rng = np.random.default_rng(11039)
        net = Net(rng, 54, 2)
        x = rng.normal(size=(12, 54)).astype("f")
        y = rng.normal(size=(12, 2)).astype("f")
        pred, cache = net(x)
        net.learn(cache, (pred - y) / len(x), 0.)
        weights = [w.astype("d") for w in net.w]
        for w, grad in zip(weights, net.grad):
            for j in np.argsort(abs(grad).ravel())[-5:]:
                saved = w.flat[j]
                loss = []
                for sign in (1, -1):
                    w.flat[j] = saved + sign * 1e-6
                    residual = forward(weights, x, False) - y
                    loss.append(np.square(residual).sum() / (2 * len(x)))
                w.flat[j] = saved
                self.assertAlmostEqual((loss[0] - loss[1]) / 2e-6, grad.flat[j], delta=1e-4)


if __name__ == "__main__":
    unittest.main()
