"""Decision-time isolation, not just a plant-only restart."""
from copy import deepcopy
import unittest
import numpy as np

from V3 import FixedPI, make_env
from V3.stress34 import FlowReplay, Stress


class ForkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_env(episode_steps=60, labs=True)
        cls.obs, _ = cls.env.reset(seed=10023)
        cls.pi = FixedPI()
        for _ in range(4):
            cls.obs, *_ = cls.env.step(cls.pi.request(cls.obs["window"][-1], cls.env.command))
        cls.snap = cls.env.snapshot(cls.pi)

    def test_exact_continuation_matches_unforked_120_minutes(self):
        a, policy, obs = deepcopy((self.env, self.pi, self.obs))
        b, other, msg = self.snap.fork()
        for _ in range(24):
            da = policy.request(obs["window"][-1], a.command)
            db = other.request(msg["window"][-1], b.command)
            np.testing.assert_array_equal(da, db)
            obs, *va = a.step(da)
            msg, *vb = b.step(db)
            self.assertEqual(va[:3], vb[:3])
            for key in obs:
                np.testing.assert_array_equal(obs[key], msg[key])
        for k,v in a.audit(include_truth=True).items():
            np.testing.assert_array_equal(v, b.audit(include_truth=True)[k])
        self.assertEqual(a.material_balance(), b.material_balance())
        self.assertEqual(a._process.plant._links, b._process.plant._links)
        self.assertEqual(self.env._n, 4)

    def test_main_resampling_keeps_pending_assays_and_controller(self):
        a, pi, x = self.snap.fork("main", seed=1)
        b, pi2, y = self.snap.fork("main", seed=2)
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
        self.assertEqual(a._process._feed, b._process._feed)
        self.assertEqual(a._process.plant._links, b._process.plant._links)
        for k,v in a.audit(include_truth=True).items():
            np.testing.assert_array_equal(v,b.audit(include_truth=True)[k])
        da = pi.request(x["window"][-1], a.command)
        db = pi2.request(y["window"][-1], b.command)
        np.testing.assert_array_equal(da, db)
        # Cf sampled at warmup minute 240, released at 300 under either future.
        self.assertIsNotNone(a._process._lab._cf.pending)
        for _ in range(8):
            x, *_ = a.step([0,0])
            y, *_ = b.step([0,0])
        self.assertNotEqual(a._process._feed, b._process._feed)
        np.testing.assert_array_equal(x["lab"], y["lab"])
        self.assertEqual(x["lab"][4], 60.)

    def test_common_future_across_policies_and_zero_valve(self):
        for mode in ("main", "plan"):
            a, _, _ = self.snap.fork(mode, seed=45)
            b, _, _ = self.snap.fork(mode, seed=45)
            for _ in range(24):
                x, *_ = a.step_absolute((95.,0.))
                y, *_ = b.step_absolute((95.,40.))
                self.assertEqual(a._process._feed, b._process._feed)
                np.testing.assert_array_equal(x["window"][:,3:], y["window"][:,3:])
                np.testing.assert_array_equal(x["lab"], y["lab"])
                for name in ("_ph_rng", "_flow_rng"):
                    self.assertEqual(getattr(a._process,name).bit_generator.state,
                                     getattr(b._process,name).bit_generator.state)
            self.assertEqual(a.command[1], 0.)
            self.assertNotEqual(x["window"][-1,0], y["window"][-1,0])

    def test_longer_episode_does_not_change_prefix(self):
        long = make_env(episode_steps=3000, labs=True)
        msg, _ = long.reset(seed=10023)
        pi = FixedPI()
        for _ in range(4):
            msg, *_ = long.step(pi.request(msg["window"][-1], long.command))
        for k,v in self.env.audit(include_truth=True).items():
            np.testing.assert_array_equal(v, long.audit(include_truth=True)[k])
        self.assertEqual(set(msg), {"window","lab"})
        for key in msg:
            np.testing.assert_array_equal(msg[key], self.obs[key])

    def test_intervention_and_invalid_ops_do_not_rewrite_history(self):
        t = self.env._process.minute
        with self.assertRaises(ValueError):
            self.snap.fork("exact", seed=2)
        with self.assertRaises(ValueError):
            self.snap.fork("main")
        with self.assertRaises(ValueError):
            self.snap.fork(overlay=Stress("pump", t, 1))
        a, _, _ = self.snap.fork()
        b, _, _ = self.snap.fork(overlay=Stress("acid", t+10, 9, amplitude=10.))
        for _ in range(2):
            np.testing.assert_array_equal(a.step([0.,0.])[0]["window"],
                                          b.step([0.,0.])[0]["window"])
        self.assertAlmostEqual(b._process._feed.cf_true_gl-a._process._feed.cf_true_gl, 10.)
        self.assertEqual(a._process.feeds.ore.values,b._process.feeds.ore.values)
        self.assertEqual(t, self.env._process.minute)
        legacy = make_env(disturbances="legacy", episode_steps=1)
        legacy.reset()
        with self.assertRaises(ValueError):
            legacy.snapshot().fork("main",seed=1)

    def test_joint_replay_leaves_both_controls_free(self):
        with self.assertRaises(ValueError):
            make_env(overlay=FlowReplay(np.ones((240,5))), episode_steps=2)
        e = make_env(overlay=FlowReplay(np.tile([22,19,0,284,133], (251,1))), episode_steps=2)
        e.reset(seed=1)
        a,_,_ = e.snapshot().fork("main", seed=7)
        b,_,_ = e.snapshot().fork("main", seed=8)
        for cmd in ((3.,3.),(-3.,3.)):
            a.step(cmd)
            b.step([0,0])
            self.assertEqual(a._process._feed.m1_true_th,22)
            self.assertEqual(b._process._feed.fsup_true_m3h,284)
            self.assertNotEqual(a.command[1],b.command[1])

    def test_separate_sensitivity_tapes_do_not_move_the_main_inputs(self):
        from dataclasses import replace
        from V3.process import MinuteProcess
        from V3.config import Config
        ps = [MinuteProcess(Config(sensitivity=k)) for k in ("none", "temperature", "return")]
        for p in ps:
            p.reset(123)
        for _ in range(25):
            for p in ps:
                p.advance([96.,37.])
            x,t,r = [p._feed for p in ps]
            self.assertTrue(68 <= t.temp_true_c <= 72 and 0 <= r.f_unmeas_true_m3h <= 3.2)
            self.assertEqual(x, replace(t, temp_true_c=70.))
            self.assertEqual(x, replace(r, f_unmeas_true_m3h=0.))
        self.assertNotEqual(t.temp_true_c,70.)
        self.assertGreater(r.f_unmeas_true_m3h,0.)
        self.assertTrue(ps[2].plant.balance()["in"]["volume"] >
                        ps[0].plant.balance()["in"]["volume"])
