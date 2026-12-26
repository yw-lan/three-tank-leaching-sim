"""Check the first 24 decisions against fingerprints of the original V2.8 logs."""
import copy
import hashlib
import unittest

import numpy as np

from behavior_policies import MODES, make_policy
from envs import make_env

# D10, seed 10023. SHA-256 over C-order observations, commands, rewards,
# terminated and truncated. The two histories include 20 pre-run rows.
EXPECTED = {
    "regular": "2b8c6c75b8607fb260eae56174815e1dfba4eb638a138bb7972d81df6b285088",
    "explore": "8dd6a1a1db4a841f88ccc087a32abc21f7c9cee9592082df3c6de38c0dc546eb",
    "focus": "ce385c4395616d235260d7d75d143f68ec8fcd8be71c1de52b303ed05a9fd1df",
}


class PolicyTests(unittest.TestCase):
    def test_bad_inputs_do_not_advance_policy(self):
        with self.assertRaises(ValueError):
            make_policy("unknown")
        for name in MODES:
            agent = make_policy(name, seed=7)
            for window in (np.zeros((19, 8)), np.full((20, 8), np.nan)):
                with self.assertRaises(ValueError):
                    agent.act({"window": window, "prev_commands": np.zeros((20, 2))})
            self.assertEqual(agent.steps, 0)

    def test_reference_and_restart(self):
        env = make_env()
        initial, _ = env.reset(seed=10023)
        self.assertEqual(set(MODES), set(EXPECTED))
        for name in MODES:
            with self.subTest(mode=name):
                sim = copy.deepcopy(env)
                agent = make_policy(name, seed=10023)
                obs = copy.deepcopy(initial)
                x = list(obs["window"])
                u = list(obs["prev_commands"])
                rewards, done, cuts = [], [], []
                history = []
                for _ in range(24):
                    obs_for_policy = {k: obs[k] for k in ("window", "prev_commands")}
                    cmd = agent.act(obs_for_policy)
                    history.append((obs_for_policy, cmd.copy()))
                    self.assertEqual(cmd.shape, (2,))
                    self.assertLessEqual(np.abs(cmd - u[-1]).max(), 12.00002)
                    obs, reward, term, cut, info = sim.step(cmd)
                    x.append(obs["window"][-1])
                    u.append(info["fa2d_cmd_m3h"])
                    rewards.append(reward)
                    done.append(term)
                    cuts.append(cut)
                digest = hashlib.sha256()
                for values, dtype in ((x, "<f4"), (u, "<f4"), (rewards, "<f4"),
                                      (done, "?"), (cuts, "?")):
                    digest.update(np.asarray(values, dtype=dtype).tobytes())
                self.assertEqual(digest.hexdigest(), EXPECTED[name])
                self.assertEqual(agent.steps, 24)
                agent.reset()
                self.assertEqual(agent.steps, 0)
                for state, action in history:
                    np.testing.assert_array_equal(agent.act(state), action)


if __name__ == "__main__":
    unittest.main()
