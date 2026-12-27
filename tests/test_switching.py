import unittest
from itertools import product

import numpy as np

from switching.baselines import dmvw_mem, oracle
from switching.environment import SwitchingEnv, SWITCH_COST


class SwitchingTests(unittest.TestCase):
    def test_information_and_costs(self):
        stream = np.array([[1, 0, 0, 0]] * 4, dtype=bool)
        env = SwitchingEnv(lambda rng: (stream, 0))
        env.reset(seed=5)
        obs, reward, _, _, _ = env.step(2)
        self.assertAlmostEqual(reward, .99)
        self.assertAlmostEqual(obs[6], 1/3)
        self.assertEqual(obs[1], .5)
        _, reward, _, _, _ = env.step(6)
        self.assertAlmostEqual(reward, -.1)
        _, reward, _, _, info = env.step(6)
        self.assertFalse(info["changed"])
        self.assertEqual(reward, 0)
        self.assertTrue(env.step(0)[2])

    def test_monitoring_cost_only_affects_probe_reward(self):
        stream = np.ones((3, 4), dtype=bool)
        for cost in [0., .001, .01]:
            env = SwitchingEnv(lambda rng: (stream, 0), test_cost=cost)
            env.reset()
            self.assertAlmostEqual(env.step(3)[1], 1 - cost)
            self.assertAlmostEqual(env.step(0)[1], 1)
            self.assertAlmostEqual(env.step(7)[1], .9)

    def test_switch_cost_only_for_real_changes(self):
        for cost in [.1, .5, 1., 2.]:
            env = SwitchingEnv(lambda rng: (np.ones((4, 4)), 0), switch_cost=cost)
            env.reset()
            self.assertEqual(env.step(5)[1], 1)
            self.assertAlmostEqual(env.step(6)[1], 1 - cost)
            self.assertEqual(env.step(6)[1], 1)
            self.assertAlmostEqual(env.step(1)[1], .99)

    def test_hidden_outcomes(self):
        def replay(value):
            env = SwitchingEnv(lambda rng: (np.array([[value, 1, value, value]]), 0))
            env.reset()
            return env.step(2)[0]
        np.testing.assert_array_equal(replay(0), replay(1))

    def test_oracle(self):
        y = np.random.default_rng(42).integers(2, size=(5, 4))
        def utility(path):
            return y[np.arange(len(y)), path].sum() - SWITCH_COST * np.count_nonzero(np.diff([2, *path]))
        path, tests = oracle(y, 2)
        self.assertEqual(tests, 0)
        self.assertAlmostEqual(utility(path), max(utility(p) for p in product(range(4), repeat=5)))

    def test_burn_in(self):
        path, tests = dmvw_mem(np.eye(4, dtype=bool)[[1]*100], 0, 1)
        self.assertEqual(tests, 100)
        self.assertTrue((path == 0).all())
