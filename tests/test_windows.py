import unittest

import numpy as np

from switching.environment import SwitchingEnv
from switching.windows import WIDTH


class WindowTests(unittest.TestCase):
    def test_exact_windows_and_reset(self):
        y = np.zeros((602, 4), dtype=bool)
        y[0, 0] = True
        env = SwitchingEnv(lambda rng: (y, 0), observation="drift")
        initial = env.reset()[0]
        for t in range(1, 602):
            obs = env.step(1 if t in (1, 101) else 0)[0]
            self.assertTrue(env.observation_space.contains(obs))
            if t == 100:
                np.testing.assert_allclose(obs[21:26], [2/3, .5, .01, .5, 0])
            if t == 101:
                np.testing.assert_allclose(obs[21:25], [1/3, 2/3, .01, 1/3])
                self.assertGreater(obs[25], 0)
            if t == 600:
                np.testing.assert_allclose(obs[21:26], [.5, .5, 0, .5, 0])
        np.testing.assert_allclose(obs[21:26], [.5, 1/3, 0, .5, 0])
        np.testing.assert_array_equal(env.reset()[0], initial)

    def test_causal_and_unchanged_base(self):
        rng = np.random.default_rng(42)
        actions = rng.integers(0, 9, 800)
        y = rng.integers(0, 2, (800, 4))
        hidden = 1 - y
        probes = np.flatnonzero((actions > 0) & (actions <= 4))
        hidden[probes, actions[probes]-1] = y[probes, actions[probes]-1]
        envs = [SwitchingEnv(lambda rng, data=data: (data, 2), observation=mode)
                for mode in WIDTH for data in (y, hidden)]
        for env in envs:
            env.reset()
        for action in actions:
            results = [env.step(action) for env in envs]
            for i, width in enumerate(WIDTH.values()):
                obs, *rest = results[2*i]
                self.assertEqual(len(obs), 21+4*width)
                self.assertEqual(rest, list(results[0][1:]))
                np.testing.assert_array_equal(obs[:21], results[0][0])
                np.testing.assert_array_equal(obs, results[2*i+1][0])
