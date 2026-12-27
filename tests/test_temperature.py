import unittest

import numpy as np

from switching.environment import SwitchingEnv
from switching.sixth import runs
from switching.temperature_results import reconstruct, score_case


class TemperatureTests(unittest.TestCase):
    def test_paired_sampling(self):
        grid = list(runs(42))
        self.assertEqual(len(grid), 26)
        self.assertEqual([draw for t, draw in grid if t == 0], [None])
        for t in (1, .9, .8, .7, .5):
            self.assertEqual([draw for temp, draw in grid if t == temp],
                             [42, 1042, 2042, 3042, 4042])

    def test_replay_matches_environment(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, (800, 4))
        actions = rng.integers(0, 9, len(y), dtype=np.uint8)
        trace = reconstruct(actions, 2, y, np.ones(len(y)))
        env = SwitchingEnv(lambda rng: (y, 2))
        env.reset()
        total = count = 0
        for i, action in enumerate(actions):
            _, reward, _, _, info = env.step(action)
            self.assertEqual(info["active"], trace["active"][i])
            self.assertEqual(trace["feedback"][i], y[i, action-1] if info["tested"] else -1)
            total += reward
            count += info["changed"]
        result, _ = score_case(trace, y, 2, None, None, "C_shuffled")
        self.assertAlmostEqual(result["net"], total/len(y))
        self.assertEqual(result["changes"], count)

    def test_nonpositive_includes_ties(self):
        actions = np.array([7, 8, 8, 7, 0], dtype=np.uint8)
        y = np.zeros((5, 4), dtype=int)
        y[1, 2] = 1
        trace = reconstruct(actions, 2, y, np.ones(5))
        result, _ = score_case(trace, y, 2, None, None, "C_shuffled")
        self.assertEqual(result["changes"], 2)
        self.assertEqual(result["nonpositive_count"], 2)
        self.assertEqual(result["negative_count"], 1)
