import unittest
import numpy as np
from switching.environment import SwitchingEnv


class AblationTests(unittest.TestCase):
    def env(self, mode):
        env = SwitchingEnv(lambda rng: (np.array([[1, 0, 1, 0]] * 4), 0),
                           test_cost=.01, switch_cost=2, mode=mode)
        return env, env.reset()[0]

    def test_accuracy_reward_tracks_deployed_model(self):
        row = np.array([[1, 0, 0, 0, 0, 1, 0, 0]])
        env = SwitchingEnv(lambda rng: (row, 0), accuracy_weight=.5)
        env.reset()
        obs, reward, _, _, _ = env.step(2)
        self.assertAlmostEqual(reward, .49)
        self.assertLess(obs[6], .5)
        env.reset()
        _, reward, _, _, _ = env.step(6)
        self.assertAlmostEqual(reward, .4)

    def test_removed_uncertainty(self):
        base, a = self.env("baseline")
        ablation, b = self.env("no_uncertainty")
        np.testing.assert_array_equal(b, np.delete(a, [2, 7, 12, 17]))
        for action in (2, 0, 7, 3):
            x, r, _, _, _ = base.step(action)
            y, s, _, _, _ = ablation.step(action)
            np.testing.assert_array_equal(y, np.delete(x, [2, 7, 12, 17]))
            self.assertEqual(r, s)

    def test_active_monitoring_and_deduplication(self):
        env, _ = self.env("monitor_active")
        obs, reward, _, _, info = env.step(1)
        self.assertEqual(info["test_count"], 1)
        self.assertAlmostEqual(reward, .99)
        self.assertAlmostEqual(obs[1], 2/3)
        obs, reward, _, _, info = env.step(2)
        self.assertEqual(info["test_count"], 2)
        self.assertAlmostEqual(reward, .98)
        self.assertLess(obs[6], .5)
        obs, reward, _, _, info = env.step(6)
        self.assertEqual(info["active"], 1)
        self.assertEqual(info["test_count"], 1)
        self.assertAlmostEqual(reward, -2.01)


if __name__ == "__main__":
    unittest.main()
