import unittest

import numpy as np

from switching.eighth import CONFIGS, SEEDS, filename, runs
from switching.inference import adjusted_logits
from switching.temperature_results import criteria


class JointSweepTests(unittest.TestCase):
    def test_grid(self):
        names = {filename("switch_20", s, c, draw) for s in SEEDS for c, draw in runs(s)}
        self.assertEqual(len(names), 165)
        self.assertEqual(len(set(CONFIGS.values())), 11)

    def test_penalty_before_temperature(self):
        obs = np.zeros((4, 21))
        obs[:, :20:5] = np.eye(4)
        logits = np.arange(36).reshape(4, 9) / 10
        for t, penalty in CONFIGS.values():
            expected = logits.copy()
            for active in range(4):
                for candidate in range(4):
                    if candidate != active:
                        expected[active, 5 + candidate] -= penalty
            np.testing.assert_allclose(adjusted_logits(logits, obs, t, penalty), expected / t)

    def test_exact_thresholds(self):
        result = dict(fairness=.67, test_rate=.30, switches_per_1000=2., net=.668,
                      long=dict(missed=1, reached=99))
        self.assertEqual(criteria(result, .668)["passed"], 1)
        result.update(test_rate=.299999, switches_per_1000=1.999999, net=.668001,
                      long=dict(missed=1, reached=100))
        self.assertTrue(criteria(result, .668)["all_pass"])
        result["long"] = dict(missed=0, reached=0)
        self.assertFalse(criteria(result, .668)["all_pass"])
