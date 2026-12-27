import unittest

import numpy as np

from switching.inference import penalize_switches
from switching.seventh import PENALTIES, runs, filename


class SwitchPenaltyTests(unittest.TestCase):
    def test_selective_odds(self):
        for size in (21, 41):
            obs = np.zeros((4, size), dtype=np.float32)
            obs[:, :20:5] = np.eye(4)
            logits = np.linspace(-1., 1., 36).reshape(4, 9)
            original = logits.copy()
            for penalty in PENALTIES:
                adjusted = penalize_switches(logits, obs, penalty)
                for active in range(4):
                    for action in range(9):
                        change = action >= 5 and action != 5 + active
                        expected = original[active, action] - (penalty if change else 0)
                        self.assertEqual(adjusted[active, action], expected)
                np.testing.assert_array_equal(logits, original)

    def test_grid(self):
        grid = list(runs(42))
        self.assertEqual(len(set(filename("drift", 42, p, d) for p, d in grid)), 30)
        for penalty in PENALTIES:
            self.assertEqual([d for p, d in grid if p == penalty], [42, 1042, 2042, 3042, 4042])
