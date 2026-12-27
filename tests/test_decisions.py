import unittest

import numpy as np

from switching.decisions import events


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.trace = np.zeros(300, dtype=[("action", "u1"), ("active", "u1"),
                                          ("feedback", "i1"), ("probabilities", "f4", (9,))])
        self.trace["feedback"] = -1
        self.facility = np.repeat([0, 1, 0], 100)
        self.outcomes = np.zeros((300, 4), dtype=bool)
        self.outcomes[:, 1] = True

    def analyze(self, name="C_short"):
        return events(self.trace, self.facility, [0, 1], self.outcomes, 0, name)

    def test_timing(self):
        self.trace["feedback"][[99, 108, 190]] = 1
        self.trace["action"][[99, 108, 190]] = 2
        self.trace["active"][110:200] = 1
        changes, shifts = self.analyze()
        self.assertEqual([x["delay"] for x in shifts], [10, 0])
        self.assertEqual([x["gain"] for x in changes], [90, -100])
        self.assertEqual([x["tests_since_switch"] for x in changes], [2, 1])
        self.assertEqual(changes[0]["candidate_last20"], 2)
        self.assertEqual(changes[1]["candidate_last20"], 0)

    def test_brief_visits_do_not_count_as_sustained(self):
        self.trace["active"][100:149] = 1
        self.trace["active"][150:200] = 1
        _, shifts = self.analyze()
        self.assertEqual(shifts[0]["delay"], 0)
        self.assertEqual(shifts[0]["sustained"], 50)

    def test_missed_and_already_active(self):
        changes, shifts = self.analyze()
        self.assertFalse(changes)
        self.assertIsNone(shifts[0]["delay"])
        self.assertTrue(shifts[1]["already"])
        self.assertFalse(self.analyze("C_shuffled")[1])
        self.assertFalse(self.analyze("C_gradual")[1])
