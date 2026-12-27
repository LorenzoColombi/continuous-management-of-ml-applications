"""Causal statistics for explicit probes in two disjoint request windows."""
from collections import deque
from math import sqrt

import numpy as np

WIDTH = {"base": 0, "windows": 3, "delta": 4, "drift": 5}
SHORT, HISTORY = 100, 500


class ProbeWindows:
    def __init__(self, mode):
        self.width = WIDTH[mode]
        self.pending = deque()
        self.history = deque()
        self.counts = [[0, 0, 0, 0] for _ in range(4)]
        self.features = np.zeros((4, self.width), dtype=np.float32)
        for arm in range(4):
            self.refresh(arm)

    def refresh(self, arm):
        n, wins, m, past = self.counts[arm]
        p, q = (wins + 1)/(n + 2), (past + 1)/(m + 2)
        diff = p - q if n and m else 0.
        row = self.features[arm]
        row[0], row[1], row[2] = p, q, n / SHORT
        if self.width >= 4:
            row[3] = (1 + diff) / 2
        if self.width == 5:
            # Standardized difference of Beta posterior means, bounded to [0,1].
            sd = sqrt(p*(1-p)/(n+3) + q*(1-q)/(m+3))
            row[4] = abs(diff) / (sd + abs(diff))

    def advance(self, step, probe):
        if self.history and self.history[0][0] <= step - SHORT - HISTORY:
            _, arm, win = self.history.popleft()
            c = self.counts[arm]
            c[2] -= 1
            c[3] -= win
            self.refresh(arm)
        if self.pending and self.pending[0][0] <= step - SHORT:
            event = self.pending.popleft()
            self.history.append(event)
            _, arm, win = event
            c = self.counts[arm]
            c[0] -= 1
            c[1] -= win
            c[2] += 1
            c[3] += win
            self.refresh(arm)
        if probe is not None:
            arm, win = probe
            self.pending.append((step, arm, win))
            self.counts[arm][0] += 1
            self.counts[arm][1] += win
            self.refresh(arm)
