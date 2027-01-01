"""One decision per request. Only explicit probes update the observation."""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

TEST_COST = 0.01
SWITCH_COST = 0.1


class SwitchingEnv(gym.Env):
    def __init__(self, source, decay=0.995, test_cost=TEST_COST, switch_cost=SWITCH_COST, mode="baseline", accuracy_weight=0.):
        super().__init__()
        if mode not in ("baseline", "no_uncertainty", "monitor_active"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.accuracy_weight = accuracy_weight
        self.source = source
        self.decay = decay
        self.test_cost = test_cost
        self.switch_cost = switch_cost
        self.action_space = spaces.Discrete(9)
        self.observation_space = spaces.Box(0, 1, shape=(17 if mode == "no_uncertainty" else 21,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.stream, self.active = self.source(self.np_random)
        self.step_id = 0
        self.alpha = np.ones(4)
        self.beta = np.ones(4)
        self.last_test = np.full(4, -1000)
        self.last_switch = 0
        self.recent = [deque(maxlen=20) for _ in range(4)]
        self.rates = np.full(4, .5)
        return self.observe(), {}

    def observe(self):
        obs = np.empty(21, dtype=np.float32)
        features = obs[:20].reshape(4, 5)
        features[:, 0] = 0
        features[self.active, 0] = 1
        total = self.alpha + self.beta
        mean = self.alpha / total
        features[:, 1] = mean
        features[:, 2] = np.sqrt(mean * (1 - mean) / (total + 1))
        features[:, 3] = np.minimum(self.step_id - self.last_test, 1000) / 1000
        features[:, 4] = self.rates
        obs[20] = min(self.step_id - self.last_switch, 1000) / 1000
        return np.delete(obs, [2, 7, 12, 17]) if self.mode == "no_uncertainty" else obs

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(action)
        row = self.stream[self.step_id]
        self.step_id += 1
        self.alpha = 1 + self.decay * (self.alpha - 1)
        self.beta = 1 + self.decay * (self.beta - 1)
        tested = 1 <= action <= 4
        changed = action >= 5 and action - 5 != self.active
        explicit_arm = action - 1 if tested else None
        if changed:
            self.active = action - 5
            self.last_switch = self.step_id
        arms = set()
        if explicit_arm is not None:
            arms.add(explicit_arm)
        if self.mode == "monitor_active":
            arms.add(self.active)
        for arm in arms:
            success = int(row[arm])
            self.alpha[arm] += success
            self.beta[arm] += 1 - success
            self.last_test[arm] = self.step_id
            self.recent[arm].append(success)
            self.rates[arm] = sum(self.recent[arm]) / len(self.recent[arm])
        test_count = len(arms)
        utility = float(row[self.active])
        if self.accuracy_weight:
            utility = (1 - self.accuracy_weight) * utility + self.accuracy_weight * float(row[4 + self.active])
        reward = utility - self.test_cost * test_count - self.switch_cost * changed
        info = dict(active=self.active, tested=bool(test_count), test_count=test_count,
                    explicit_test=bool(tested), changed=bool(changed))
        return self.observe(), float(reward), self.step_id == len(self.stream), False, info
