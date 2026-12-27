import numpy as np

from .environment import SWITCH_COST


def oracle(stream, initial):
    """Finite-horizon optimal path, with free foresight and charged switches."""
    values = np.zeros(4)
    decisions = np.empty(stream.shape, dtype=np.int8)
    penalty = SWITCH_COST * (1 - np.eye(4))
    arms = np.arange(4)
    for t in reversed(range(len(stream))):
        scores = stream[t] + values - penalty
        decisions[t] = scores.argmax(axis=1)
        values = scores[arms, decisions[t]]
    active = initial
    deployed = np.empty(len(stream), dtype=np.int8)
    for t, choices in enumerate(decisions):
        active = choices[active]
        deployed[t] = active
    return deployed, 0


def dmvw_mem(stream, initial, seed, memory=.25):
    """Ranking-only DMVW-Mem. A closed window changes service on the next row."""
    rng = np.random.default_rng(seed)
    alpha, beta = np.ones(4), np.ones(4)
    active = initial
    deployed = np.empty(len(stream), dtype=np.int8)
    length = 0
    for t, row in enumerate(stream):
        deployed[t] = active
        arm = rng.beta(alpha, beta).argmax()
        alpha[arm] += int(row[arm])
        beta[arm] += 1 - int(row[arm])
        length += 1
        if length < 100:
            continue
        draws = rng.beta(alpha, beta, size=(100, 4))
        winner = np.bincount(draws.argmax(1), minlength=4).argmax()
        remaining = draws.max(1) / draws[:, winner] - 1
        means = alpha / (alpha + beta)
        if np.percentile(remaining, 95) < .01 * means[winner]:
            active = means.argmax()
            alpha = np.maximum(1, np.floor(memory * alpha))
            beta = np.maximum(1, np.floor(memory * beta))
            length = 0
    return deployed, len(stream)
