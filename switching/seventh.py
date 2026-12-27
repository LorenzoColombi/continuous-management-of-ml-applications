"""Subtract a fixed logit penalty from effective switches only, at T=1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .sixth import POLICIES, REPEATS, SEEDS, evaluate

ROOT = Path("results/seventh")
TRACES = Path("output/seventh")
PENALTIES = (0., .25, .5, 1., 1.5, 2.)


def parameters(value):
    return 1., value


def runs(seed):
    for penalty in PENALTIES:
        for index in range(REPEATS):
            yield penalty, seed + 1000 * index


def filename(policy, seed, penalty, draw):
    return f"{policy}_{seed}_L{round(penalty*100):03d}_{draw}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    TRACES.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as executor:
        list(executor.map(evaluate, [(v, s, "seventh") for v in POLICIES for s in SEEDS]))
