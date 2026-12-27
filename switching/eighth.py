"""Joint temperature and switch-penalty evaluation on original PPO checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .sixth import REPEATS, SEEDS, evaluate

ROOT = Path("results/eighth")
TRACES = Path("output/eighth")
POLICIES = ("switch_20",)
CONFIGS = {
    "ref": (1., 1.5),
    "A": (1., 2.5), "B": (1., 3.), "C": (1., 4.), "D": (1., 5.),
    "E": (.9, 1.), "F": (.9, 1.5), "G": (.9, 2.),
    "H": (.8, 1.), "I": (.8, 1.5), "L": (.8, 2.),
}


def parameters(value):
    return CONFIGS[value]


def runs(seed):
    for config in CONFIGS:
        for index in range(REPEATS):
            yield config, seed + 1000 * index


def filename(policy, seed, config, draw):
    return f"{policy}_{seed}_{config}_{draw}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    TRACES.mkdir(parents=True, exist_ok=True)
    jobs = [("switch_20", seed, "eighth", list(CONFIGS)[i::3]) for i in range(3) for seed in SEEDS]
    with ProcessPoolExecutor(args.workers) as executor:
        list(executor.map(evaluate, jobs))
