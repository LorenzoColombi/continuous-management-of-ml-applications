"""Inference-only temperature sweep with paired action seeds and archived C streams."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .fourth import SEEDS, locations

ROOT = Path("results/sixth")
TRACES = Path("output/sixth")
POLICIES = ("switch_20", "drift")
TEMPERATURES = (1., .9, .8, .7, .5, 0.)
REPEATS = 5


def parameters(value):
    return value, 0.


def runs(seed):
    for temperature in TEMPERATURES:
        for index in range(REPEATS if temperature else 1):
            yield temperature, seed + 1000 * index if temperature else None


def filename(policy, seed, temperature, draw):
    return f"{policy}_{seed}_T{int(temperature*10):02d}_{draw}"


def evaluate(job):
    import torch
    from stable_baselines3 import PPO
    from .evaluate import evaluate_ppo
    policy, seed = job[:2]
    campaign = job[2] if len(job) > 2 else "sixth"
    if campaign == "eighth":
        from . import eighth as grid
    elif campaign == "seventh":
        from . import seventh as grid
    else:
        from . import sixth as grid
    torch.set_num_threads(1)
    model = PPO.load(f"output/ppo/{policy}/seed_{seed}", device="cpu")
    if (model.seed, model.num_timesteps, model.gamma, model.training_test_cost,
        model.training_switch_cost, getattr(model, "observation_mode", "base")) != (
            seed, 2_007_040, .99, .01, 2., "base" if policy == "switch_20" else "drift"):
        raise ValueError("Incompatible checkpoint")
    root, traces = locations(policy)
    prior = json.loads((root / f"{policy}_{seed}.json").read_text())
    indices = [i for i, key in enumerate(prior["cases"]) if key["scenario"].startswith("C_")]
    initial = prior["initial_model_zero_based"]["C"]
    with np.load(traces / f"{policy}_{seed}.npz") as archive:
        cases = [(archive[f"outcomes_{i}"], initial) for i in indices]
        for value, draw in grid.runs(seed):
            if campaign == "eighth" and value not in job[3]:
                continue
            temperature, penalty = grid.parameters(value)
            path = grid.TRACES / (grid.filename(policy, seed, value, draw) + ".npz")
            if path.exists():
                continue
            if temperature:
                torch.manual_seed(draw)
                batch = []
                evaluate_ppo(model, cases, stochastic=True, traces=batch, temperature=temperature,
                             switch_penalty=penalty)
                if campaign == "seventh" and not penalty:
                    with np.load(TRACES / (filename(policy, seed, 1., draw) + ".npz")) as previous:
                        for i, trace in zip(indices, batch):
                            np.testing.assert_array_equal(trace["action"], previous[f"action_{i}"])
                if campaign == "eighth" and value == "ref":
                    from . import seventh
                    old = seventh.TRACES / (seventh.filename(policy, seed, penalty, draw) + ".npz")
                    with np.load(old) as previous:
                        for i, trace in zip(indices, batch):
                            np.testing.assert_array_equal(trace["action"], previous[f"action_{i}"])
                if temperature == 1 and not penalty and draw == seed:
                    for i, trace in zip(indices, batch):
                        np.testing.assert_array_equal(trace["action"], archive[f"stochastic_{i}"]["action"])
            else:
                # The exact greedy paths were already recorded on these checkpoints.
                batch = [archive[f"deterministic_{i}"] for i in indices]
            packed = {}
            for i, trace in zip(indices, batch):
                packed[f"action_{i}"] = trace["action"]
                if temperature:
                    packed[f"p_{i}"] = trace["probabilities"][np.arange(len(trace)), trace["action"]]
            temp = path.with_suffix(".partial.npz")
            np.savez_compressed(temp, **packed)
            temp.replace(path)
            if draw in (seed, None):
                print(policy, seed, campaign, value, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    TRACES.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as executor:
        list(executor.map(evaluate, [(v, s) for v in POLICIES for s in SEEDS]))
