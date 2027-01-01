"""Evaluate PPO and baselines on identical controlled-shift streams."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from experiments.scenarios import scenarios
from .baselines import dmvw_mem, oracle
from .environment import SwitchingEnv, SWITCH_COST, TEST_COST
from .streams import PAIR, pools
from .train import CHECKPOINTS, SEEDS


def score(stream, initial, deployed, tests):
    n = len(stream)
    changes = int(np.count_nonzero(np.diff(np.r_[initial, deployed])))
    fairness = float(stream[np.arange(n), deployed].mean())
    return dict(fairness=fairness, net=fairness - (tests * TEST_COST + changes * SWITCH_COST)/n,
                tests=tests, changes=changes, test_rate=tests/n, switches_per_1000=1000*changes/n)


def evaluate_ppo(model, cases, deterministic=False, *, fairness_traces=None):
    envs = [SwitchingEnv(lambda rng, case=case: case, mode=getattr(model, "observation_mode", "baseline")) for case in cases]
    states = [env.reset()[0] for env in envs]
    deployed = [np.empty(len(stream), dtype=int) for stream, _ in cases]
    tests = [0] * len(cases)
    alive = list(range(len(cases)))
    t = 0
    while alive:
        actions, _ = model.predict(np.stack([states[i] for i in alive]), deterministic=deterministic)
        continuing = []
        for i, action in zip(alive, actions):
            states[i], _, done, _, info = envs[i].step(int(action))
            deployed[i][t] = info["active"]
            tests[i] += info["test_count"]
            if not done:
                continuing.append(i)
        alive = continuing
        t += 1
    if fairness_traces is not None:
        fairness_traces.extend(stream[np.arange(len(stream)), path]
                               for (stream, _), path in zip(cases, deployed))
    return [score(*case, path, count) for case, path, count in zip(cases, deployed, tests)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--repeats", type=int, default=3, help="Number of shared evaluation stream seeds")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    parser.add_argument("--output", type=Path, default=Path("output/controlled_shifts/evaluation.json"))
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive repeats and distinct seeds")
    torch.set_num_threads(1)
    (train, train_y), (test, y) = pools()
    initial = int(np.mean([train_y[train.FACILITY == f].mean(0) for f in PAIR], axis=0).argmax())
    cases, keys, records, checkpoints = [], [], [], []
    for seed in range(args.repeats):
        for name, idx in scenarios(test, PAIR, seed):
            stream = y[idx]
            key = dict(scenario=name, stream_seed=seed, n=len(stream))
            cases.append((stream, initial))
            keys.append(key)
            for method, (path, tests) in (
                ("Keep", (np.full(len(stream), initial), 0)),
                ("DMVW-Mem", dmvw_mem(stream, initial, seed)),
                ("Oracle", oracle(stream, initial)),
            ):
                records.append(dict(**key, method=method, **score(stream, initial, path, tests)))
    for seed in args.seeds:
        model = PPO.load(args.checkpoint_dir / f"seed_{seed}", device="cpu")
        if model.seed != seed:
            raise ValueError(f"Checkpoint seed does not match {seed}")
        checkpoints.append(dict(seed=seed, steps=model.num_timesteps, gamma=model.gamma,
                                test_cost=model.training_test_cost, switch_cost=model.training_switch_cost))
        torch.manual_seed(seed)
        metrics = evaluate_ppo(model, cases, args.deterministic)
        records.extend(dict(**key, method="PPO", seed=seed, **row) for key, row in zip(keys, metrics))
    mean = pd.DataFrame(records).groupby("method")[["fairness", "test_rate", "switches_per_1000", "net"]].mean()
    print(mean.round(5).to_string())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(initial_model=initial, deterministic=args.deterministic,
                                           evaluation_test_cost=TEST_COST, evaluation_switch_cost=SWITCH_COST,
                                           checkpoints=checkpoints, records=records), indent=2)+"\n")


if __name__ == "__main__":
    main()
