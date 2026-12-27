"""Evaluate the long PPO runs on the same sequences as the first campaign."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .fourth import locations
from .windows import WIDTH, SHORT, HISTORY
from .environment import SWITCH_COST, TEST_COST
from .evaluate import evaluate_ppo, evaluation_cases
from .train import CAMPAIGN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=CAMPAIGN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = PPO.load(f"output/ppo/{args.variant}/seed_{args.seed}", device="cpu")
    gamma, cost, switch_cost = CAMPAIGN[args.variant]
    trained_switch_cost = getattr(model, "training_switch_cost", SWITCH_COST)
    if (model.gamma, model.training_test_cost, trained_switch_cost) != (gamma, cost, switch_cost):
        raise ValueError("Checkpoint parameters differ from the campaign")
    mode_name = args.variant if args.variant in WIDTH else "base"
    if (getattr(model, "observation_mode", "base") != mode_name or
            model.observation_space.shape != (21 + 4 * WIDTH[mode_name],)):
        raise ValueError("Unexpected checkpoint observation")
    archive = {} if args.trace else None
    cases, keys, initial_b, initial_c = evaluation_cases(3, archive)
    if args.trace and (model.num_timesteps != 2_007_040 or model.seed != args.seed):
        raise ValueError("Unexpected checkpoint seed or training duration")
    records = []
    for mode in ["deterministic", "shuffled_feedback", "stochastic", "stochastic_shuffled_feedback"]:
        # Controls are evaluated once, under the primary deterministic protocol.
        indices = [i for i, key in enumerate(keys)
                   if mode == "deterministic" or key["scenario"].startswith("C_")]
        torch.manual_seed(args.seed)
        traces = [] if args.trace else None
        metrics = evaluate_ppo(model, [cases[i] for i in indices],
                               shuffle_feedback=mode.endswith("shuffled_feedback"),
                               stochastic=mode.startswith("stochastic"), traces=traces)
        if args.trace:
            for i, trace in zip(indices, traces):
                archive[f"{mode}_{i}"] = trace
        for i, row in zip(indices, metrics):
            net_training_cost = row["net"] + (TEST_COST - cost) * row["test_rate"]
            net_training_cost += (SWITCH_COST - switch_cost) * row["switches_per_1000"] / 1000
            records.append(dict(**keys[i], mode=mode, **row, net_training_cost=net_training_cost))
        print(args.variant, mode, "tests", sum(r["tests"] for r in metrics),
              "changes", sum(r["changes"] for r in metrics))
    result = dict(seed=args.seed, steps=model.num_timesteps, gamma=gamma,
                  training_test_cost=cost, common_test_cost=TEST_COST,
                  training_switch_cost=switch_cost, common_switch_cost=SWITCH_COST,
                  initial_model_zero_based=dict(B=initial_b, C=initial_c), records=records)
    output, traces_dir = locations(args.variant) if args.trace else (Path("results/campaign"), None)
    if mode_name != "base":
        result["observation"] = dict(mode=mode_name, size=model.observation_space.shape[0],
                                     recent=SHORT, history=HISTORY)
    if args.trace:
        traces_dir.mkdir(parents=True, exist_ok=True)
        result["cases"] = keys
        np.savez_compressed(traces_dir / f"{args.variant}_{args.seed}.npz", **archive)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{args.variant}_{args.seed}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
