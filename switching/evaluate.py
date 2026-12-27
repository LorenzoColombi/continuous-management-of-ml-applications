"""Paired comparison on held-out people. Rates are fractions per request."""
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
from .inference import adjusted_logits


def score(stream, initial, deployed, tests):
    changes = int(np.count_nonzero(np.diff(np.r_[initial, deployed])))
    fairness = stream[np.arange(len(stream)), deployed].mean()
    net = fairness - (tests * TEST_COST + changes * SWITCH_COST) / len(stream)
    return dict(fairness=float(fairness), net=float(net), tests=int(tests), changes=changes,
                test_rate=tests / len(stream), switches_per_1000=1000 * changes / len(stream))


def evaluate_ppo(model, cases, *, shuffle_feedback=False, stochastic=False, traces=None,
                 temperature=1., switch_penalty=0.):
    if switch_penalty and (switch_penalty < 0 or not np.isfinite(switch_penalty)
                           or not stochastic or traces is None or shuffle_feedback):
        raise ValueError("Switch penalties require traced stochastic inference")
    if not np.isfinite(temperature) or temperature <= 0 or (temperature != 1 and (not stochastic or traces is None or shuffle_feedback)):
        raise ValueError("Temperature scaling requires positive T and traced stochastic inference")
    # Batch different episodes, keeping each observation history independent.
    feedback = cases
    if shuffle_feedback:
        rng = np.random.default_rng(2026)
        feedback = [(rng.permutation(stream), initial) for stream, initial in cases]
    mode = getattr(model, "observation_mode", "base")
    envs = [SwitchingEnv(lambda rng, case=case: case, observation=mode) for case in feedback]
    states = [env.reset()[0] for env in envs]
    deployed = [np.empty(len(stream), dtype=int) for stream, _ in cases]
    tests = np.zeros(len(cases), dtype=int)
    if traces is not None:
        dtype = [("action", "u1"), ("active", "u1"), ("feedback", "i1"), ("success", "u1")]
        if stochastic and not shuffle_feedback:
            dtype.append(("probabilities", "f4", (9,)))
        traces.extend(np.empty(len(stream), dtype=dtype) for stream, _ in cases)
    alive = list(range(len(cases)))
    t = 0
    while alive:
        batch = np.stack([states[i] for i in alive])
        if traces is not None and stochastic and not shuffle_feedback:
            model.policy.set_training_mode(False)
            with torch.no_grad():
                distribution = model.policy.get_distribution(model.policy.obs_to_tensor(batch)[0])
                categorical = distribution.distribution
                if switch_penalty or temperature != 1:
                    categorical = torch.distributions.Categorical(
                        logits=adjusted_logits(categorical.logits, batch, temperature, switch_penalty))
                actions = categorical.sample().cpu().numpy()
                probabilities = categorical.probs.cpu().numpy()
            for i, probs in zip(alive, probabilities):
                traces[i]["probabilities"][t] = probs
        else:
            actions, _ = model.predict(batch, deterministic=not stochastic)
        continuing = []
        for i, action in zip(alive, actions):
            states[i], _, done, _, info = envs[i].step(int(action))
            deployed[i][t] = info["active"]
            tests[i] += info["tested"]
            if traces is not None:
                trace = traces[i]
                trace["action"][t] = action
                trace["active"][t] = info["active"]
                trace["feedback"][t] = int(feedback[i][0][t, action - 1]) if info["tested"] else -1
                trace["success"][t] = cases[i][0][t, info["active"]]
            if not done:
                continuing.append(i)
        alive = continuing
        t += 1
    return [score(*case, path, count) for case, path, count in zip(cases, deployed, tests)]


def evaluation_cases(repeats, context=None):
    (valid, train_y), (test, y) = pools()
    initial_b = int(train_y.mean(0).argmax())
    initial_c = int(np.mean([train_y[valid.FACILITY == f].mean(0) for f in PAIR], axis=0).argmax())
    if context is not None:
        context["targets"] = np.array([train_y[valid.FACILITY == f].mean(0).argmax() for f in PAIR])
        facilities = np.where(test.FACILITY == PAIR[0], 0, np.where(test.FACILITY == PAIR[1], 1, -1))
    cases, keys = [], []
    for seed in range(repeats):
        for name, idx in scenarios(test, PAIR, seed):
            control = name.startswith("B")
            if control and seed:
                continue
            if context is not None:
                context[f"facility_{len(cases)}"] = facilities[idx].astype(np.int8)
                context[f"outcomes_{len(cases)}"] = y[idx]
            cases.append((y[idx], initial_b if control else initial_c))
            keys.append(dict(scenario=name, stream_seed=seed, n=len(idx)))
    return cases, keys, initial_b, initial_c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = PPO.load(f"output/ppo/seed_{args.seed}", device="cpu")
    cases, keys, initial_b, initial_c = evaluation_cases(args.repeats)
    records = []
    for key, metrics in zip(keys, evaluate_ppo(model, cases)):
        records.append(dict(**key, method="PPO", **metrics))
    for key, (stream, initial) in zip(keys, cases):
        for method, (path, tests) in [
            ("Oracle", oracle(stream, initial)),
            ("DMVW-Mem", dmvw_mem(stream, initial, key["stream_seed"])),
            ("Keep", (np.full(len(stream), initial), 0)),
        ]:
            records.append(dict(**key, method=method, **score(stream, initial, path, tests)))
    frame = pd.DataFrame(records)
    mean = frame.groupby(["scenario", "method"])[
        ["fairness", "net", "test_rate", "switches_per_1000"]].mean()
    print(mean.round(5).to_string())
    output = Path("results") / f"comparison_{args.seed}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(dict(ppo_seed=args.seed, steps=model.num_timesteps,
                                     initial_model_zero_based=dict(B=initial_b, C=initial_c),
                                     records=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
