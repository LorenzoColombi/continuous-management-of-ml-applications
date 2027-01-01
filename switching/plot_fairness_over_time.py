"""Replay the reference policies and plot production fairness by request."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO

from experiments.scenarios import scenarios
from .baselines import dmvw_mem
from .evaluate import evaluate_ppo
from .plot_ablations import DEST, MODES, save
from .streams import PAIR, pools
from .train import SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=Path("output/ppo/switch_20"))
    parser.add_argument("--ablation-root", type=Path, default=Path("output/ablations"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    (train, train_y), (test, y) = pools()
    initial = int(np.mean([train_y[train.FACILITY == f].mean(0) for f in PAIR], axis=0).argmax())
    cases, keys = [], []
    for draw in range(3):
        for name, idx in scenarios(test, PAIR, draw):
            cases.append((y[idx], initial))
            keys.append((name, draw))

    abrupt = [i for i, (name, _) in enumerate(keys) if name == "abrupt"]
    traces = {}
    for mode, (_, _, path) in MODES.items():
        directory = args.baseline_dir if mode == "baseline" else args.ablation_root / mode
        saved = {(r["seed"], r["scenario"], r["stream_seed"]): r
                 for r in json.loads(Path(path).read_text())["records"] if r["method"] == "PPO"}
        runs = []
        for seed in SEEDS:
            model = PPO.load(directory / f"seed_{seed}", device="cpu")
            torch.manual_seed(seed)
            outcomes = []
            scores = evaluate_ppo(model, cases, fairness_traces=outcomes)
            for key, score in zip(keys, scores):
                expected = saved[(seed, *key)]
                np.testing.assert_allclose([score[k] for k in ("fairness", "tests", "changes")],
                                           [expected[k] for k in ("fairness", "tests", "changes")])
            runs.extend(outcomes[i] for i in abrupt)
        traces[mode] = np.asarray(runs)

    dm = []
    for i in abrupt:
        stream, start = cases[i]
        path, _ = dmvw_mem(stream, start, keys[i][1])
        dm.append(stream[np.arange(len(stream)), path])
    traces["dmvw_mem"] = np.asarray(dm)
    traces["keep"] = np.asarray([cases[i][0][:, initial] for i in abrupt])

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    window = 200
    x = np.arange(window, 8001)

    def smooth(runs):
        return 100 * np.convolve(runs.mean(axis=0), np.ones(window) / window, "valid")

    for mode, (label, color, _) in MODES.items():
        ax.plot(x, smooth(traces[mode]), label=label, color=color, linewidth=1.6)
    ax.plot(x, smooth(traces["dmvw_mem"]), "--", color="#595959", label="DMVW-Mem")
    ax.plot(x, smooth(traces["keep"]), "-.", color="#754995", label="Keep")
    ax.axvline(4000.5, color="#888888", linestyle=":", linewidth=1.2)
    ax.text(2000, .98, "Bridgeport CC", transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.text(6000, .98, "Manson YI", transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set_ylim(top=100)
    ax.set(xlabel="Request index", ylabel="Production fairness (%)",
           title="Production fairness around an abrupt shift")
    ax.grid(alpha=.2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, .91), frameon=False, ncol=3)
    DEST.mkdir(parents=True, exist_ok=True)
    save(fig, "production_fairness_over_time")
    np.savez_compressed(DEST / "production_fairness_per_step.npz", **traces)
    print("Validated all 216 PPO replays against the saved results")


if __name__ == "__main__":
    main()
