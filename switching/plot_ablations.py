"""Plot the saved evaluation scores and episode rewards from logged PPO runs."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODES = {
    "baseline": ("PPO reference", "#2563a6", "results/controlled_shifts/reference.json"),
    "no_uncertainty": ("Without uncertainty", "#b44d26", "results/ablations/no_uncertainty.json"),
    "monitor_active": ("Active monitoring", "#118177", "results/ablations/monitor_active.json"),
}
DEST = Path("results/ablations/figures")


def save(fig, name):
    fig.savefig(DEST / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(DEST / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fairness():
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ref = pd.DataFrame(json.loads(Path(MODES["baseline"][2]).read_text())["records"])
    dm = ref.loc[ref.method == "DMVW-Mem", "fairness"].mean() * 100
    ax.axvline(dm, color="#666666", linestyle="--", label=f"DMVW-Mem ({dm:.2f}%)")
    for pos, (label, color, path) in enumerate(MODES.values()):
        data = pd.DataFrame(json.loads(Path(path).read_text())["records"])
        scores = data[data.method == "PPO"].groupby("seed").fairness.mean() * 100
        assert list(scores.index) == [42, 43, 44]
        ax.scatter(scores, pos + np.array([-.13, 0, .13]), color=color, alpha=.65)
        ax.scatter(scores.mean(), pos, marker="D", s=95, color=color, edgecolor="white", zorder=4)
        ax.text(scores.mean() + .10, pos-.23, f"{scores.mean():.2f}%", color=color)
    ax.set_yticks(range(3), [x[0] for x in MODES.values()])
    ax.set_ylim(2.42, -.42)
    ax.set_xlabel("Production fairness (% of requests passing)")
    ax.set_title("Production fairness across PPO configurations", loc="left")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower left", frameon=False)
    save(fig, "production_fairness")


def reward(root):
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for mode, (label, color, _) in MODES.items():
        curves = []
        for seed in (42, 43, 44):
            path = root / mode / f"training_seed_{seed}" / "progress.csv"
            curve = pd.read_csv(path).set_index("time/total_timesteps")["rollout/ep_rew_mean"].dropna()
            if curve.empty or curve.index[-1] != 2_007_040:
                raise ValueError(f"Incomplete training log: {path}")
            curves.append(curve / 2000)
        values = pd.concat(curves, axis=1, join="inner")
        x = values.index / 1e6
        ax.plot(x, values.mean(axis=1), color=color, label=label, linewidth=1.8)
        ax.fill_between(x, values.min(axis=1), values.max(axis=1), color=color, alpha=.13)
    ax.set(xlabel="Training steps (millions)", ylabel="Training reward per request")
    ax.set_title("PPO training reward across configurations", loc="left")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    save(fig, "training_reward")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    fairness()
    if args.training_root:
        reward(args.training_root)
