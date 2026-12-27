"""Reproduce the three-seed cost sweep. Reuse completed training checkpoints."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VARIANTS = ("long", "switch_05", "switch_10", "switch_20", "low_test", "free_99")
SEEDS = (42, 43, 44)


def run(case):
    variant, seed = case
    checkpoint = Path("output/ppo") / variant / f"seed_{seed}.zip"
    args = ["--seed", str(seed)]
    result = Path("results/campaign") / f"{variant}_{seed}.json"
    if checkpoint.exists() and result.exists() and result.stat().st_mtime >= checkpoint.stat().st_mtime:
        saved = json.loads(result.read_text())
        if saved.get("training_switch_cost") is not None and len(saved["records"]) == 98:
            return
    if not checkpoint.exists():
        subprocess.run([sys.executable, "-m", "switching.train", "--variant", variant, *args],
                       check=True, stdout=subprocess.DEVNULL)
        print("Trained", variant, seed, flush=True)
    subprocess.run([sys.executable, "-m", "switching.campaign", variant, *args],
                   check=True, stdout=subprocess.DEVNULL)
    print("Evaluated", variant, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(run, [(variant, seed) for seed in SEEDS for variant in VARIANTS]))
