"""Train and evaluate the two ablations against the saved reference."""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODES = ("no_uncertainty", "monitor_active")
SEEDS = (42, 43, 44)
ROOT = Path("output/ablations")


def train(case):
    mode, seed = case
    directory = ROOT / mode
    checkpoint = directory / f"seed_{seed}.zip"
    if not checkpoint.exists():
        subprocess.run([sys.executable, "-m", "switching.train", "--mode", mode, "--seeds", str(seed),
                        "--checkpoint-dir", str(directory)], check=True, stdout=subprocess.DEVNULL)
        print("Trained", mode, seed, flush=True)


def evaluate(mode):
    subprocess.run([sys.executable, "-m", "switching.evaluate", "--checkpoint-dir", str(ROOT/mode),
                    "--output", str(Path("results/ablations")/f"{mode}.json")],
                   check=True)
    print("Evaluated", mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(train, [(mode, seed) for mode in MODES for seed in SEEDS]))
    with ThreadPoolExecutor(2) as executor:
        list(executor.map(evaluate, MODES))
