"""Run paired cost experiments and save evaluation decisions."""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .sweep import SEEDS
from .windows import WIDTH

VARIANTS = ("switch_20", "test02_switch2", "test05_switch2",
            "test01_switch4", "test02_switch4", "test05_switch4")
ROOT = Path("results/fourth")
TRACES = Path("output/fourth")


def locations(variant):
    if variant in WIDTH and variant != "base":
        return Path("results/fifth"), Path("output/fifth")
    return ROOT, TRACES


def run(case):
    variant, seed, stage = case
    checkpoint = Path("output/ppo") / variant / f"seed_{seed}.zip"
    args = ["--seed", str(seed)]
    if stage != "evaluate" and not checkpoint.exists():
        subprocess.run([sys.executable, "-m", "switching.train", "--variant", variant, *args],
                       check=True, stdout=subprocess.DEVNULL)
        print("Trained", variant, seed, flush=True)
    root, traces = locations(variant)
    result = root / f"{variant}_{seed}.json"
    trace = traces / f"{variant}_{seed}.npz"
    if stage != "train" and result.exists() and trace.exists() and (
            result.stat().st_mtime >= trace.stat().st_mtime >= checkpoint.stat().st_mtime):
        return
    if stage != "train":
        subprocess.run([sys.executable, "-m", "switching.campaign", variant, *args, "--trace"],
                       check=True, stdout=subprocess.DEVNULL)
        print("Evaluated", variant, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=["train", "evaluate", "both"], default="both")
    parser.add_argument("--ready-only", action="store_true", help="Evaluate only saved checkpoints")
    args = parser.parse_args()
    if args.ready_only and args.stage != "evaluate":
        parser.error("--ready-only requires --stage evaluate")
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(run, [(v, s, args.stage) for v in VARIANTS for s in SEEDS
                                if not args.ready_only or (Path("output/ppo") / v / f"seed_{s}.zip").exists()]))
