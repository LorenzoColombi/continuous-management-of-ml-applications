"""Paired observation ablation using fourth-campaign reference traces."""
import argparse
from concurrent.futures import ThreadPoolExecutor

from .fourth import SEEDS, run
from .windows import WIDTH

VARIANTS = tuple(mode for mode in WIDTH if mode != "base")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--stage", choices=["train", "evaluate", "both"], default="both")
    args = parser.parse_args()
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(run, [(v, s, args.stage) for v in VARIANTS for s in SEEDS]))
