"""Train PPO for the controlled-shift benchmark."""
import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from .environment import SwitchingEnv, TEST_COST
from .streams import pools, training_source

CHECKPOINTS = Path("output/controlled_shifts/checkpoints")
SEEDS = (42, 43, 44)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "no_uncertainty", "monitor_active"), default="baseline")
    parser.add_argument("--accuracy-weight", type=float, default=0.)
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--test-cost", type=float, default=TEST_COST)
    parser.add_argument("--switch-cost", type=float, default=2.)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive steps and distinct seeds")
    if not (0 < args.gamma <= 1 and 0 <= args.test_cost < float("inf")
            and 0 <= args.switch_cost < float("inf")):
        parser.error("Use gamma in (0, 1] and finite nonnegative costs")
    if not 0 <= args.accuracy_weight <= 1:
        parser.error("Use an accuracy weight in [0, 1]")
    torch.set_num_threads(1)
    training, _ = pools(include_accuracy=bool(args.accuracy_weight))
    source = training_source(*training)

    def environment():
        return SwitchingEnv(source, test_cost=args.test_cost, switch_cost=args.switch_cost, mode=args.mode, accuracy_weight=args.accuracy_weight)

    check_env(environment())
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        vec = make_vec_env(environment, n_envs=16, seed=seed)
        try:
            model = PPO("MlpPolicy", vec, seed=seed, device="cpu", gamma=args.gamma,
                        n_steps=512, batch_size=256, ent_coef=.01,
                        policy_kwargs={"net_arch": [128, 128]})
            log_dir = args.checkpoint_dir / f"training_seed_{seed}"
            model.set_logger(configure(str(log_dir), ["stdout", "csv"]))
            model.learn(args.steps, log_interval=1)
            model.observation_mode = args.mode
            model.accuracy_weight = args.accuracy_weight
            model.training_test_cost = args.test_cost
            model.training_switch_cost = args.switch_cost
            model.save(args.checkpoint_dir / f"seed_{seed}")
            print(f"Seed {seed}: trained for {model.num_timesteps} steps")
        finally:
            vec.close()


if __name__ == "__main__":
    main()
