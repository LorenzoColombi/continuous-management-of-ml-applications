import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from .environment import SWITCH_COST, SwitchingEnv
from .windows import WIDTH
from .streams import pools, training_source


CAMPAIGN = {
    **{mode: (.99, .01, 2.) for mode in WIDTH if mode != "base"},
    "long": (.99, .01, SWITCH_COST),
    "low_test": (.99, .001, SWITCH_COST),
    "free_99": (.99, 0., SWITCH_COST),
    "switch_05": (.99, .01, .5),
    "switch_10": (.99, .01, 1.),
    "switch_20": (.99, .01, 2.),
    "test02_switch2": (.99, .02, 2.),
    "test05_switch2": (.99, .05, 2.),
    "test01_switch4": (.99, .01, 4.),
    "test02_switch4": (.99, .02, 4.),
    "test05_switch4": (.99, .05, 4.),
    "gamma": (.999, .01, SWITCH_COST),
    "low_cost": (.999, .001, SWITCH_COST),
    "free_test": (.999, 0., SWITCH_COST),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", choices=CAMPAIGN)
    args = parser.parse_args()
    gamma, cost, switch_cost = CAMPAIGN[args.variant or "long"]
    steps = args.steps or (2_000_000 if args.variant else 262144)
    torch.set_num_threads(1)
    training, _ = pools()
    source = training_source(*training)
    observation = args.variant if args.variant in WIDTH else "base"
    kwargs = dict(test_cost=cost, switch_cost=switch_cost, observation=observation)
    check_env(SwitchingEnv(source, **kwargs))
    vec = make_vec_env(lambda: SwitchingEnv(source, **kwargs), n_envs=16, seed=args.seed)
    model = PPO("MlpPolicy", vec, seed=args.seed, device="cpu", gamma=gamma, n_steps=512,
                batch_size=256, ent_coef=.01, policy_kwargs={"net_arch": [128, 128]})
    model.learn(steps, log_interval=25)
    output = Path("output/ppo")
    if args.variant:
        output = output / args.variant
    output.mkdir(parents=True, exist_ok=True)
    model.observation_mode = observation
    model.training_test_cost = cost
    model.training_switch_cost = switch_cost
    model.save(output / f"seed_{args.seed}")
    print("Training steps:", model.num_timesteps)
    vec.close()


if __name__ == "__main__":
    main()
