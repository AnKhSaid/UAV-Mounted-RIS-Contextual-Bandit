"""Train one cell. Usage:
    python train.py --family td3 --cell N64            # base phase
    python train.py --family td3 --cell N64 --finetune # +150k fine-tune
Recipes (steps, buffers, seeds per cell) are in recipes.json."""
import argparse
import json
import pathlib

import numpy as np
import torch
import yaml
import gymnasium as gym
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.env_util import make_vec_env

import env_registration  # noqa: F401
from model_builder import build_model
from TD3 import ConstrainedTD3
from ddpg import ConstrainedDDPG

HERE = pathlib.Path(__file__).resolve().parent


def deep_merge(base, override):
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("td3", "ddpg"), required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = yaml.safe_load((HERE / "config.yaml").read_text())
    recipe = json.loads((HERE / "recipes.json").read_text())[
        args.family][args.cell]
    stage = recipe["finetune"] if args.finetune else recipe["base"]
    if stage is None:
        raise SystemExit("this cell ships its base checkpoint; no fine-tune")

    env_cfg = deep_merge(config["env_parameters"], recipe["env"])
    sections = config["model_hyperparameters"]
    hp = dict(sections.get("shared", {}))
    hp.update(sections.get("TD3_shared", {}))
    hp = deep_merge(hp, stage.get("hp", {}))
    hp.pop("trainer", None)

    np.random.seed(20)
    venv = make_vec_env(
        lambda: TimeLimit(gym.make("UAV-RIS-v0", **env_cfg),
                          max_episode_steps=1),
        n_envs=1, seed=int(stage["training_seed"]))

    tag = f"{args.family}_{args.cell}"
    if args.finetune:
        cls = ConstrainedTD3 if args.family == "td3" else ConstrainedDDPG
        model = cls.load(HERE / "models" / f"{tag}_base.zip", env=venv,
                         device=args.device)
        actor, critic = model.policy.actor, model.policy.critic
        actor.optimizer = torch.optim.Adam(
            actor.parameters(), lr=float(stage["actor_lr"]))
        critic.optimizer = torch.optim.Adam(
            critic.parameters(), lr=float(hp["learning_rate"]))
        model._update_learning_rate = lambda optimizers: None
        out = HERE / "models" / f"{tag}.zip"
    else:
        model = build_model(
            args.family.upper(), venv, int(recipe["base"]["seed"]),
            log_dir=None, device=args.device, verbose=1,
            model_hyperparams=hp, env_params=env_cfg)
        out = HERE / "models" / (
            f"{tag}_base.zip" if recipe["finetune"] else f"{tag}.zip")

    model.learn(total_timesteps=int(stage["steps"]), progress_bar=False)
    model.save(out)
    print(out)


if __name__ == "__main__":
    main()
