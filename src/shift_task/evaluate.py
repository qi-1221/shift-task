"""Final evaluation on the held-out reset seeds 1000–1019, in our own loop.

SB3's evaluate_policy can't seed each episode, so we reset with seed=1000+i ourselves.
"""

import json
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC

from shift_task.train import output_dirs
from shift_task.wrappers import make_env

EVAL_SEEDS = range(1000, 1020)


def run_episodes(
    env: gym.Env, act: Callable[[np.ndarray], np.ndarray], seed_action_space: bool = False
) -> list[float]:
    """Return per episode, one episode per held-out seed.

    `seed_action_space` also seeds env.action_space with the reset seed (for random actions).
    """
    returns = []
    for seed in EVAL_SEEDS:
        if seed_action_space:
            env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(act(obs))
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    return returns


def _write(returns: list[float], path: Path, **meta) -> dict:
    summary = {
        **meta,
        "reset_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop - 1],
        "mean": float(np.mean(returns)),
        "std": float(np.std(returns)),  # population std (ddof=0)
        "std_ddof": 0,
        "returns": returns,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    return summary


def evaluate(variant: str, seed: int, smoke: bool = False) -> dict:
    """Evaluate a saved model with deterministic actions; write and return its summary."""
    results_dir, models_dir = output_dirs(smoke)
    name = f"{variant}_seed{seed}"
    model = SAC.load(models_dir / f"{name}.zip", device="cpu")
    env = make_env(variant)
    returns = run_episodes(env, lambda obs: model.predict(obs, deterministic=True)[0])
    env.close()
    return _write(returns, results_dir / "eval" / f"{name}.json", variant=variant, seed=seed)


def evaluate_random(smoke: bool = False) -> dict:
    """Uniform random actions; the action space is seeded per episode with the reset seed."""
    results_dir, _ = output_dirs(smoke)
    env = make_env("full")  # a random policy ignores observations
    returns = run_episodes(env, lambda _: env.action_space.sample(), seed_action_space=True)
    env.close()
    return _write(returns, results_dir / "eval" / "random.json", variant="random")
