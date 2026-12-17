"""Observation wrappers for the three Pendulum-v1 variants."""

import gymnasium as gym
from gymnasium.wrappers import FrameStackObservation, TransformObservation
from stable_baselines3.common.monitor import Monitor

VARIANTS = ("full", "no_vel", "stack")

# Two frames recover θ̇ exactly: Pendulum sets θ_t = θ_{t-1} + θ̇_t·dt.
FRAME_STACK = 2


def no_vel(env: gym.Env) -> gym.Env:
    """Drop θ̇: observation [cos θ, sin θ, θ̇] -> [cos θ, sin θ]."""
    space = env.observation_space
    new_space = gym.spaces.Box(low=space.low[:2], high=space.high[:2], dtype=space.dtype)
    return TransformObservation(env, lambda obs: obs[:2], new_space)


def make_env(variant: str, monitor_file: str | None = None) -> gym.Env:
    """Build Pendulum-v1 with the observation wrappers for `variant`, wrapped in Monitor.

    `monitor_file`, if given, is where Monitor writes episode returns and lengths (CSV).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    env = gym.make("Pendulum-v1")
    if variant in ("no_vel", "stack"):
        env = no_vel(env)
    if variant == "stack":
        env = FrameStackObservation(env, FRAME_STACK)
    return Monitor(env, filename=monitor_file)
