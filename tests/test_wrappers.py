import gymnasium as gym
import numpy as np
import pytest
from gymnasium.wrappers import FrameStackObservation
from stable_baselines3.common.monitor import Monitor

from shift_task.wrappers import FRAME_STACK, make_env, no_vel

N_STEPS = 50


def angle(obs: np.ndarray) -> np.ndarray:
    """θ from [cos θ, sin θ] (last axis)."""
    return np.arctan2(obs[..., 1], obs[..., 0])


def _full_obs(env: gym.Env) -> np.ndarray:
    """The unwrapped [cos θ, sin θ, θ̇] for the current state."""
    return env.unwrapped._get_obs()


def test_no_vel_drops_velocity():
    env = no_vel(gym.make("Pendulum-v1"))
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.shape == (2,)
    assert obs.shape == (2,)
    np.testing.assert_array_equal(obs, _full_obs(env)[:2])
    for _ in range(N_STEPS):
        obs, *_ = env.step(env.action_space.sample())
        assert obs.shape == (2,)
        np.testing.assert_array_equal(obs, _full_obs(env)[:2])


def _wrap(delta: np.ndarray) -> np.ndarray:
    """Wrap an angle difference to (−π, π]."""
    return np.pi - np.mod(np.pi - delta, 2 * np.pi)


def test_stack_recovers_velocity():
    env = FrameStackObservation(no_vel(gym.make("Pendulum-v1")), FRAME_STACK)
    assert FRAME_STACK == 2
    assert env.observation_space.shape == (2, 2)
    dt = env.unwrapped.dt
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (2, 2)
    for _ in range(N_STEPS):
        obs, *_ = env.step(env.action_space.sample())
        theta = angle(obs)
        thdot = _wrap(theta[1] - theta[0]) / dt
        assert thdot == pytest.approx(env.unwrapped.state[1], abs=1e-4)


def test_wrap_range():
    assert _wrap(np.pi) == pytest.approx(np.pi)
    assert _wrap(-np.pi) == pytest.approx(np.pi)
    assert _wrap(1.5 * np.pi) == pytest.approx(-0.5 * np.pi)


@pytest.mark.parametrize(
    "variant, shape", [("full", (3,)), ("no_vel", (2,)), ("stack", (2, 2))]
)
def test_make_env_variants(variant, shape):
    env = make_env(variant)
    assert isinstance(env, Monitor)
    assert env.observation_space.shape == shape
    obs, _ = env.reset(seed=0)
    assert obs.shape == shape
    obs, *_ = env.step(env.action_space.sample())
    assert obs.shape == shape


def test_make_env_unknown_variant_raises():
    with pytest.raises(ValueError):
        make_env("bogus")
