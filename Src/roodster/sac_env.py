"""Gymnasium interface for training a continuous SAC actor."""

from collections.abc import Sequence
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .Policies import ADVERSARY_TYPES
from .env import RoadsterPOMDPEnv
from .models import Observation
from .reward import RewardConfig
from .simulator import SimulatorConfig


def observation_scale(config: SimulatorConfig) -> np.ndarray:
    """Per-feature scale that maps an observation to roughly [-1, 1]."""
    position_scale = [config.x_max, config.y_max, config.z_max]
    velocity_scale = [config.max_speed, config.max_lateral_speed, config.max_vertical_speed]
    return np.array(
        position_scale + velocity_scale + [config.initial_fuel]
        + position_scale + velocity_scale + [3.0]
        + [config.max_steps * config.dt],
        dtype=np.float32,
    )


def action_to_acceleration(action: np.ndarray, config: SimulatorConfig) -> np.ndarray:
    """Map a normalized policy action to m/s^2: 3-D [ax, ay, az], or 2-D [ay, az]
    when longitudinal control is disabled."""
    action = np.asarray(action, dtype=np.float32)
    if action.shape[-1] == 2:
        action = np.array([0.0, action[0], action[1]], dtype=np.float32)
    return action * config.max_acceleration


def flatten_observation(observation: Observation, config: SimulatorConfig) -> np.ndarray:
    """The 15-dim normalized vector that SAC/PPO policies consume."""
    raw = np.concatenate([
        observation.ego_position,
        observation.ego_velocity,
        np.array([observation.ego_fuel], dtype=np.float32),
        observation.adversary_position,
        observation.adversary_velocity,
        np.array([observation.adversary_signal], dtype=np.float32),
        np.array([observation.time_remaining], dtype=np.float32),
    ]).astype(np.float32)
    return raw / observation_scale(config)


class SACRoadsterEnv(gym.Env):
    """Continuous-action wrapper around ``RoadsterPOMDPEnv``.

    Actions are normalized to [-1, 1] and scaled by the 1G limit (the
    simulator then clips the vector to a 1G ball). By default they are 2-D
    [ay, az]: longitudinal control is disabled and the ego holds its starting
    speed; pass ``longitudinal_control=True`` for 3-D [ax, ay, az]. The adversary type is
    sampled from ``adversary_types`` at every reset and is never observed.

    Observations are scaled to roughly [-1, 1] (positions by the corridor size,
    velocities by max speed, fuel by a full tank), and rewards are multiplied
    by ``reward_scale`` so the -1000 terminal penalties become -10; large
    unscaled targets made the SAC critic unstable. ``info["raw_reward"]`` has
    the unscaled reward in spec units.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        adversary_types: Sequence[str] = ADVERSARY_TYPES,
        seed: int | None = None,
        randomize_reset: bool = True,
        reward_config: RewardConfig | None = None,
        reward_scale: float = 0.01,
        longitudinal_control: bool = False,
    ):
        super().__init__()
        self.reward_scale = reward_scale
        self.base_env = RoadsterPOMDPEnv(
            adversary_types=adversary_types,
            seed=seed,
            randomize_reset=randomize_reset,
            reward_config=reward_config,
            longitudinal_control=longitudinal_control,
        )
        # Without longitudinal control the policy only outputs [ay, az].
        action_dims = 3 if longitudinal_control else 2
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dims,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        observation, info = self.base_env.reset(seed=seed)
        return self._flatten(observation), info

    def step(self, action: np.ndarray):
        physical_action = action_to_acceleration(action, self.base_env.simulator.config)
        observation, reward, terminated, truncated, info = self.base_env.step(physical_action)
        info["raw_reward"] = reward
        return self._flatten(observation), reward * self.reward_scale, terminated, truncated, info

    def _flatten(self, observation: Observation) -> np.ndarray:
        return flatten_observation(observation, self.base_env.simulator.config)
