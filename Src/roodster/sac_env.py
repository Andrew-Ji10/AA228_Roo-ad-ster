"""Gymnasium interface for training a continuous SAC actor."""

from collections.abc import Callable
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .Policies import Policy, StraightPolicy
from .env import RoadsterPOMDPEnv
from .models import Observation


class SACRoadsterEnv(gym.Env):
    """Continuous-action wrapper around ``RoadsterPOMDPEnv``.

    Actions are normalized to [-1, 1] for SAC and rescaled to simulator
    accelerations internally. The adversary policy can vary by episode.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        adversary_policy_factory: Callable[[int | None], Policy] | None = None,
        seed: int | None = None,
        randomize_reset: bool = True,
    ):
        super().__init__()
        self.adversary_policy_factory = adversary_policy_factory or (lambda _: StraightPolicy())
        self.base_env: RoadsterPOMDPEnv | None = None
        self.initial_seed = seed
        self.randomize_reset = randomize_reset
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            actual_seed = seed
        else:
            actual_seed = int(self.np_random.integers(0, 2**31 - 1))
        adversary = self.adversary_policy_factory(actual_seed)
        self.base_env = RoadsterPOMDPEnv(
            adversary_policy=adversary,
            seed=actual_seed,
            randomize_reset=self.randomize_reset,
        )
        observation, info = self.base_env.reset(seed=actual_seed)
        return self._flatten(observation), info

    def step(self, action: np.ndarray):
        if self.base_env is None:
            raise RuntimeError("Call reset() before step().")
        action = np.asarray(action, dtype=np.float32)
        physical_action = action * self.base_env.simulator.config.max_acceleration
        observation, reward, terminated, truncated, info = self.base_env.step(physical_action)
        return self._flatten(observation), reward, terminated, truncated, info

    @staticmethod
    def _flatten(observation: Observation) -> np.ndarray:
        return np.concatenate([
            observation.ego_position,
            observation.ego_velocity,
            np.array([observation.ego_fuel], dtype=np.float32),
            observation.adversary_position,
            observation.adversary_velocity,
            np.array([observation.adversary_signal], dtype=np.float32),
        ]).astype(np.float32)

