"""RL on the same 1-second maneuvers that QMDP / SARSOP use.

Control experiment: SAC/PPO normally pick a continuous acceleration every
0.1 s, while the discrete planners pick one of four 1-second maneuvers (stay,
shift left, shift right, jump) executed by ``MacroController``. Training RL
on the maneuvers, with the *same* continuous 15-dim observation as continuous
SAC/PPO, separates the benefit of planning from the benefit of the action
design.

- PPO uses ``Discrete(4)`` directly.
- SAC in stable-baselines3 has no discrete actions, so ``continuous_scores=True``
  exposes a ``Box(4)`` of maneuver scores and the highest-scoring maneuver runs.
"""

from collections.abc import Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import RoadsterPOMDPEnv
from .models import Observation
from .Policies import ADVERSARY_TYPES
from .sac_env import flatten_observation
from .sarsop_agent import AbstractionConfig, DiscreteAbstraction, MacroController

# Same maneuvers as the 2 m / 1 m SARSOP grids: 2 m shifts, 1 s per decision.
DEFAULT_MANEUVERS = AbstractionConfig(lateral_bin=2.0)


class MacroActionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        adversary_types: Sequence[str] = ADVERSARY_TYPES,
        seed: int | None = None,
        randomize_reset: bool = True,
        reward_scale: float = 0.01,
        continuous_scores: bool = False,
        maneuvers: AbstractionConfig = DEFAULT_MANEUVERS,
    ):
        super().__init__()
        self.base_env = RoadsterPOMDPEnv(adversary_types=adversary_types, seed=seed, randomize_reset=randomize_reset)
        self.controller = MacroController(DiscreteAbstraction(maneuvers))
        self.reward_scale = reward_scale
        self.continuous_scores = continuous_scores
        n = maneuvers.n_actions
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32) if continuous_scores else spaces.Discrete(n)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self._observation, info = self.base_env.reset(seed=seed)
        self.y0 = float(self._observation.ego_position[1])
        return flatten_observation(self._observation, self.base_env.simulator.config), info

    def step(self, action):
        maneuver = int(np.argmax(action)) if self.continuous_scores else int(action)
        self.controller.start(maneuver, self._observation, self.y0)
        raw_total = 0.0
        terminated = truncated = False
        for _ in range(self.controller.steps_per_macro):
            self._observation, reward, terminated, truncated, info = self.base_env.step(
                self.controller.acceleration(self._observation))
            raw_total += reward
            if terminated or truncated:
                break
        info["raw_reward"] = raw_total
        info["maneuver"] = maneuver
        flat = flatten_observation(self._observation, self.base_env.simulator.config)
        return flat, raw_total * self.reward_scale, terminated, truncated, info


class MacroSB3Agent:
    """Evaluation wrapper: a model trained on MacroActionEnv, run step by step."""

    def __init__(self, model, name: str = "macro", maneuvers: AbstractionConfig = DEFAULT_MANEUVERS):
        self.model = model
        self.name = name
        self.controller = MacroController(DiscreteAbstraction(maneuvers))
        self.continuous_scores = isinstance(model.action_space, spaces.Box)

    def reset(self, env: RoadsterPOMDPEnv, observation: Observation, info: dict) -> None:
        self.config = env.simulator.config
        self.y0 = float(observation.ego_position[1])
        self.steps_left = 0

    def act(self, observation: Observation) -> np.ndarray:
        if self.steps_left == 0:
            action, _ = self.model.predict(flatten_observation(observation, self.config), deterministic=True)
            maneuver = int(np.argmax(action)) if self.continuous_scores else int(action)
            self.controller.start(maneuver, observation, self.y0)
            self.steps_left = self.controller.steps_per_macro
        self.steps_left -= 1
        return self.controller.acceleration(observation)


# --- continuous maneuver parameters ---------------------------------------------------

MAX_OFFSET = 6.0   # m: target lateral position relative to the start lane, in [-6, 6]
MAX_BURN = 0.7     # s: longest jump burn (~4.8 m peak)
MIN_BURN = 0.1     # s: shorter burns (less than one sim step) mean "no jump"


def maneuver_params(action) -> tuple[float, float | None]:
    """Map a policy action in [-1, 1]^2 to (target offset m, jump burn s or None).

    action[0] -> target lateral position relative to the start lane, -6..6 m.
    action[1] -> jump burn = max(0, u) * 0.7 s; below 0.1 s means no jump, so
    the negative half of the range is "don't jump".
    """
    action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    offset = float(action[0]) * MAX_OFFSET
    burn = max(0.0, float(action[1])) * MAX_BURN
    return offset, (burn if burn >= MIN_BURN else None)


class ContinuousManeuverEnv(gym.Env):
    """Every 1 s the policy picks (target offset, jump burn); the SARSOP controller executes it."""

    metadata = {"render_modes": []}

    def __init__(self, adversary_types: Sequence[str] = ADVERSARY_TYPES, seed: int | None = None,
                 randomize_reset: bool = True, reward_scale: float = 0.01,
                 maneuvers: AbstractionConfig = DEFAULT_MANEUVERS):
        super().__init__()
        self.base_env = RoadsterPOMDPEnv(adversary_types=adversary_types, seed=seed, randomize_reset=randomize_reset)
        self.controller = MacroController(DiscreteAbstraction(maneuvers))
        self.reward_scale = reward_scale
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self._observation, info = self.base_env.reset(seed=seed)
        self.y0 = float(self._observation.ego_position[1])
        return flatten_observation(self._observation, self.base_env.simulator.config), info

    def step(self, action):
        offset, burn = maneuver_params(action)
        self.controller.start_params(offset, burn, self._observation, self.y0)
        raw_total = 0.0
        terminated = truncated = False
        for _ in range(self.controller.steps_per_macro):
            self._observation, reward, terminated, truncated, info = self.base_env.step(
                self.controller.acceleration(self._observation))
            raw_total += reward
            if terminated or truncated:
                break
        info["raw_reward"] = raw_total
        info["target_offset"], info["burn"] = offset, burn
        flat = flatten_observation(self._observation, self.base_env.simulator.config)
        return flat, raw_total * self.reward_scale, terminated, truncated, info


class ContinuousManeuverAgent(MacroSB3Agent):
    """Evaluation wrapper for models trained on ContinuousManeuverEnv."""

    def act(self, observation: Observation) -> np.ndarray:
        if self.steps_left == 0:
            action, _ = self.model.predict(flatten_observation(observation, self.config), deterministic=True)
            offset, burn = maneuver_params(action)
            self.controller.start_params(offset, burn, observation, self.y0)
            self.steps_left = self.controller.steps_per_macro
        self.steps_left -= 1
        return self.controller.acceleration(observation)
