"""A minimal POMDP-style simulation environment."""

import numpy as np

from .models import Action, Observation, WorldState
from .observation import ObservationModel
from .Policies import Policy, StraightPolicy
from .simulator import ContinuousRoadsterSimulator, SimulatorConfig


class RoadsterPOMDPEnv:
    """Two translation-only vehicles approaching in a 3D corridor.

    The full world state is kept internally. The ego agent receives a noisy
    observation of the adversary and never receives adversary_type directly.
    """

    def __init__(self, actor_policy: Policy | None = None,
                 adversary_policy: Policy | None = None,
                 dt: float = 0.1, seed: int | None = None):
        self.actor_policy = actor_policy or StraightPolicy()
        self.adversary_policy = adversary_policy or StraightPolicy()
        self.observation_model = ObservationModel()
        self.success_reward = 100.0
        self.boundary_reward = -100.0
        self.rng = np.random.default_rng(seed)
        self.simulator = ContinuousRoadsterSimulator(SimulatorConfig(dt=dt))
        self.actor_policy.reset(seed)
        self.adversary_policy.reset(seed)
        self.observation_model.reset(self.rng)

    def reset(self, seed: int | None = None) -> tuple[Observation, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        world = self.simulator.reset()
        return self._observe(), {"true_state": world}

    def step(self, action: Action | np.ndarray | None = None):
        if self.simulator.world is None:
            raise RuntimeError("Call reset() before step().")

        if action is None:
            action = self.actor_policy.act(self._observe())
        elif isinstance(action, np.ndarray):
            action = Action(action)
        adversary = self.adversary_policy.act(self.observation_model.observe_adversary(self.world, self.rng))
        result = self.simulator.step(action, adversary)
        collision = result["collision"]
        passed = result["passed"]
        out_of_bounds = result["out_of_bounds"]
        success = result["reached_goal"] and not collision and not out_of_bounds
        terminated = collision or passed
        terminated = terminated or out_of_bounds
        truncated = result["truncated"]
        distance = result["distance"]
        reward = -0.01 * float(np.linalg.norm(action.acceleration))
        reward -= 1000.0 if collision else 0.0
        reward += self.success_reward if success else 0.0
        reward += self.boundary_reward if out_of_bounds else 0.0

        info = {
            "collision": collision,
            "passed": passed,
            "reached_goal": result["reached_goal"],
            "success": success,
            "out_of_bounds": out_of_bounds,
            "distance": float(distance),
            "true_state": result["world"],
        }
        return self._observe(), reward, terminated, truncated, info

    def _observe(self) -> Observation:
        assert self.world is not None
        return self.observation_model.observe_actor(self.world, self.rng)

    def _observe_for_adversary(self) -> Observation:
        """Compatibility helper for obtaining the adversary observation."""
        assert self.world is not None
        return self.observation_model.observe_adversary(self.world, self.rng)

    @property
    def world(self) -> WorldState | None:
        return self.simulator.world

