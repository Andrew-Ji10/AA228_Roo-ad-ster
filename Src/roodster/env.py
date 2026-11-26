"""A minimal POMDP-style simulation environment."""

from copy import deepcopy
import numpy as np

from .dynamics import collides, propagate_vehicle
from .models import Action, Observation, VehicleState, WorldState
from .policies import STRAIGHT, adversary_action


class RoadsterPOMDPEnv:
    """Two translation-only vehicles approaching in a 3D corridor.

    The full world state is kept internally. The ego agent receives a noisy
    observation of the adversary and never receives adversary_type directly.
    """

    def __init__(self, dt: float = 0.1, seed: int | None = None):
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.max_steps = 300
        self.max_speed = 30.0
        self.max_lateral_speed = 8.0
        self.max_vertical_speed = 8.0
        self.max_acceleration = 4.0
        self.collision_radius = 2.0
        self.position_noise_std = 0.25
        self.velocity_noise_std = 0.15
        self.world: WorldState | None = None
        self.steps = 0

    def reset(self, seed: int | None = None) -> tuple[Observation, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.world = WorldState(
            ego=VehicleState(
                position=np.array([-80.0, 0.0, 0.0], dtype=np.float32),
                velocity=np.array([15.0, 0.0, 0.0], dtype=np.float32),
                fuel=100.0,
            ),
            adversary=VehicleState(
                position=np.array([80.0, 0.0, 0.0], dtype=np.float32),
                velocity=np.array([-15.0, 0.0, 0.0], dtype=np.float32),
                fuel=100.0,
            ),
            adversary_type=STRAIGHT,
        )
        return self._observe(), {"true_state": deepcopy(self.world)}

    def step(self, action: Action | np.ndarray):
        if self.world is None:
            raise RuntimeError("Call reset() before step().")

        if isinstance(action, np.ndarray):
            action = Action(action)
        acceleration = np.asarray(action.acceleration, dtype=np.float32)
        acceleration = np.clip(acceleration, -self.max_acceleration, self.max_acceleration)
        action = Action(acceleration)

        adversary = adversary_action(self.world.adversary, self.world.adversary_type)
        self.world.ego = propagate_vehicle(
            self.world.ego, action, self.dt, self.max_speed,
            self.max_lateral_speed, self.max_vertical_speed, 1.0,
        )
        self.world.adversary = propagate_vehicle(
            self.world.adversary, adversary, self.dt, self.max_speed,
            self.max_lateral_speed, self.max_vertical_speed, 1.0,
        )
        self.steps += 1

        collision = collides(self.world.ego, self.world.adversary, self.collision_radius)
        passed = self.world.ego.position[0] > self.world.adversary.position[0] + 5.0
        terminated = collision or passed
        truncated = self.steps >= self.max_steps

        distance = np.linalg.norm(self.world.ego.position - self.world.adversary.position)
        reward = -0.01 * float(np.linalg.norm(acceleration))
        reward -= 1000.0 if collision else 0.0
        reward += 10.0 if passed and not collision else 0.0

        info = {
            "collision": collision,
            "passed": passed,
            "distance": float(distance),
            "true_state": deepcopy(self.world),
        }
        return self._observe(), reward, terminated, truncated, info

    def _observe(self) -> Observation:
        assert self.world is not None
        adversary = self.world.adversary
        return Observation(
            ego_position=self.world.ego.position.copy(),
            ego_velocity=self.world.ego.velocity.copy(),
            ego_fuel=self.world.ego.fuel,
            adversary_position=adversary.position + self.rng.normal(0.0, self.position_noise_std, 3),
            adversary_velocity=adversary.velocity + self.rng.normal(0.0, self.velocity_noise_std, 3),
        )

