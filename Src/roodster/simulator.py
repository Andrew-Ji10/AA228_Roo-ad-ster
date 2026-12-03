"""Continuous ground-truth simulator."""

from copy import deepcopy
from dataclasses import dataclass
import numpy as np

from .dynamics import collides, propagate_vehicle
from .models import Action, VehicleState, WorldState


@dataclass
class SimulatorConfig:
    dt: float = 0.1
    max_steps: int = 300
    max_speed: float = 30.0
    max_lateral_speed: float = 8.0
    max_vertical_speed: float = 8.0
    max_acceleration: float = 4.0
    collision_radius: float = 2.0
    fuel_cost: float = 1.0
    goal_x: float = 80.0
    y_min: float = -10.0
    y_max: float = 10.0


class ContinuousRoadsterSimulator:
    """Advances the true continuous state given both vehicles' actions."""

    def __init__(self, config: SimulatorConfig | None = None):
        self.config = config or SimulatorConfig()
        self.world: WorldState | None = None
        self.steps = 0
        self.goal_y = 0.0
        self.goal_z = 0.0

    def reset(
        self,
        world: WorldState | None = None,
        rng: np.random.Generator | None = None,
        randomize: bool = False,
    ) -> WorldState:
        self.steps = 0
        if world is not None:
            self.world = world
        elif randomize:
            if rng is None:
                rng = np.random.default_rng()
            self.world = self._sample_world(rng)
        else:
            self.world = WorldState(
            ego=VehicleState(np.array([-80., 0., 0.], dtype=np.float32), np.array([15., 0., 0.], dtype=np.float32), 100.),
            adversary=VehicleState(np.array([80., 0., 0.], dtype=np.float32), np.array([-15., 0., 0.], dtype=np.float32), 100.),
            adversary_type=0,
            )
        self.goal_y = float(self.world.ego.position[1])
        self.goal_z = float(self.world.ego.position[2])
        return deepcopy(self.world)

    @property
    def goal_position(self) -> np.ndarray:
        return np.array([self.config.goal_x, self.goal_y, self.goal_z], dtype=np.float32)

    @staticmethod
    def _sample_world(rng: np.random.Generator) -> WorldState:
        """Sample a valid head-on encounter for training."""
        actor_x = rng.uniform(-100.0, -60.0)
        adversary_x = rng.uniform(60.0, 100.0)
        actor_y = rng.choice(np.array([-4.0, 0.0, 4.0])) + rng.uniform(-0.5, 0.5)
        adversary_y = rng.choice(np.array([-4.0, 0.0, 4.0])) + rng.uniform(-0.5, 0.5)

        actor_velocity = np.array([
            rng.uniform(10.0, 22.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-0.5, 0.5),
        ], dtype=np.float32)
        adversary_velocity = np.array([
            rng.uniform(-22.0, -10.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-0.5, 0.5),
        ], dtype=np.float32)
        return WorldState(
            ego=VehicleState(np.array([actor_x, actor_y, 0.0], dtype=np.float32), actor_velocity, rng.uniform(75.0, 100.0)),
            adversary=VehicleState(np.array([adversary_x, adversary_y, 0.0], dtype=np.float32), adversary_velocity, rng.uniform(75.0, 100.0)),
            adversary_type=0,
        )

    def step(self, actor_action: Action, adversary_action: Action) -> dict:
        if self.world is None:
            raise RuntimeError("Call reset() before step().")
        actor_action = self._clip(actor_action)
        adversary_action = self._clip(adversary_action)
        c = self.config
        self.world.ego = propagate_vehicle(self.world.ego, actor_action, c.dt, c.max_speed, c.max_lateral_speed, c.max_vertical_speed, c.fuel_cost)
        self.world.adversary = propagate_vehicle(self.world.adversary, adversary_action, c.dt, c.max_speed, c.max_lateral_speed, c.max_vertical_speed, c.fuel_cost)
        self.steps += 1
        collision = collides(self.world.ego, self.world.adversary, c.collision_radius)
        reached_goal = self.world.ego.position[0] >= c.goal_x
        out_of_bounds = not (c.y_min <= self.world.ego.position[1] <= c.y_max)
        return {
            "world": deepcopy(self.world),
            "actor_action": actor_action.acceleration.copy(),
            "adversary_action": adversary_action.acceleration.copy(),
            "collision": collision,
            "passed": reached_goal,
            "reached_goal": reached_goal,
            "out_of_bounds": out_of_bounds,
            "terminated": collision or reached_goal or out_of_bounds,
            "truncated": self.steps >= c.max_steps,
            "distance": float(np.linalg.norm(self.world.ego.position - self.world.adversary.position)),
            "goal_position": self.goal_position.copy(),
            "goal_distance": float(np.linalg.norm(self.world.ego.position - self.goal_position)),
            "goal_lateral_error": float(abs(self.world.ego.position[1] - self.goal_y)),
        }

    def _clip(self, action: Action) -> Action:
        acceleration = np.clip(np.asarray(action.acceleration, dtype=np.float32), -self.config.max_acceleration, self.config.max_acceleration)
        acceleration[2] = max(0.0, acceleration[2])
        return Action(acceleration)
