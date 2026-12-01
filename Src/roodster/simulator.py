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

    def reset(self, world: WorldState | None = None) -> WorldState:
        self.steps = 0
        self.world = world or WorldState(
            ego=VehicleState(np.array([-80., 0., 0.], dtype=np.float32), np.array([15., 0., 0.], dtype=np.float32), 100.),
            adversary=VehicleState(np.array([80., 0., 0.], dtype=np.float32), np.array([-15., 0., 0.], dtype=np.float32), 100.),
            adversary_type=0,
        )
        return deepcopy(self.world)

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
            "collision": collision,
            "passed": reached_goal,
            "reached_goal": reached_goal,
            "out_of_bounds": out_of_bounds,
            "terminated": collision or reached_goal or out_of_bounds,
            "truncated": self.steps >= c.max_steps,
            "distance": float(np.linalg.norm(self.world.ego.position - self.world.adversary.position)),
        }

    def _clip(self, action: Action) -> Action:
        acceleration = np.clip(np.asarray(action.acceleration, dtype=np.float32), -self.config.max_acceleration, self.config.max_acceleration)
        acceleration[2] = max(0.0, acceleration[2])
        return Action(acceleration)
