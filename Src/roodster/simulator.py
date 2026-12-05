"""Continuous ground-truth simulator."""

from copy import deepcopy
from dataclasses import dataclass
import numpy as np

from .dynamics import clip_acceleration, is_grounded, propagate_vehicle, swept_min_distance
from .models import Action, VehicleState, WorldState

GRAVITY = 9.81


@dataclass
class SimulatorConfig:
    dt: float = 0.1
    max_steps: int = 300
    max_speed: float = 30.0
    max_lateral_speed: float = 8.0
    max_vertical_speed: float = 8.0
    gravity: float = GRAVITY
    max_acceleration: float = GRAVITY  # 1G cap on commanded net acceleration (excl. gravity)
    collision_radius: float = 2.0
    # Propellant per (m/s^2 of rocket thrust * s). With 60 units the car can
    # hover for ~6 s, or make two or three full jumps (a 1G-up, ~0.8 s burn
    # reaches ~6-7 m and uses ~16 units).
    fuel_cost: float = 1.0
    initial_fuel: float = 60.0
    # 200 x 25 x 25 m corridor (length x width x height).
    x_min: float = -100.0
    x_max: float = 100.0
    y_min: float = -12.5
    y_max: float = 12.5
    z_max: float = 25.0


class ContinuousRoadsterSimulator:
    """Advances the true continuous state given both vehicles' actions."""

    def __init__(self, config: SimulatorConfig | None = None):
        self.config = config or SimulatorConfig()
        self.world: WorldState | None = None
        self.steps = 0

    def reset(
        self,
        world: WorldState | None = None,
        rng: np.random.Generator | None = None,
        randomize: bool = False,
        adversary_type: int = 0,
    ) -> WorldState:
        self.steps = 0
        fuel = self.config.initial_fuel
        if world is not None:
            self.world = deepcopy(world)
        elif randomize:
            if rng is None:
                rng = np.random.default_rng()
            self.world = self._sample_world(rng, fuel, adversary_type)
        else:
            self.world = WorldState(
                ego=VehicleState(np.array([-80., 0., 0.], dtype=np.float32), np.array([15., 0., 0.], dtype=np.float32), fuel),
                adversary=VehicleState(np.array([80., 0., 0.], dtype=np.float32), np.array([-15., 0., 0.], dtype=np.float32), fuel),
                adversary_type=adversary_type,
            )
        return deepcopy(self.world)

    @staticmethod
    def _sample_world(rng: np.random.Generator, fuel: float, adversary_type: int) -> WorldState:
        """Sample a head-on encounter on the ground, moving straight along x."""
        actor_x = rng.uniform(-100.0, -60.0)
        adversary_x = rng.uniform(60.0, 100.0)
        actor_y = rng.choice(np.array([-4.0, 0.0, 4.0])) + rng.uniform(-0.5, 0.5)
        adversary_y = rng.choice(np.array([-4.0, 0.0, 4.0])) + rng.uniform(-0.5, 0.5)
        actor_velocity = np.array([rng.uniform(10.0, 22.0), 0.0, 0.0], dtype=np.float32)
        adversary_velocity = np.array([rng.uniform(-22.0, -10.0), 0.0, 0.0], dtype=np.float32)
        return WorldState(
            ego=VehicleState(np.array([actor_x, actor_y, 0.0], dtype=np.float32), actor_velocity, fuel),
            adversary=VehicleState(np.array([adversary_x, adversary_y, 0.0], dtype=np.float32), adversary_velocity, fuel),
            adversary_type=adversary_type,
        )

    @property
    def time(self) -> float:
        return self.steps * self.config.dt

    def step(self, actor_action: Action, adversary_action: Action) -> dict:
        if self.world is None:
            raise RuntimeError("Call reset() before step().")
        c = self.config
        actor_command = clip_acceleration(actor_action.acceleration, c.max_acceleration)
        adversary_command = clip_acceleration(adversary_action.acceleration, c.max_acceleration)
        limits = (c.dt, c.max_speed, c.max_lateral_speed, c.max_vertical_speed, c.fuel_cost, c.gravity)
        ego_before, adversary_before = self.world.ego.position.copy(), self.world.adversary.position.copy()
        self.world.ego, actor_net, actor_impact = propagate_vehicle(self.world.ego, actor_command, *limits)
        self.world.adversary, adversary_net, _ = propagate_vehicle(self.world.adversary, adversary_command, *limits)
        self.steps += 1

        ego_position = self.world.ego.position
        # Continuous check: closest approach anywhere within the step, not just at its end.
        min_distance = swept_min_distance(ego_before, adversary_before, ego_position, self.world.adversary.position)
        collision = bool(min_distance <= c.collision_radius)
        reached_end = bool(ego_position[0] >= c.x_max)
        # Includes backing out of the start of the track: reversing is allowed
        # (the speed term penalizes it) but must not let the agent flee forever.
        out_of_bounds = bool(
            ego_position[0] < c.x_min
            or not (c.y_min <= ego_position[1] <= c.y_max)
            or ego_position[2] > c.z_max
        )
        return {
            "world": deepcopy(self.world),
            "actor_action": actor_command.copy(),
            "adversary_action": adversary_command.copy(),
            "actor_net_acceleration": actor_net.copy(),
            "adversary_net_acceleration": adversary_net.copy(),
            "actor_landing_speed": actor_impact,
            "collision": collision,
            "reached_end": reached_end,
            "out_of_bounds": out_of_bounds,
            "airborne": not is_grounded(self.world.ego),
            "terminated": collision or reached_end or out_of_bounds,
            "truncated": self.steps >= c.max_steps,
            "distance": float(np.linalg.norm(ego_position - self.world.adversary.position)),
            "min_distance": min_distance,
        }
