"""Reward model from the project spec.

r_t = -smoothness_weight * (||a_t|| / 1G)^2                     * dt
      -propellant_weight * (propellant burned this step)
      -landing_weight    * v_impact^2   [on the step the ego touches down]
      -clearance_weight  * max(0, clearance_distance - d_min)^2 * dt
                         (d_min = closest approach to the opponent within the step)
      -lateral_weight * ((y_t - y_nom)^2 + (z_t - z_nom)^2)     * dt
      -speed_weight   * (vx_t - vx_0)^2                         * dt
      -collision_penalty     [on collision]
      -out_of_bounds_penalty [on leaving the corridor]

The nominal trajectory is the ego's starting path p_nom(t) = p_0 + v_0 t.
Cross-track error (y, z) is measured against it directly. Along-track error is
measured as speed loss/gain rather than position lag: a squared position lag
grows without bound after braking (1 s at 1G with no catch-up costs ~40x the
collision penalty), which would make crashing out cheaper than falling behind.
The speed term still makes braking or speeding up cost something, so stopping
in lane is not a free escape. Weights are per second so they do not depend on
dt.

Smoothness (what passengers feel as changes in motion) is charged on the
acceleration the command actually produced, net of gravity, so components the
ground cancels (pushing down while driving) are not charged. Falling (net -1G)
is rough; a steady hover (net 0) is smooth. Resource use is a separate term:
hovering and jumping are paid for by the propellant term, not smoothness.

A touchdown removes the downward velocity in a single step, which the
smoothness term never sees (it only sees the -1G fall before it). The landing
term charges for that jolt once, on the impact speed, so it does not depend
on dt. The agent can soften a landing by thrusting, at a propellant cost.
"""

from dataclasses import dataclass
import numpy as np

from .models import WorldState


@dataclass
class RewardConfig:
    smoothness_weight: float = 1.0       # per second at 1G of net acceleration
    # Per unit of propellant (60 in a full tank). A full jump burns ~16 units
    # (~-48), so jumping costs more than a swerve-and-return (~-20) and is
    # worth it only when swerving is not safe. At 1.0, SAC wasted whole tanks
    # on useless 0.5 m hops; the cost was too small to learn from.
    propellant_weight: float = 3.0
    # Per (m/s)^2 of downward speed at touchdown. Landing at the 8 m/s vertical
    # speed cap costs 16; a 2 m/s touchdown costs 1.
    landing_weight: float = 0.25
    lateral_weight: float = 0.5          # per m^2 per second
    speed_weight: float = 0.05           # per (m/s)^2 of x-speed error per second
    collision_penalty: float = 1000.0
    # Must stay large: per-step costs are all negative, so a cheap exit would
    # let the agent "escape" ongoing deviation costs by leaving the corridor.
    out_of_bounds_penalty: float = 1000.0
    # Near-miss cost: per second spent closer than clearance_distance (2x the 2 m
    # collision radius), quadratic in the intrusion. At 30 m/s closing speed a pass
    # at 3 m costs ~6, at 2.5 m ~12, at 2.1 m ~24 (vs -1000 for a collision).
    clearance_weight: float = 50.0
    clearance_distance: float = 4.0


class RewardModel:
    def __init__(self, config: RewardConfig | None = None, gravity: float = 9.81):
        self.config = config or RewardConfig()
        self.gravity = gravity
        self.initial_position: np.ndarray | None = None
        self.initial_velocity: np.ndarray | None = None
        self.previous_fuel = 0.0

    def reset(self, world: WorldState) -> None:
        self.initial_position = world.ego.position.astype(np.float64).copy()
        self.initial_velocity = world.ego.velocity.astype(np.float64).copy()
        self.previous_fuel = float(world.ego.fuel)

    def nominal_position(self, time: float) -> np.ndarray:
        if self.initial_position is None:
            raise RuntimeError("Call reset() before using the reward model.")
        return self.initial_position + self.initial_velocity * time

    def __call__(
        self,
        world: WorldState,
        acceleration: np.ndarray,
        time: float,
        dt: float,
        collision: bool,
        out_of_bounds: bool,
        landing_speed: float = 0.0,
        min_distance: float = float("inf"),
    ) -> tuple[float, dict[str, float]]:
        c = self.config
        error = world.ego.position.astype(np.float64) - self.nominal_position(time)
        speed_error = float(world.ego.velocity[0]) - float(self.initial_velocity[0])
        acceleration_g = float(np.linalg.norm(acceleration)) / self.gravity
        propellant_used = max(0.0, self.previous_fuel - float(world.ego.fuel))
        self.previous_fuel = float(world.ego.fuel)
        terms = {
            "smoothness": -c.smoothness_weight * acceleration_g**2 * dt,
            "propellant": -c.propellant_weight * propellant_used,
            "landing": -c.landing_weight * landing_speed**2,
            "clearance": -c.clearance_weight * max(0.0, c.clearance_distance - min_distance) ** 2 * dt,
            "lateral_deviation": -c.lateral_weight * float(error[1] ** 2 + error[2] ** 2) * dt,
            "speed_deviation": -c.speed_weight * speed_error**2 * dt,
            "collision": -c.collision_penalty if collision else 0.0,
            "out_of_bounds": -c.out_of_bounds_penalty if out_of_bounds else 0.0,
        }
        return float(sum(terms.values())), terms
