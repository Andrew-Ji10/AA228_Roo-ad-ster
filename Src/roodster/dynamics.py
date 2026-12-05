"""Translation-only vehicle dynamics with gravity, a ground plane and propellant.

The commanded action is the *net* acceleration the vehicle wants, excluding
gravity, capped at ``max_acceleration`` (1G) in magnitude:

- On the ground, horizontal acceleration comes from the tires and is free
  (battery is not modeled). The ground supplies the normal force.
- To leave the ground (positive commanded ``az``) or while airborne, rockets
  must supply ``a + g*z_hat``: the command plus gravity compensation. This
  burns propellant in proportion to thrust magnitude. A command of
  ``az = -g`` (with no horizontal component) is free fall and costs nothing.
- With insufficient propellant, the thrust is scaled down to what remains,
  so an empty vehicle falls at 1G.
"""

import numpy as np

from .models import VehicleState

UP = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def clip_acceleration(acceleration: np.ndarray, max_acceleration: float) -> np.ndarray:
    """Clip a commanded acceleration to a ball of radius ``max_acceleration``."""
    acceleration = np.asarray(acceleration, dtype=np.float32).copy()
    magnitude = float(np.linalg.norm(acceleration))
    if magnitude > max_acceleration:
        acceleration *= max_acceleration / magnitude
    return acceleration


def is_grounded(state: VehicleState) -> bool:
    return bool(state.position[2] <= 0.0 and state.velocity[2] <= 0.0)


def propagate_vehicle(
    state: VehicleState,
    acceleration: np.ndarray,
    dt: float,
    max_speed: float,
    max_lateral_speed: float,
    max_vertical_speed: float,
    fuel_cost: float,
    gravity: float,
) -> tuple[VehicleState, np.ndarray, float]:
    """Advance one vehicle by ``dt``.

    ``acceleration`` must already be clipped. Returns the next state, the net
    acceleration that was actually realized (which differs from the command
    when grounded or out of propellant), and the landing impact speed: the
    downward speed (m/s) the ground absorbed this step, 0 if it did not land.
    """
    command = np.asarray(acceleration, dtype=np.float32)
    fuel = float(state.fuel)

    if is_grounded(state) and command[2] <= 0.0:
        net = np.array([command[0], command[1], 0.0], dtype=np.float32)
    else:
        thrust = command + gravity * UP
        demand = fuel_cost * float(np.linalg.norm(thrust)) * dt
        if demand > fuel:
            thrust = thrust * (fuel / demand)
            fuel = 0.0
        else:
            fuel -= demand
        net = (thrust - gravity * UP).astype(np.float32)

    velocity = state.velocity + net * dt
    # Both vehicles share the same world x-axis, so the adversary may have
    # negative longitudinal velocity while approaching the actor.
    velocity[0] = np.clip(velocity[0], -max_speed, max_speed)
    velocity[1] = np.clip(velocity[1], -max_lateral_speed, max_lateral_speed)
    velocity[2] = np.clip(velocity[2], -max_vertical_speed, max_vertical_speed)

    position = state.position + velocity * dt
    impact_speed = 0.0
    if position[2] <= 0.0:
        position[2] = 0.0
        impact_speed = max(0.0, -float(velocity[2]))
        velocity[2] = max(0.0, float(velocity[2]))

    next_state = VehicleState(
        position=position.astype(np.float32),
        velocity=velocity.astype(np.float32),
        fuel=fuel,
        signal=state.signal,
    )
    return next_state, net, impact_speed


def collides(ego: VehicleState, adversary: VehicleState, collision_radius: float) -> bool:
    distance = np.linalg.norm(ego.position - adversary.position)
    return bool(distance <= collision_radius)


def swept_min_distance(ego_before, adversary_before, ego_after, adversary_after) -> float:
    """Closest approach during one step, assuming straight-line motion within it.

    Checking only the end-of-step distance misses fast passes: at closing speeds
    above ~40 m/s the cars move more than the 4 m collision diameter per 0.1 s.
    """
    r0 = np.asarray(ego_before, dtype=float) - np.asarray(adversary_before, dtype=float)
    r1 = np.asarray(ego_after, dtype=float) - np.asarray(adversary_after, dtype=float)
    d = r1 - r0
    dd = float(d @ d)
    t = float(np.clip(-(r0 @ d) / dd, 0.0, 1.0)) if dd > 0 else 0.0
    return float(np.linalg.norm(r0 + t * d))
