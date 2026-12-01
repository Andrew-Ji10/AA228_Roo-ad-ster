"""Simple translation-only vehicle dynamics."""

import numpy as np

from .models import Action, VehicleState


def propagate_vehicle(
    state: VehicleState,
    action: Action,
    dt: float,
    max_speed: float,
    max_lateral_speed: float,
    max_vertical_speed: float,
    fuel_cost: float,
) -> VehicleState:
    """Advance one vehicle using bounded translational acceleration.

    The vehicle cannot rotate or reverse. Vertical thrust is upward-only.
    """
    acceleration = np.asarray(action.acceleration, dtype=np.float32)
    acceleration = acceleration.copy()
    acceleration[2] = max(0.0, acceleration[2])

    velocity = state.velocity + acceleration * dt
    # Both vehicles share the same world x-axis, so the adversary may have
    # negative longitudinal velocity while approaching the actor.
    velocity[0] = np.clip(velocity[0], -max_speed, max_speed)
    velocity[1] = np.clip(velocity[1], -max_lateral_speed, max_lateral_speed)
    velocity[2] = np.clip(velocity[2], -max_vertical_speed, max_vertical_speed)

    position = state.position + velocity * dt
    fuel_used = fuel_cost * float(np.linalg.norm(acceleration)) * dt

    return VehicleState(
        position=position.astype(np.float32),
        velocity=velocity.astype(np.float32),
        fuel=max(0.0, state.fuel - fuel_used),
    )


def collides(ego: VehicleState, adversary: VehicleState, collision_radius: float) -> bool:
    distance = np.linalg.norm(ego.position - adversary.position)
    return bool(distance <= collision_radius)

