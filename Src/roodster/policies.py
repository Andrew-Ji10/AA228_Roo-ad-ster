"""Simple adversary policies used for initial testing."""

import numpy as np

from .models import Action, VehicleState


STRAIGHT = 0
BRAKE = 1
LEFT = 2
RIGHT = 3


def adversary_action(
    state: VehicleState,
    policy_type: int,
    lateral_acceleration: float = 1.0,
    brake_acceleration: float = 1.0,
) -> Action:
    """Return an adversary action; policy_type is hidden from the ego agent."""
    acceleration = np.zeros(3, dtype=np.float32)
    if policy_type == BRAKE:
        acceleration[0] = -brake_acceleration
    elif policy_type == LEFT:
        acceleration[1] = lateral_acceleration
    elif policy_type == RIGHT:
        acceleration[1] = -lateral_acceleration
    return Action(acceleration)

