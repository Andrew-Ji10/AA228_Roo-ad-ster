"""Data containers for the Roadster POMDP."""

from dataclasses import dataclass
import numpy as np

Array = np.ndarray


@dataclass
class VehicleState:
    position: Array  # [x, y, z]
    velocity: Array  # [vx, vy, vz]
    fuel: float
    signal: int = 0  # 0=off, 1=left, 2=right, 3=up


@dataclass
class WorldState:
    ego: VehicleState
    adversary: VehicleState
    adversary_type: int  # Hidden from the ego agent.


@dataclass
class Action:
    """Commanded translational accelerations in m/s^2."""

    acceleration: Array  # [ax, ay, az]; az must be nonnegative.


@dataclass
class Observation:
    """What the ego agent receives; adversary measurements are noisy."""

    ego_position: Array
    ego_velocity: Array
    ego_fuel: float
    adversary_position: Array
    adversary_velocity: Array
    adversary_signal: int = 0
    time_remaining: float = 0.0  # seconds until the fixed episode horizon

