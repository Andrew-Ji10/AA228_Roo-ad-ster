"""Scripted policies for debugging and evaluation."""

import numpy as np

from ..models import Action, Observation
from .base import Policy


class FixedActionPolicy(Policy):
    def __init__(self, acceleration: np.ndarray | list[float]):
        self.acceleration = np.asarray(acceleration, dtype=np.float32)

    def act(self, observation: Observation) -> Action:
        return Action(self.acceleration.copy())


class StraightPolicy(FixedActionPolicy):
    def __init__(self):
        super().__init__([0.0, 0.0, 0.0])


class BrakePolicy(FixedActionPolicy):
    def __init__(self, acceleration: float = 1.0):
        super().__init__([-abs(acceleration), 0.0, 0.0])


class LeftPolicy(FixedActionPolicy):
    def __init__(self, acceleration: float = 1.0):
        super().__init__([0.0, abs(acceleration), 0.0])


class RightPolicy(FixedActionPolicy):
    def __init__(self, acceleration: float = 1.0):
        super().__init__([0.0, -abs(acceleration), 0.0])


class RandomPolicy(Policy):
    def __init__(self, acceleration: float = 1.0, seed: int | None = None):
        self.acceleration = abs(acceleration)
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def act(self, observation: Observation) -> Action:
        choice = self.rng.integers(0, 5)
        actions = np.zeros((5, 3), dtype=np.float32)
        actions[1, 0] = -self.acceleration
        actions[2, 1] = self.acceleration
        actions[3, 1] = -self.acceleration
        actions[4, 2] = self.acceleration
        return Action(actions[choice])


class AggressivePolicy(Policy):
    """Approach the actor quickly and steer toward its lateral position."""

    def __init__(self, longitudinal_acceleration: float = 1.5, lateral_acceleration: float = 2.0):
        self.longitudinal_acceleration = abs(longitudinal_acceleration)
        self.lateral_acceleration = abs(lateral_acceleration)

    def act(self, observation: Observation) -> Action:
        relative = observation.adversary_position - observation.ego_position
        lateral = np.clip(relative[1], -1.0, 1.0)
        return Action(np.array([
            -self.longitudinal_acceleration,
            -self.lateral_acceleration * lateral,
            0.0,
        ], dtype=np.float32))


class SwerveWhenClosePolicy(Policy):
    """Move toward the right lane once the observed adversary is close."""

    def __init__(
        self,
        trigger_distance: float = 60.0,
        target_lateral_position: float = -4.0,
        lateral_acceleration_limit: float = 2.0,
        position_gain: float = 0.8,
        velocity_gain: float = 1.2,
    ):
        self.trigger_distance = trigger_distance
        self.target_lateral_position = target_lateral_position
        self.lateral_acceleration_limit = lateral_acceleration_limit
        self.position_gain = position_gain
        self.velocity_gain = velocity_gain
        self.swerve_active = False

    def reset(self, seed: int | None = None) -> None:
        self.swerve_active = False

    def act(self, observation: Observation) -> Action:
        relative_position = observation.adversary_position - observation.ego_position
        observed_distance = float(np.linalg.norm(relative_position))

        if observed_distance <= self.trigger_distance:
            self.swerve_active = True

        if not self.swerve_active:
            return Action(np.zeros(3, dtype=np.float32))

        lateral_error = self.target_lateral_position - observation.ego_position[1]
        lateral_velocity = observation.ego_velocity[1]
        lateral_acceleration = (
            self.position_gain * lateral_error
            - self.velocity_gain * lateral_velocity
        )
        lateral_acceleration = float(np.clip(
            lateral_acceleration,
            -self.lateral_acceleration_limit,
            self.lateral_acceleration_limit,
        ))
        return Action(np.array([0.0, lateral_acceleration, 0.0], dtype=np.float32))

