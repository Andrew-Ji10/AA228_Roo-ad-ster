"""Scripted policies for debugging and evaluation."""

from collections import deque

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


class RandomDodgePolicy(Policy):
    """Spec's "Random" adversary: dodge in a random direction.

    At reset it picks a lateral direction (world +y or -y) and a trigger
    distance. Once the observed separation drops below the trigger, it moves
    ``dodge_offset`` meters from its starting lane in that direction and
    holds there.
    """

    def __init__(
        self,
        seed: int | None = None,
        dodge_offset: float = 5.0,
        trigger_range: tuple[float, float] = (30.0, 70.0),
        position_gain: float = 0.8,
        velocity_gain: float = 1.2,
    ):
        self.dodge_offset = dodge_offset
        self.trigger_range = trigger_range
        self.position_gain = position_gain
        self.velocity_gain = velocity_gain
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.direction = float(self.rng.choice([-1.0, 1.0]))
        self.trigger_distance = float(self.rng.uniform(*self.trigger_range))
        self.start_y: float | None = None
        self.dodging = False

    def act(self, observation: Observation) -> Action:
        if self.start_y is None:
            self.start_y = float(observation.ego_position[1])
        separation = float(np.linalg.norm(observation.adversary_position - observation.ego_position))
        if separation <= self.trigger_distance:
            self.dodging = True
        if not self.dodging:
            return Action(np.zeros(3, dtype=np.float32))
        target_y = self.start_y + self.direction * self.dodge_offset
        ay = (
            self.position_gain * (target_y - observation.ego_position[1])
            - self.velocity_gain * observation.ego_velocity[1]
        )
        return Action(np.array([0.0, ay, 0.0], dtype=np.float32))


class AdversarialPolicy(Policy):
    """Spec's "Adversarial" adversary: dodge the same way the agent does.

    Steers (world frame) toward the other car's lateral position as it was
    ``reaction_delay_steps`` steps ago, so a late enough maneuver cannot be
    matched. It does not jump. The observation passed in is the adversary's
    own view: ``ego_*`` is the adversary itself, ``adversary_*`` is the agent.
    """

    def __init__(
        self,
        reaction_delay_steps: int = 5,
        position_gain: float = 1.5,
        velocity_gain: float = 1.5,
    ):
        self.reaction_delay_steps = reaction_delay_steps
        self.position_gain = position_gain
        self.velocity_gain = velocity_gain
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        self._target_history: deque[float] = deque(maxlen=self.reaction_delay_steps + 1)

    def act(self, observation: Observation) -> Action:
        self._target_history.append(float(observation.adversary_position[1]))
        delayed_target_y = self._target_history[0]
        ay = (
            self.position_gain * (delayed_target_y - observation.ego_position[1])
            - self.velocity_gain * observation.ego_velocity[1]
        )
        return Action(np.array([0.0, ay, 0.0], dtype=np.float32))


ADVERSARY_TYPES = ("straight", "random", "adversarial")


def make_adversary_policy(adversary_type: str, seed: int | None = None) -> Policy:
    """Build the heuristic adversary for a hidden type from ``ADVERSARY_TYPES``."""
    if adversary_type == "straight":
        return StraightPolicy()
    if adversary_type == "random":
        return RandomDodgePolicy(seed=seed)
    if adversary_type == "adversarial":
        return AdversarialPolicy()
    raise ValueError(f"unknown adversary type {adversary_type!r}; expected one of {ADVERSARY_TYPES}")


class SwerveWhenClosePolicy(Policy):
    """Spec's deterministic heuristic baseline for the ego car.

    Cruise in the starting lane; once the observed adversary is within
    ``trigger_distance``, dodge ``dodge_offset`` meters sideways from the
    starting lane (negative = world -y, i.e. right for an ego moving +x);
    once the adversary is observed at least ``pass_margin`` meters behind,
    steer back to the starting lane.
    """

    def __init__(
        self,
        trigger_distance: float = 60.0,
        dodge_offset: float = -5.0,
        pass_margin: float = 5.0,
        lateral_acceleration_limit: float = 2.0,
        position_gain: float = 0.8,
        velocity_gain: float = 1.2,
    ):
        self.trigger_distance = trigger_distance
        self.dodge_offset = dodge_offset
        self.pass_margin = pass_margin
        self.lateral_acceleration_limit = lateral_acceleration_limit
        self.position_gain = position_gain
        self.velocity_gain = velocity_gain
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        self.phase = "cruise"  # cruise -> dodge -> return
        self.start_y: float | None = None

    def act(self, observation: Observation) -> Action:
        if self.start_y is None:
            self.start_y = float(observation.ego_position[1])
        relative_position = observation.adversary_position - observation.ego_position
        observed_distance = float(np.linalg.norm(relative_position))

        if self.phase == "cruise" and observed_distance <= self.trigger_distance:
            self.phase = "dodge"
        if self.phase == "dodge" and relative_position[0] <= -self.pass_margin:
            self.phase = "return"

        if self.phase == "cruise":
            return Action(np.zeros(3, dtype=np.float32))
        target_y = self.start_y + (self.dodge_offset if self.phase == "dodge" else 0.0)
        lateral_acceleration = (
            self.position_gain * (target_y - observation.ego_position[1])
            - self.velocity_gain * observation.ego_velocity[1]
        )
        lateral_acceleration = float(np.clip(
            lateral_acceleration,
            -self.lateral_acceleration_limit,
            self.lateral_acceleration_limit,
        ))
        return Action(np.array([0.0, lateral_acceleration, 0.0], dtype=np.float32))
