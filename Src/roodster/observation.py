"""Observation models for the partially observable simulator."""

from dataclasses import dataclass
import numpy as np

from .models import Observation, WorldState


@dataclass
class ObservationModel:
    """Generate policy-specific observations from the true world state.

    Position and velocity noise are Gaussian. Biases are sampled once per
    episode, so errors are correlated over time rather than independent at
    every step. Signals can be observed perfectly or corrupted with a given
    probability.
    """

    position_noise_std: float = 0.25
    velocity_noise_std: float = 0.15
    position_bias_std: float = 0.0
    velocity_bias_std: float = 0.0
    signal_error_probability: float = 0.0
    actor_has_noisy_sensors: bool = True
    adversary_has_noisy_sensors: bool = False

    def reset(self, rng: np.random.Generator) -> None:
        self._actor_position_bias = rng.normal(0.0, self.position_bias_std, 3)
        self._actor_velocity_bias = rng.normal(0.0, self.velocity_bias_std, 3)
        self._adversary_position_bias = rng.normal(0.0, self.position_bias_std, 3)
        self._adversary_velocity_bias = rng.normal(0.0, self.velocity_bias_std, 3)

    def observe_actor(self, world: WorldState, rng: np.random.Generator) -> Observation:
        return self._observe(
            ego=world.ego,
            other=world.adversary,
            rng=rng,
            noisy=self.actor_has_noisy_sensors,
            position_bias=self._actor_position_bias,
            velocity_bias=self._actor_velocity_bias,
        )

    def observe_adversary(self, world: WorldState, rng: np.random.Generator) -> Observation:
        return self._observe(
            ego=world.adversary,
            other=world.ego,
            rng=rng,
            noisy=self.adversary_has_noisy_sensors,
            position_bias=self._adversary_position_bias,
            velocity_bias=self._adversary_velocity_bias,
        )

    def _observe(self, ego, other, rng, noisy, position_bias, velocity_bias):
        if noisy:
            other_position = other.position + position_bias + rng.normal(0.0, self.position_noise_std, 3)
            other_velocity = other.velocity + velocity_bias + rng.normal(0.0, self.velocity_noise_std, 3)
        else:
            other_position = other.position.copy()
            other_velocity = other.velocity.copy()

        signal = other.signal
        if rng.random() < self.signal_error_probability:
            signal = int(rng.integers(0, 4))

        return Observation(
            ego_position=ego.position.copy(),
            ego_velocity=ego.velocity.copy(),
            ego_fuel=ego.fuel,
            adversary_position=other_position.astype(np.float32),
            adversary_velocity=other_velocity.astype(np.float32),
            adversary_signal=signal,
        )

