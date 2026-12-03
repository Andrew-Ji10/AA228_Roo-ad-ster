"""Shared training-environment contract."""

from typing import Any, Protocol
import numpy as np


class RoadsterTrainingEnv(Protocol):
    """Common API for continuous RL and future discrete planner adapters."""

    action_space: Any
    observation_space: Any

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        ...

    def step(self, action: np.ndarray):
        ...

    def close(self) -> None:
        ...

