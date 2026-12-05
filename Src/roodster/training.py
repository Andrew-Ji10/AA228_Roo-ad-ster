"""Shared training-environment contract and training utilities."""

import time
from typing import Any, Protocol

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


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


class TimeLimit(BaseCallback):
    """Stop training after ``max_minutes`` of wall-clock time."""

    def __init__(self, max_minutes: float):
        super().__init__()
        self.max_seconds = max_minutes * 60.0
        self.hit = False

    def _on_training_start(self) -> None:
        self.start = time.time()

    def _on_step(self) -> bool:
        if time.time() - self.start > self.max_seconds:
            self.hit = True
            print(f"  time limit reached after {self.num_timesteps} steps", flush=True)
            return False
        return True
