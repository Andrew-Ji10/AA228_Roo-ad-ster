"""Base interface shared by scripted and trainable policies."""

from abc import ABC, abstractmethod
from typing import Any

from ..models import Action, Observation


class Policy(ABC):
    def reset(self, seed: int | None = None) -> None:
        """Reset episode-specific policy state."""

    @abstractmethod
    def act(self, observation: Observation) -> Action:
        """Choose an action from an observation."""

    def update(self, transition: dict[str, Any]) -> None:
        """Optional learning hook for trainable policies."""

