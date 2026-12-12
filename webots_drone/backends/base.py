"""Backend-independent simulation interface."""
from abc import ABC, abstractmethod
from typing import Any, Type


class BackendBase(ABC):
    """Infrastructure interface used by an environment."""

    @abstractmethod
    def instance_aircraft(self, aircraft_type: Type[Any], **kwargs: Any) -> Any:
        """Create and return an aircraft configured for this backend."""

    @abstractmethod
    def instance_target(self, target_class: Type[Any], **kwargs: Any) -> Any:
        """Create and return a target configured for this backend."""

    @abstractmethod
    def reset(self) -> None:
        """Reset the underlying simulation."""

    @abstractmethod
    def do_step(self) -> Any:
        """Advance the underlying simulation by one basic timestep."""

    @abstractmethod
    def close(self) -> None:
        """Release backend resources when supported."""
