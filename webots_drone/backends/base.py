"""Backend-independent interfaces."""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Sequence, Type
from enum import Enum

import numpy as np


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


class ControlType(Enum):
    """Supported aircraft control modes."""
    UNDEFINED = "undefined"
    ATTITUDE = "attitude"
    VELOCITY = "velocity"


class AircraftBase(ABC):
    """Abstract interface for aircraft implementations."""

    @property
    @abstractmethod
    def position(self) -> np.ndarray:
        """Return the aircraft position in world coordinates."""
        raise NotImplementedError

    @position.setter
    @abstractmethod
    def position(self, value: Any) -> None:
        """Set the aircraft position in world coordinates."""
        raise NotImplementedError

    @abstractmethod
    def take_off(self, height: float = 1.0) -> None:
        """Execute the aircraft takeoff procedure."""
        raise NotImplementedError

    @abstractmethod
    def read_data(self) -> None:
        """Update the aircraft telemetry."""
        raise NotImplementedError

    @abstractmethod
    def get_data(self) -> Dict[str, Any]:
        """Return the latest aircraft telemetry."""
        raise NotImplementedError

    @abstractmethod
    def reset_data(self) -> None:
        """Clear the aircraft telemetry."""
        raise NotImplementedError

    @abstractmethod
    def get_state(
        self,
        keys: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Return selected aircraft state information."""
        raise NotImplementedError

    @abstractmethod
    def send_action(self, action: np.ndarray) -> None:
        """Apply a control action to the aircraft."""
        raise NotImplementedError
