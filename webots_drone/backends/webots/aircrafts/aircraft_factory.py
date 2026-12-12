from enum import Enum
from typing import Any, Dict, Type

from .aircraft_node import AircraftNode
from .mavic import Mavic
from .crazyflie import Crazyflie


class AircraftType(str, Enum):
    MAVIC = "mavic"
    CRAZYFLIE = "crazyflie"


class AircraftFactory:
    """Factory for Webots aircraft implementations."""

    AIRCRAFT = {
        AircraftType.MAVIC: Mavic,
        AircraftType.CRAZYFLIE: Crazyflie,
    }

    @classmethod
    def create(
        cls,
        aircraft_type: AircraftType,
        **kwargs: Any,
    ) -> AircraftNode:
        try:
            aircraft_class = cls.AIRCRAFT[AircraftType(aircraft_type)]
        except (ValueError, KeyError) as exc:
            raise ValueError(
                f"Unsupported aircraft type: {aircraft_type!r}"
            ) from exc

        return aircraft_class(**kwargs)
