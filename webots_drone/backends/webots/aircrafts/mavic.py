"""Webots Mavic aircraft implementation."""

import numpy as np

from webots_drone.backends import ControlType
from .aircraft_node import AircraftNode


class Mavic(AircraftNode):
    """Webots DJI Mavic aircraft implementation."""

    # Control configuration
    CONTROL_RANGES = (
        np.pi / 12.0,
        np.pi / 12.0,
        np.pi,
        5.0,
    )
    ACTION_LIMITS = (
        tuple(-value for value in CONTROL_RANGES),
        CONTROL_RANGES,
    )
    CONTROL_TYPE = ControlType.ATTITUDE

    # Image configuration
    IMAGE_DIM = (240, 400, 4)

    # Aircraft geometry
    AIRCRAFT_SIZE = np.array([0.15, 0.3])

    # Default state representation
    STATE_KEYS = (
        "orientation",
        "angular_velocity",
        "position",
        "speed",
    )

    def take_off(self, height: float = 1.0) -> None:
        """Execute the original Mavic takeoff procedure."""
        if height <= 0.0:
            raise ValueError("Takeoff height must be positive.")

        lift_action = [0.0, 0.0, 0.0, self.ACTION_LIMITS[1][3]]

        current_height = lambda : self.get_data()['gps_pos'][2]
        minimum_height = current_height() + 1.0

        while current_height() < minimum_height:
            self.send_action(lift_action)

        # hack: change vertical position to reduce take off waiting
        tpos = self.position
        tpos[2] = height - 0.1
        self.position = tpos.tolist()

        while current_height() < height:
            self.send_action(lift_action)

        self.send_action([0.0, 0.0, 0.0, 0.0])
