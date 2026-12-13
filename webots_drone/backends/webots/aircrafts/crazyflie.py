"""Webots Crazyflie aircraft implementation."""

import numpy as np

from webots_drone.backends import ControlType
from .aircraft_node import AircraftNode


class Crazyflie(AircraftNode):
    """Webots Crazyflie aircraft implementation."""

    # Control configuration
    CONTROL_RANGES = (0.5, 0.5, 72.0, 0.5)
    ACTION_LIMITS = (
        tuple(-value for value in CONTROL_RANGES),
        CONTROL_RANGES,
    )
    CONTROL_TYPE = ControlType.VELOCITY

    # Image configuration
    IMAGE_DIM = (324, 324, 4)

    # Aircraft geometry
    AIRCRAFT_SIZE = np.array([0.03, 0.05])

    # Default state representation
    STATE_KEYS = (
        "imu",
        "gyro",
        "gps_pos",
        "gps_vel",
    )

    def take_off(self, height: float = 1.0) -> None:
        """Execute the original Crazyflie velocity-based takeoff."""
        if height <= 0.0:
            raise ValueError("Takeoff height must be positive.")

        velocity = [0.0, 0.0, 0.0, self.ACTION_LIMITS[1][3]]
        drone_altitude = 0.0
        current_height = lambda : self.get_data()['gps_pos'][2]

        # send action commands
        while drone_altitude < height:
            self.send_action(velocity)
            drone_altitude += (
                velocity[3] * self._timestep / 1000.0
            )

        # wait for altitude
        while current_height() < height:
            self.send_action([0.0, 0.0, 0.0, 0.0])
