"""Adapter for Webots vehicle node, devices, and telemetry transport."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from webots_drone.utils import (
    decode_image,
    emitter_send_json,
    min_max_norm,
    receiver_get_json,
)


class AircraftNode(ABC):
    """Abstract interface for backend-specific aircraft implementations."""

    # Control configuration
    CONTROL_RANGES = ()
    ACTION_LIMITS = ((), ())
    CONTROL_TYPE = ""

    # Image configuration
    IMAGE_DIM = (240, 400, 4)

    # Aircraft geometry
    AIRCRAFT_SIZE = ()

    # Navigation configuration
    ALT_LIMITS = ()

    # Default state representation
    STATE_KEYS = (
        "orientation",
        "angular_velocity",
        "position",
        "speed",
    )

    def __init__(
        self,
        node: Any,
        emitter: Any,
        receiver: Any,
        timestep: int,
        supervisor: Optional[Any] = None,
    ) -> None:
        if node is None:
            raise ValueError("The Webots vehicle node was not found.")
        self._node = node
        self._emitter = emitter
        self._receiver = receiver
        self._timestep = int(timestep)
        self._image_shape = self.IMAGE_DIM
        self._supervisor = supervisor
        self._data: Dict[str, Any] = {}

    @abstractmethod
    def take_off(self, height: float = 1.0) -> None:
        """Execute the aircraft takeoff procedure."""
        raise NotImplementedError

    @property
    def position(self) -> np.ndarray:
        return np.asarray(
            self._node.getField("translation").getSFVec3f(), dtype=float
        )

    @position.setter
    def position(self, value: Any) -> None:
        self._node.getField("translation").setSFVec3f(list(value))

    def get_position(self) -> np.ndarray:
        return self.position

    def read_data(self) -> None:
        """Read and normalize one telemetry packet, if available."""
        uav_state, emitter_info = receiver_get_json(self._receiver)
        if not uav_state:
            return

        dist_sensors = []
        for sensor in uav_state["dist_sensors"].values():
            if sensor[2] == sensor[1] == sensor[0] == 0.0:
                continue
            dist_sensors.append(
                min_max_norm(
                    sensor[0], a=0, b=1, minx=sensor[1], maxx=sensor[2]
                )
            )

        image_data = uav_state["image"]
        if isinstance(image_data, str) and image_data == "NoImage":
            image = np.zeros(self._image_shape)
        else:
            image = decode_image(image_data)

        rc_position = (
            self._supervisor.getSelf().getPosition()
            if self._supervisor is not None
            else None
        )
        self._data = {
            "timestamp": uav_state["timestamp"],
            "orientation": uav_state["orientation"],
            "angular_velocity": uav_state["angular_velocity"],
            "position": uav_state["position"],
            "speed": uav_state["speed"],
            "north_rad": uav_state["north"],
            "dist_sensors": dist_sensors,
            "motors_vel": uav_state["motors_vel"],
            "image": image,
            "emitter": emitter_info,
            "rc_position": rc_position,
        }

    def get_data(self) -> Dict[str, Any]:
        return self._data.copy()

    def reset_data(self) -> None:
        self._data.clear()
        self._data = {} # ensure emptiness

    def get_state(
        self,
        keys: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Return selected aircraft state information."""
        state = self.get_data()
        selected_keys = keys if keys is not None else self.STATE_KEYS

        return {
            key: state[key]
            for key in selected_keys
        }

    def send_command(self, command: Dict[str, Any]) -> None:
        """Send a command, advance the simulation, and update telemetry."""
        if self._supervisor is None:
            raise RuntimeError("A Webots supervisor is required.")

        emitter_send_json(self._emitter, command)
        self._supervisor.do_step()
        self.read_data()

    def send_action(self, action: List[float]) -> None:
        """Clip and send an aircraft control command."""
        action = np.clip(action, *self.ACTION_LIMITS)

        self.send_command({
            self.CONTROL_TYPE: action.tolist(),
            "timestamp": self._supervisor.getTime(),
        })
