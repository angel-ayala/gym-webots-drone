"""Webots target node and navigation target operations."""

from typing import Optional, Sequence, Tuple, Union, Any

import numpy as np

from webots_drone.utils import angle_90deg_offset
from webots_drone.utils import angle_inverse
from webots_drone.utils import compute_angle_diff
from webots_drone.utils import compute_distance
from webots_drone.utils import compute_orientation
from webots_drone.utils import compute_risk_distance


def _load_node_class() -> Any:
    """Import the Webots controller API using WEBOTS_HOME."""
    import os
    import sys

    webots_home = os.environ.get("WEBOTS_HOME")
    if webots_home:
        controller_path = os.path.join(
            webots_home, "lib", "controller", "python"
        )
        if controller_path not in sys.path:
            sys.path.append(controller_path)
    try:
        from controller import Node
    except ImportError as exc:
        raise ImportError(
            "Webots controller API could not be imported. Set WEBOTS_HOME "
            "and run this code from a Webots controller environment."
        ) from exc
    return Node


Node = _load_node_class()


class LocationTargetNode:
    """Webots adapter combining target node and navigation operations."""

    def __init__(
        self,
        node: Optional[Any],
        dimension: Tuple[Optional[float], Optional[float]] = (None, None),
        is_3d: bool = False,
        height_range: Tuple[float, float] = (2.0, 13.0),
        radius_range: Tuple[float, float] = (0.5, 3.0),
    ) -> None:
        if node is None:
            raise ValueError("The Webots target node was not found.")

        self._node = node
        if node is not None:
            self._height = node.getField("height")
            self._radius = node.getField("radius")
            self._translation = node.getField("translation")

        self.size_range = (height_range, radius_range)
        self.position = np.zeros(3, dtype=float)
        self.is_3d = is_3d
        self.np_random = np.random.RandomState()

        self.set_dimension(*dimension)

    @property
    def height(self) -> float:
        return float(self._height.getSFFloat())

    @height.setter
    def height(self, value: float) -> None:
        self._height.setSFFloat(float(value))

    @property
    def radius(self) -> float:
        return float(self._radius.getSFFloat())

    @radius.setter
    def radius(self, value: float) -> None:
        self._radius.setSFFloat(float(value))

    def seed(self, seed: Optional[int] = None) -> Optional[int]:
        """Set the target random number generator seed."""
        self.np_random = np.random.RandomState(seed)
        return seed

    def set_dimension(
        self,
        height: Optional[float] = None,
        radius: Optional[float] = None,
    ) -> Tuple[Sequence[float], float]:
        """Set target dimensions and update its Webots node."""
        if height is None:
            height = self.np_random.uniform(*self.size_range[0])
        if radius is None:
            radius = self.np_random.uniform(*self.size_range[1])

        self.height = height
        self.radius = radius

        self.dimension = [float(height), float(radius)]
        self.risk_distance = compute_risk_distance(*self.dimension)

        return self.dimension, self.risk_distance

    def get_random_position(self, area: np.ndarray) -> np.ndarray:
        """Generate a random target position within the flight area."""
        height, radius = self.dimension
        random_pos = np.zeros(3, dtype=float)

        x_range = [area[0, 0] + radius, area[1, 0] - radius]
        y_range = [area[0, 1] + radius, area[1, 1] - radius]

        random_pos[0] = self.np_random.uniform(*x_range)
        random_pos[1] = self.np_random.uniform(*y_range)

        if self.is_3d:
            half_height = height / 2.0
            z_range = [
                area[0, 2] + half_height,
                area[1, 2] - half_height,
            ]
            random_pos[2] = self.np_random.uniform(*z_range)

        return np.round(random_pos, 2)

    def set_position(self, position: Sequence[float]) -> np.ndarray:
        """Set the logical target position and update the Webots node."""
        target_pos = np.asarray(
            self._translation.getSFVec3f(), dtype=float
        )

        target_pos[:len(position)] = position

        if not self.is_3d:
            target_pos[2] = self.dimension[0] / 2.0

        self._translation.setSFVec3f(target_pos.tolist())
        self.position = np.asarray(position, dtype=float)

        return self.position

    def get_distance(self, reference: Sequence[float]) -> float:
        """Compute the distance between the reference and target."""
        return compute_distance(reference, self.position)

    def get_orientation(self, reference: Sequence[float]) -> float:
        """Compute the orientation from the reference to the target."""
        angle = compute_orientation(reference, self.position)
        return angle_inverse(angle_90deg_offset(angle))

    def get_height_diff(self, reference: Sequence[float]) -> float:
        """Compute the target height difference."""
        return round(self.position[2] - reference[2], 4)

    def get_elevation_angle(
        self,
        reference: Sequence[float],
        norm: bool = False,
    ) -> float:
        """Compute the elevation angle between reference and target."""
        horizontal_distance = compute_distance(
            self.position[:2], reference[:2]
        )
        delta_z = self.get_height_diff(reference)
        angle = np.arctan2(delta_z, horizontal_distance)

        if norm:
            angle /= np.pi / 2.0

        return float(angle)

    def get_orientation_diff(
        self,
        ref_position: Sequence[float],
        ref_orientation: float,
        norm: bool = False,
    ) -> float:
        """Compute the orientation difference to the target."""
        orientation = self.get_orientation(ref_position)
        return compute_angle_diff(ref_orientation, orientation, norm)

    def get_risk_distance(self, threshold: float = 0.0) -> float:
        """Return the target risk distance with an optional threshold."""
        return self.risk_distance + threshold

    def get_sensor_readings(
        self,
        ref_position: Sequence[float],
        ref_orientation: float,
        range_dist: float = 10.0,
    ) -> np.ndarray:
        """Compute directional sensor readings relative to the target."""
        pos_diff = np.subtract(ref_position, self.position)

        strength_xy = np.linalg.norm(pos_diff[:2]) / self.get_risk_distance()
        strength_xy = np.clip(1.0 - strength_xy / range_dist, 0.0, 1.0)

        strength_z = np.clip(
            np.linalg.norm(pos_diff[-1]) / range_dist, 0.0, 1.0
        )
        strength_z *= np.sign(pos_diff[-1])

        angle_diff = self.get_orientation_diff(
            ref_position, ref_orientation
        )
        pi_half = round(np.pi * 0.5, 6)
        angle_offset = np.abs(angle_diff / pi_half)

        front_middle = max(0.0, 1.0 - angle_offset) * strength_xy
        front_upper = max(0.0, front_middle - strength_z)
        front_bottom = max(0.0, front_middle + strength_z)
        back = max(0.0, angle_offset - 1.0) * strength_xy
        right = (
            1.0 - np.abs(compute_angle_diff(angle_diff, pi_half, True))
        ) * strength_xy
        left = (
            1.0 - np.abs(compute_angle_diff(angle_diff, -pi_half, True))
        ) * strength_xy

        return np.array([
            front_upper,
            front_middle,
            front_bottom,
            back,
            left,
            right,
        ]).round(3)

    def restart_controller(self) -> bool:
        """Restart the target controller if supported."""
        if self._node.getType() != Node.ROBOT:
            return False

        self._node.restartController()
        return True

    def __repr__(self) -> str:
        return (
            f"LocationTargetNode(pos=[x: {self.position[0]:.3f}, "
            f"y: {self.position[1]:.3f}, "
            f"z: {self.position[2]:.3f}], "
            f"dim=[h: {self.dimension[0]:.3f}, "
            f"r: {self.dimension[1]:.3f}], "
            f"is_3d={self.is_3d})"
        )
