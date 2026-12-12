"""Adapter exposing target operations without leaking Webots node APIs."""
from typing import Any, Sequence

import numpy as np


class LocationTargetNode:
    """Webots adapter for a target DEF node."""

    def __init__(self, node: Any) -> None:
        if node is None:
            raise ValueError("The Webots target node was not found.")
        self._node = node
        self._height = node.getField("height")
        self._radius = node.getField("radius")
        self._translation = node.getField("translation")

    @property
    def position(self) -> np.ndarray:
        return np.asarray(self._translation.getSFVec3f(), dtype=float)

    @position.setter
    def position(self, value: Sequence[float]) -> None:
        self._translation.setSFVec3f(list(value))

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

    def restart_controller(self) -> None:
        """Restart the target controller, if one is attached."""
        self._node.restartController()
