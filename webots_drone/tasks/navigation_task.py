"""Base class for navigation tasks."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Sequence

import numpy as np

from webots_drone.logger import get_logger
from webots_drone.utils import check_same_position
from webots_drone.envs.preprocessor import CoordinateFrame


class NavigationTask(ABC):
    """Base interface for reinforcement-learning navigation tasks."""
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.coordinate_frame = CoordinateFrame()
        self._max_no_action_steps = np.inf
        self._position_tolerance = 0.003
        self._no_action_steps = 0
        self._previous_info = None

    @abstractmethod
    def reset(self, rng: np.random.Generator, **kwargs: Any) -> None:
        """Reset the task and initialize its reference state."""
        raise NotImplementedError

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Return task-related state and navigation metrics."""
        raise NotImplementedError

    @abstractmethod
    def compute_reward(self, info: Dict[str, Any]) -> tuple[float, bool]:
        """Compute the reward associated with the current transition."""
        raise NotImplementedError

    @abstractmethod
    def is_terminated(self, info: Dict[str, Any]) -> bool:
        """Determine whether a task-specific terminal condition was reached."""
        raise NotImplementedError

    def seed(self, seed: Optional[int] = None) -> Optional[int]:
        """Initialize the task random number generator."""
        self.np_random = np.random.RandomState(seed)
        self._seed = seed
        return seed

    def constrain_action(
            self,
            action: Sequence[float],
            is_vel: bool = False
        ) -> Sequence[float]:
        """Return an unconstrained action by default."""
        return action

    def set_coordinate_frame(self, offset) -> None:
        """Configure the world/local coordinate transformation."""
        self.coordinate_frame = CoordinateFrame(offset)

    def init_runtime_vars(self) -> None:
        """Initialize task-specific runtime variables."""
        self._no_action_steps = 0
        self._previous_info = None

    def set_last_info(self, info: Dict[str, Any]) -> None:
        self._previous_info = dict(info)

    def set_max_no_action_steps(
        self,
        max_no_action_steps: int,
        position_tolerance: float = 0.003,
    ) -> None:
        """Configure the no-progress termination threshold."""
        if max_no_action_steps <= 0:
            raise ValueError("max_no_action_steps must be positive.")

        if position_tolerance < 0:
            raise ValueError("position_tolerance cannot be negative.")

        self._max_no_action_steps = max_no_action_steps
        self._position_tolerance = position_tolerance

    def update_no_action_counter(self, info: Dict[str, Any]) -> None:
        same_position = check_same_position(
            self._previous_info["position_world"],
            info["position_world"],
            thr=self._position_tolerance,
        )

        self._no_action_steps = (
            self._no_action_steps + info["last_step_length"]
            if same_position
            else 0
        )

    @property
    def no_action_limit(self) -> bool:
        return self._no_action_steps >= self._max_no_action_steps
