"""Action controllers for Gymnasium environment diagnostics."""

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np


class ActionController(ABC):
    """Base interface for selecting actions for a Gymnasium environment."""
    def __init__(self, env: Any):
        self.action_limits = env.unwrapped.aircraft.ACTION_LIMITS

    @abstractmethod
    def get_action(self, env: Any) -> Any:
        """Return the next action accepted by ``env.step()``."""

    def reset(self) -> None:
        """Reset controller state at the beginning of an episode."""

    @property
    def should_continue(self) -> bool:
        """Whether the controller allows execution to continue."""
        return True


class RandomController(ActionController):
    """Select actions by sampling the environment action space."""

    def get_action(self, env: Any) -> Any:
        return env.action_space.sample()


class ManualController(ActionController):
    """Translate Webots keyboard input into continuous environment actions.

    The expected action order is ``[roll, pitch, yaw, altitude]``. The
    controller maps the keyboard to the midpoint or corresponding bound of
    each action-space dimension, so it works with asymmetric Box bounds too.

    Pass an enabled Webots Keyboard instance to ``keyboard``. Keyboard
    initialization is intentionally left to the caller because the timestep
    and keyboard accessor are backend-specific.
    """

    def __init__(self, env: Any):
        from .webots_backend import print_control_keys, KEYBOARD_MAPPINGS
        super().__init__(env)

        print_control_keys()
        self.key_map = KEYBOARD_MAPPINGS[env.unwrapped.backend._aircraft_type]
        self.keyboard = env.unwrapped.backend.get_kb_capturer()
        self.keyboard.enable(env.unwrapped.backend.timestep)
        self._should_continue = True

    def get_action(self, env: Any) -> np.ndarray:
        """Read pending keyboard events and return a continuous Box action.

        Arrow keys control roll and pitch; A/D control yaw; W/S control
        altitude. Q requests exit and P requests a camera screenshot.
        """
        action, running, take_shot = self.key_map(
            self.keyboard, self.action_limits
        )
        self._should_continue = running

        return action

    def reset(self) -> None:
        """Reset controller state at the beginning of an episode."""
        self._should_continue = True

    @property
    def should_continue(self) -> bool:
        return self._should_continue


class PredefinedController(ActionController):
    """Execute predefined actions for a fixed number of repetitions.

    Edit ``self.actions`` to configure the sequence. Each entry contains an action
    and the number of consecutive environment steps for which it is applied.
    """

    def __init__(self, env: Any) -> None:
        super().__init__(env)

        self._index = 0
        self._repetition = 0
        self.actions_list = (
            (self.compose_action([1.0, 0.0, 0.0, 0.0]), 5),
            (self.compose_action([0.0, 1.0, 0.0, 0.0]), 5),
            (self.compose_action([-1.0, 0.0, 0.0, 0.0]), 5),
            (self.compose_action([0.0, -1.0, 0.0, 0.0]), 5),
            (self.compose_action([0.0, 0.0, 1.0, 0.0]), 5),
            (self.compose_action([0.0, 0.0, 0.0, 1.0]), 5),
            (self.compose_action([0.0, 0.0, -1.0, 0.0]), 5),
            (self.compose_action([0.0, 0.0, 0.0, -1.0]), 5),
        )
        self._validate_sequence()

    def compose_action(self, values: Sequence[float]) -> np.ndarray:
        """Scale normalized values from [-1, 1] to aircraft action limits."""
        values = np.asarray(values, dtype=np.float32)
        limits = np.asarray(self.action_limits, dtype=np.float32)

        if limits.shape[0] != 2 or values.shape != limits.shape[1:]:
            raise ValueError(
                f"Expected {limits.shape[1]} control values, got {values.size}."
            )

        if np.any((values < -1.0) | (values > 1.0)):
            raise ValueError("Input values must be in the range [-1, 1].")

        minimum, maximum = limits
        return minimum + (values + 1.0) * (maximum - minimum) / 2.0

    def _validate_sequence(self) -> None:
        """Validate the configured action/repetition pairs."""
        if not self.actions_list:
            raise ValueError("At least one predefined action is required.")

        for index, entry in enumerate(self.actions_list):
            if len(entry) != 2:
                raise ValueError(
                    f"Predefined entry {index} must contain an action and repetition count."
                )
            _, repetitions = entry
            if not isinstance(repetitions, int) or repetitions <= 0:
                raise ValueError(
                    f"Repetition count at index {index} must be a positive integer."
                )

    @property
    def should_continue(self) -> bool:
        """Whether any predefined actions remain to be executed."""
        return self._index < len(self.actions_list)

    def reset(self) -> None:
        self._index = 0
        self._repetition = 0

    def get_action(self, env: Any) -> np.ndarray:
        """Return the current action and advance its repetition counter.

        The final action is returned normally. The runner should check
        ``should_continue`` at the beginning of each loop iteration, before
        requesting the next action, and must not recheck it before stepping
        the environment with the action just returned.
        """
        if not self.should_continue:
            raise StopIteration("The predefined action sequence is exhausted.")

        action_values, repetitions = self.actions_list[self._index]
        action = np.asarray(action_values, dtype=env.action_space.dtype)
        if not env.action_space.contains(action):
            raise ValueError(
                f"Predefined action at index {self._index} is not valid "
                "for the environment action space."
            )

        self._repetition += 1
        if self._repetition >= repetitions:
            self._index += 1
            self._repetition = 0

        return action.copy()
