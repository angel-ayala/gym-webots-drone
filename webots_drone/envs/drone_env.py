
"""Generic Gymnasium environment for Webots drones."""
from typing import Tuple, Sequence
from abc import ABC, abstractmethod

import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from webots_drone.backends import AircraftBase, BackendBase, ControlType
from webots_drone.tasks import NavigationTask
from webots_drone.logger import get_logger

from .preprocessor import seconds2steps
from .preprocessor import info2image
from .preprocessor import info2state


class DroneEnv(ABC, gym.Env):
    """Base Gymnasium environment for simulated drones."""

    metadata = {
        "render_modes": ["human", "rgb_array"],
    }

    def __init__(
        self,
        time_limit_seconds: float = 60.,
        max_no_action_seconds: float = 5.,
        frame_skip: int = 125,
        init_altitude: float = 25.,
        is_pixels: bool = True,
        render_mode: str | None = None,
        randomize_action_duration: bool = False,
    ):
        super().__init__()

        self.logger = get_logger(self.__class__.__name__)

        self.backend, self.aircraft = self.init_backend()

        # Action space
        self.action_space = spaces.Box(
            low=self.action_limits[0],
            high=self.action_limits[1],
            shape=(self.action_limits.shape[-1],),
            dtype=np.float32,
        )

        # Observation space
        self.is_pixels = is_pixels

        if self.is_pixels:
            self.obs_shape = (3, 84, 84)
            self.obs_type = np.uint8

            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=self.obs_shape,
                dtype=self.obs_type,
            )
        else:
            self.obs_shape = (12,)
            self.obs_type = np.float32

            self.observation_space = spaces.Box(
                low=float("-inf"),
                high=float("inf"),
                shape=self.obs_shape,
                dtype=self.obs_type,
            )

        # Environment configuration
        self.init_altitude = init_altitude
        self.render_mode = render_mode
        self.randomize_action_duration = randomize_action_duration

        self._max_episode_steps = seconds2steps(
            time_limit_seconds, 1, self.backend.timestep)

        self._max_no_action_steps = seconds2steps(
            max_no_action_seconds, 1, self.backend.timestep)

        self.frame_skip = frame_skip
        self._frame_inter = [
            value if value != 0 else 1
            for value in self.get_reaction_intervals(frame_skip)
        ]

        # Environment runtime variables
        self.init_runtime_vars()

        # Navigation task
        self.task = self.create_task()

        self._viewer_window = False

    # TODO: Implement AircraftBase for other backend compat
    def init_backend(self) -> Tuple[BackendBase, AircraftBase]:
        """Initialize the simulation and aircraft."""
        from webots_drone.backends.webots import WebotsBackend
        from webots_drone.backends.webots import AircraftType

        self.logger.info("Checking Webots connection...")
        backend = WebotsBackend()
        aircraft = backend.instance_aircraft(AircraftType.MAVIC)

        self.logger.info("Connected to Webot's Mavic 2 Pro")
        return backend, aircraft

    
    @abstractmethod
    def create_task(self) -> NavigationTask:
        """Create and return the navigation task."""
        raise NotImplementedError

    @property
    def action_limits(self) -> np.ndarray:
        """Return aircraft action limits."""
        return np.asarray(self.aircraft.ACTION_LIMITS)

    def get_reaction_intervals(self, frame_skip: int) -> Sequence:
        """Configure randomized action reaction intervals."""

        return [frame_skip - 5, frame_skip + 5]

    def init_runtime_vars(self) -> None:
        """Initialize environment runtime variables."""
        self._episode_steps = 0
        self.last_info = {}
        self.last_state = None

    def get_observation_2d(self, state_data, norm=False):
        return info2image(
            state_data,
            output_size=self.obs_shape[-1],
        )

    def get_observation_1d(self, state_data, norm=False):
        return info2state(state_data)

    def get_state(self):
        """Collect aircraft state and generate an observation."""
        state_data = self.aircraft.get_data()

        state_data["position_world"] = self.aircraft.position
        state_data["position_local"] = self.task.coordinate_frame.to_local(
            state_data["position_world"]
        )

        state_data.update(self.task.get_state())

        if self.is_pixels:
            observation = self.get_observation_2d(state_data)
        else:
            observation = self.get_observation_1d(state_data)

        return observation, state_data

    def constrain_action(self, action: Sequence[float]) -> Sequence[float]:
        return self.task.constrain_action(
            action, is_vel=self.aircraft.CONTROL_TYPE is ControlType.VELOCITY
        )

    def perform_action(self, action):
        """Execute an aircraft action and collect its state."""
        constrained = self.constrain_action(action)
        self.aircraft.send_action(constrained)
        observation, info = self.get_state()
        return observation, info

    def lift_uav(self):
        """Take off and initialize the aircraft."""
        _, info = self.get_state()
        self.logger.debug(f"[{info['timestamp']}] Drone's taking off...")
        self.aircraft.take_off(self.init_altitude)
        _, info = self.get_state()
        self.logger.debug(
            f"[{info['timestamp']}] Drone ready! "
            f"pos=[x: {info['position_world'][0]:.4f}, "
            f"y: {info['position_world'][1]:.4f}, "
            f"z: {info['position_world'][2]:.4f}]"
        )

    def seed(self, seed=None):
        """Seed environment and simulation random generators."""
        self.np_random, seed1 = gym.utils.seeding.np_random(seed)
        seed2 = (seed1 + 1) % 2**31
        self.backend.seed(seed2)
        self.task.seed(seed2)
        return [seed1, seed2]

    def reset(self, seed=None, options=None, **kwargs):
        """Reset the simulation and navigation task."""

        super().reset(seed=seed)

        if options is not None:
            kwargs.update(options)

        self.seed(seed)
        self.backend.reset()
        self.backend.play_fast()
        self.backend.sync()
        self.task.reset(**kwargs)
        self.lift_uav()
        self.init_runtime_vars()
        self.last_state, self.last_info = self.get_state()
        self.task.set_last_info(self.last_info)

        return self.last_state, self.last_info

    def step(self, action):
        """Perform one environment interaction."""

        reward = 0.
        terminated = False
        truncated = False

        if self.randomize_action_duration:
            step_length = self.np_random.integers(
                low=self._frame_inter[0],
                high=self._frame_inter[1],
                endpoint=True,
            )
        else:
            step_length = self.frame_skip

        for i in range(step_length):
            observation, info = self.perform_action(action)
            if self.task.is_terminated(info):
                terminated = True
                break

        # Update task-specific counters.
        info["last_step_length"] = i + 1

        # Compute task reward.
        reward, goal_reached = self.task.compute_reward(info)

        # Episode time limit.
        self._episode_steps += step_length

        if self._episode_steps >= self._max_episode_steps:
            truncated = True
            info["final"] = "TimeLimit"
            self.logger.info(f"[{info['timestamp']}] Final state, Time limit")

        # Goal completion.
        if goal_reached:
            reward += 10.
            truncated = True
            info["final"] = "GoalFound"
            self.logger.info(
                f"[{info['timestamp']}] Final state, Goal reached"
            )

        # Penalize task termination.
        if terminated:
            reward -= 2.

        self.last_state = observation
        self.last_info = info

        return (observation, reward, terminated, truncated, info)

    def render(self, mode=None):
        """Render the Webots camera image."""
        mode = mode or self.render_mode or "human"

        if mode == "rgb_array":
            return self.last_info["camera"]

        elif mode == "human":
            if "camera" in self.last_info:
                if not self._viewer_window:
                    cv2.namedWindow(
                        self.__class__.__name__,
                        cv2.WINDOW_NORMAL,
                    )
                    self._viewer_window = True

                cv2.imshow(self.__class__.__name__, self.last_info["camera"])
                cv2.waitKey(1)

            return self._viewer_window

        raise ValueError(f"Unsupported render mode: {mode}")

    def close(self):
        """Close the environment and simulation."""

        if self._viewer_window:
            cv2.destroyWindow(self.__class__.__name__)
            cv2.waitKey(1)
            self._viewer_window = False

        if self.backend is not None:
            self.backend.close()
