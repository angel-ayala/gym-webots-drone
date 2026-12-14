"""Crazyflie navigation environment."""
from typing import Sequence, Tuple

from webots_drone.backends import AircraftBase, BackendBase
from webots_drone.tasks import PointGoalNavigation3D

from .drone_env import DroneEnv


class Crazyflie3DPointGoalEnv(DroneEnv):
    """Gymnasium environment for continuous Mavic navigation."""

    def __init__(
        self,
        time_limit_seconds: int = 60,
        max_no_action_seconds: int = 5,
        frame_skip: int = 6,
        goal_threshold: float = 0.25,
        init_altitude: float = 0.3,
        target_pos: float | int = 2,
        target_dim: list[float] = [0.05, 0.02],
        is_pixels: bool = False,
        flight_limits=[
            [-1.15, -1.15, 0.25],  # lower limits
            [ 1.15,  1.15, 2.0]  # higher limits
        ],
        render_mode=None,
        randomize_action_duration: bool = False,
    ):
        # Task configuration must exist before DroneEnv calls create_task().
        self._goal_threshold = goal_threshold
        self._target_pos = target_pos
        self._target_dim = target_dim
        self._flight_limits = flight_limits

        super().__init__(
            time_limit_seconds=time_limit_seconds,
            max_no_action_seconds=max_no_action_seconds,
            frame_skip=frame_skip,
            init_altitude=init_altitude,
            is_pixels=is_pixels,
            render_mode=render_mode,
            randomize_action_duration=randomize_action_duration,
        )

    def init_backend(self) -> Tuple[BackendBase, AircraftBase]:
        """Initialize the simulation and aircraft."""
        from webots_drone.backends.webots import WebotsBackend
        from webots_drone.backends.webots import AircraftType

        self.logger.info("Checking Webots connection...")
        backend = WebotsBackend()
        aircraft = backend.instance_aircraft(AircraftType.CRAZYFLIE)

        self.logger.info("Connected to Webot's Crazyflie")
        return backend, aircraft

    def get_reaction_intervals(self, frame_skip: int) -> Sequence:
        """Configure randomized action reaction intervals."""
        return [frame_skip - 1, frame_skip + 1]

    def create_task(self):
        """Create and return the point-goal navigation task."""
        return PointGoalNavigation3D(
            target=self.backend.instance_target(
                dimension=self._target_dim,
                is_3d=True
            ),
            goal_threshold=self._goal_threshold,
            target_pos=self._target_pos,
            target_dim=self._target_dim,
            flight_limits=self._flight_limits,
            max_no_action_steps=self._max_no_action_steps,
        )
