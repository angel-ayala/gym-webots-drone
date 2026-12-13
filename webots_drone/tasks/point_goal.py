
"""Point-goal navigation task."""

import copy
from typing import Any, Dict, Optional, Sequence

import numpy as np

from webots_drone.reward import compute_vector_reward
from webots_drone.utils import compute_distance
from webots_drone.utils import check_collision
from webots_drone.utils import check_flight_limits
from webots_drone.utils import check_flipped
from webots_drone.utils import check_near_object
from webots_drone.utils import check_target_distance
from webots_drone.utils import constrained_action

from .navigation_task import NavigationTask


class PointGoalNavigation2D(NavigationTask):
    """Navigation task using a virtual point-goal target."""

    def __init__(
        self,
        target: Any,
        goal_threshold: float = 5.,
        target_pos: int = 2,
        target_dim: list[float] = [7., 3.5],
        flight_limits: Optional[list[list[float]]] = None,
        max_no_action_steps: int = 625,
        position_tolerance: float = 0.003,
    ):
        super().__init__()
        self.vtarget = target

        self._goal_threshold = goal_threshold
        self._target_pos = target_pos
        self._target_dim = target_dim

        if flight_limits is None:
            flight_limits = [
                [-100., -100., 11.],
                [100., 100., 75.],
            ]

        self.flight_limits = np.asarray(flight_limits, dtype=float)

        xy_offset = self.flight_limits[:, :2].mean(axis=0).round(2)
        self.set_coordinate_frame(xy_offset)

        self.flight_limits[:, :2] -= xy_offset

        self.max_distance = compute_distance(*self.flight_limits)
        self.set_max_no_action_steps(max_no_action_steps, position_tolerance)

        self.sample_quadrants = []
        self.quadrants = self.create_quadrants()

        self.init_runtime_vars()

    def init_runtime_vars(self) -> None:
        """Initialize task-specific runtime variables."""
        self._risk_zone_steps = 0
        self._out_area_steps = 0
        self._zone_flags = [False, False, False]
        super().init_runtime_vars()

    def seed(self, seed: Optional[int] = None) -> Optional[int]:
        """Initialize the task random number generator."""
        super().seed(seed)
        self.vtarget.seed(seed)
        return seed
    
    def reset(self, **kwargs: Any) -> None:
        """Reset target placement and navigation state."""

        self.init_runtime_vars()

        self.set_target(
            position=kwargs.get("target_pos"),
            dimension=kwargs.get("target_dim"),
        )

    def create_quadrants(self) -> np.ndarray:
        """Generate the four possible target positions."""
        altitude = np.clip(
            self.vtarget.dimension[0] * 5,
            *self.flight_limits[:, -1],
        ) * 2

        quadrants = np.array([
            (self.flight_limits[0][0], self.flight_limits[1][1], altitude),
            (self.flight_limits[1][0], self.flight_limits[1][1], altitude),
            (self.flight_limits[1][0], self.flight_limits[0][1], altitude),
            (self.flight_limits[0][0], self.flight_limits[0][1], altitude),
        ])

        return np.round(quadrants / 2., 2)

    def get_target_quadrant(self, quadrant: int | None = None) -> np.ndarray:
        """Sample a target quadrant without replacement."""
        if self.np_random is None:
            raise ValueError("An RNG is required for quadrant selection.")

        if quadrant is None:
            if not self.sample_quadrants:
                self.sample_quadrants = list(range(len(self.quadrants)))
                self.np_random.shuffle(self.sample_quadrants)

            quadrant = self.sample_quadrants.pop(0)

        return copy.deepcopy(self.quadrants[quadrant])

    def set_target(self, position=None, dimension=None) -> None:
        """Set target position and dimensions."""

        tpos = self._target_pos if position is None else position

        if isinstance(tpos, (int, np.integer)) or tpos is None:
            tpos = self.get_target_quadrant(quadrant=tpos)

        local_position = np.asarray(tpos, dtype=float).copy()
        local_position = np.clip(
            local_position,
            self.flight_limits[0],
            self.flight_limits[1],
        )

        world_position = self.coordinate_frame.to_world(local_position.copy())
        tdim = self._target_dim if dimension is None else dimension

        self.vtarget.set_dimension(*tdim)
        self.vtarget.set_position(world_position)

        self.logger.info(str(self.vtarget))

    @property
    def goal_distance(self) -> float:
        """Return the goal-zone distance threshold."""
        return self.vtarget.get_risk_distance(self._goal_threshold / 2.)

    def distance2goal(self, position) -> float:
        """Calculate distance to the target."""
        return self.vtarget.get_distance(position)

    def check_zones(self, position) -> list[bool]:
        """Determine current navigation zones."""
        return check_target_distance(
            self.distance2goal(position),
            self.goal_distance,
            self._goal_threshold,
        )

    def constrain_action(
            self,
            action: Sequence[float],
            is_vel: bool = False
        ) -> Sequence[float]:
        """Constrain aircraft action according to flight limits."""
        return constrained_action(
            action,
            self._previous_info["position_local"],
            self._previous_info["north_rad"],
            self.flight_limits,
            is_vel=is_vel,
        )

    def update_risk_zone_counter(self, info) -> None:
        if self._zone_flags[0]:
            self._risk_zone_steps += 1
            self.logger.debug(
                f"[{info['timestamp']}] "
                f"InsideRiskZone {self._risk_zone_steps:02d} times"
            )
        else:
            self._risk_zone_steps = 0

    def update_out_area_counter(self, info) -> None:
        if any(
            check_flight_limits(info["position_local"], self.flight_limits)
        ):
            self._out_area_steps += 1
            self.logger.debug(
                f"[{info['timestamp']}] "
                f"OutFlightArea {self._out_area_steps:02d} times"
            )
        else:
            self._out_area_steps = 0

    @property
    def risk_zone_limit(self) -> bool:
        return self._risk_zone_steps > 1

    @property
    def out_area_limit(self) -> bool:
        return self._out_area_steps > 1

    def is_terminated(self, info: Dict[str, Any]) -> bool:
        """Evaluate aircraft safety and navigation termination."""

        # Update the current zone flags before evaluating termination.
        self._zone_flags = self.check_zones(info["position_world"])

        if self.no_action_limit:
            info["final"] = "NoAction"

        elif check_flipped(info["imu"], info["dist_sensors"]):
            info["final"] = "Flipped"

        elif self.distance2goal(info["position_world"]) > self.max_distance:
            info["final"] = "MaxDistance"

        elif self.risk_zone_limit:
            info["final"] = "InsideRiskZone"

        elif self.out_area_limit:
            info["final"] = "OutFlightArea"

        else:
            return False

        self.logger.info(f"[{info['timestamp']}] Final state, {info['final']}")

        return True

    def compute_penalization(self, info: Dict[str, Any]) -> float:
        """Calculate navigation and aircraft safety penalties."""

        near_object_threshold = [
            150 / 4000,  # front left
            150 / 4000,  # front right
            150 / 3200,  # rear top
            150 / 3200,  # rear bottom
            150 / 1000,  # left side
            150 / 1000,  # right side
            150 / 2200,  # down front
            150 / 2200,  # down back
            30 / 800  # top
        ]

        penalization = 0.
        reasons = []

        if any(check_near_object(
            info["dist_sensors"], near_object_threshold,
        )):
            penalization -= 1.
            reasons.append("ObjectNear")

        if any(check_collision(info["dist_sensors"])):
            penalization -= 2.
            reasons.append("Near2Collision")

        if self._out_area_steps > 0:
            penalization -= 2.
            reasons.append("OutFlightArea")

        if self._no_action_steps > 0:
            penalization -= 2.
            reasons.append("SamePosition")

        if self._zone_flags[0]:
            penalization -= 2.
            reasons.append("InsideRiskZone")

        if reasons:
            info["penalization"] = "|".join(reasons)

            self.logger.info(
                f"[{info['timestamp']}] "
                f"Penalty state, {info['penalization']}"
            )

        return penalization

    def compute_bonus(self, info) -> float:
        """Calculate navigation bonuses."""

        if self._zone_flags[1] and self._out_area_steps == 0:
            info["bonus"] = "InsideGoalZone"

            self.logger.info(
                f"[{info['timestamp']}] Bonus state, InsideGoalZone"
            )

            return 1.

        return 0.

    def compute_reward(self, info: Dict[str, Any]) -> tuple[float, bool]:
        """Calculate point-goal navigation reward."""
        # update counters
        self.update_risk_zone_counter(info)
        self.update_out_area_counter(info)
        if not self._zone_flags[1]:
            self.update_no_action_counter(info)

        info["bonus"] = "no"
        info["penalization"] = "no"
        info.setdefault("final", "no")

        if self._previous_info is None:
            previous = info
        else:
            previous = self._previous_info

        uav_pos_t = previous["position_world"]
        uav_pos_t1 = info["position_world"]
        uav_ori_t1 = info["north_rad"]
        
        delta_time = round(info['timestamp'] - previous['timestamp'], 6)

        penalty = self.compute_penalization(info)

        if penalty < 0:
            reward = penalty
            goal_reached = False
        else:
            reward, goal_reached = compute_vector_reward(
                self.vtarget,
                uav_pos_t,
                uav_pos_t1,
                uav_ori_t1,
                delta_time,
                goal_distance=self.goal_distance,
                distance_margin=self._goal_threshold,
            )

            goal_reached = goal_reached and self._out_area_steps == 0

        # Advance the reference state after calculating the transition.
        self._previous_info = dict(info)

        return reward, goal_reached

    def get_state(self) -> dict[str, Any]:
        """Return navigation-related state."""

        return {
            "target_position_world": self.vtarget.position.copy(),
            "target_position_local": self.coordinate_frame.to_local(
                self.vtarget.position
            ),
            "target_dim": self.vtarget.dimension,
            "goal_distance": self.goal_distance,
            "distance_to_goal": (
                self.distance2goal(self._previous_info["position_world"])
                if self._previous_info is not None
                else None
            ),
            "zone_flags": copy.copy(self._zone_flags),
            "no_action_steps": self._no_action_steps,
            "risk_zone_steps": self._risk_zone_steps,
            "out_area_steps": self._out_area_steps,
        }


class PointGoalNavigation3D(PointGoalNavigation2D):
    """3D point-goal navigation task."""

    def create_quadrants(self) -> np.ndarray:
        target_area = self.flight_limits.copy()

        target_area[0, :2] += 0.2
        target_area[1, :2] -= 0.2
        target_area[0, 2] += 0.25
        target_area[1, 2] -= 0.45

        target_area = target_area.round(2)
        area = np.linspace(target_area[0], target_area[1], 3)

        area_points = []

        for z in area[:, 2]:
            for x in area[:, 0]:
                for y in area[:, 1]:
                    if x == area[1, 0] and y == area[1, 1]:
                        continue

                    area_points.append([x, y, z])

        area_points = np.asarray(area_points)

        sorted_area_points = []

        for z in np.unique(area_points[:, 2]):
            level_points = area_points[area_points[:, 2] == z][:, :2]
            angles = np.arctan2(level_points[:, 1], level_points[:, 0])
            sorted_points = level_points[np.argsort(-angles)]

            sorted_area_points.extend(
                [np.append(point, z) for point in sorted_points]
            )

        return np.asarray(sorted_area_points)
