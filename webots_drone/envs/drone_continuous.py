#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 29 19:11:52 2020

@author: Angel Ayala <angel4ayala [at] gmail.com>
"""
import copy
import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding

from webots_drone.logger import get_logger
from webots_drone.reward import compute_vector_reward
from webots_drone.reward import compute_visual_reward
from webots_drone.utils import compute_distance
from webots_drone.utils import check_collision
from webots_drone.utils import check_flight_limits
from webots_drone.utils import check_flipped
from webots_drone.utils import check_near_object
from webots_drone.utils import check_same_position
from webots_drone.utils import check_target_distance
from webots_drone.utils import constrained_action

from .preprocessor import seconds2steps
from .preprocessor import info2image
from .preprocessor import info2state
from .preprocessor import CoordinateFrame


logger = get_logger(__name__)


class MavicEnvContinuous(gym.Env):
    """Gym enviroment to control the Fire scenario in the Webots simulator."""

    metadata = {
        'render_modes': ['human', 'rgb_array'],
    }

    def __init__(self, time_limit_seconds=60,  # 1 min
                 max_no_action_seconds=5,  # 5 sec
                 frame_skip=125,  # 1 sec
                 goal_threshold=5.,
                 init_altitude=25.,
                 target_pos=2,
                 target_dim=[7., 3.5],
                 is_pixels=True,
                 flight_limits: list[list[float]] = [
                     [-100, -100, 11],  # lower limits
                     [100, 100, 75]  # higher limits
                 ],
                randomize_action_duration: bool = False):

        self.init_sim()
        # Action space, the angles and altitud
        self.action_space = spaces.Box(low=self.action_limits[0],
                                       high=self.action_limits[1],
                                       shape=(self.action_limits.shape[-1], ),
                                       dtype=np.float32)
        # Observation space
        self.is_pixels = is_pixels
        if self.is_pixels:
            # Observation space, the drone's camera image
            self.obs_shape = (3, 84, 84)
            self.obs_type = np.uint8
            self.observation_space = spaces.Box(low=0,
                                                high=255,
                                                shape=self.obs_shape,
                                                dtype=self.obs_type)
        else:
            self.obs_shape = (12, )
            self.obs_type = np.float32
            self.observation_space = spaces.Box(low=float('-inf'),
                                                high=float('inf'),
                                                shape=self.obs_shape,
                                                dtype=self.obs_type)
        # runtime vars
        self.init_runtime_vars()
        self.frame_skip = frame_skip
        self.randomize_action_duration = randomize_action_duration
        self._max_episode_steps = seconds2steps(time_limit_seconds, 1,
                                                self.backend.timestep)
        self._max_no_action_steps = seconds2steps(max_no_action_seconds, 1,
                                                  self.backend.timestep)
        self.set_reaction_intervals(frame_skip)

        self._goal_threshold = goal_threshold
        self._target_pos = target_pos
        self._target_dim = target_dim
        self.init_altitude = init_altitude
        self.viewer = None
        # flight_limits and target discrete position
        self.flight_limits = np.asarray(flight_limits, dtype=float)
        self.xy_offset = self.flight_limits[:, :2].mean(axis=0).round(2)
        self.coordinate_frame = CoordinateFrame(self.xy_offset)
        self.flight_limits[:, :2] -= self.xy_offset
        self.sample_quadrants = []
        self.max_distance = compute_distance(*self.flight_limits)

        # VirtualTarget and possible positions
        self.vtarget = self.create_target(target_dim)
        self.quadrants = self.create_quadrants()

    def init_sim(self):
        from webots_drone.backends.webots import WebotsBackend
        from webots_drone.backends.webots import AircraftType
        # Simulation controller
        logger.info("Checking Webots connection...")
        self.backend = WebotsBackend()
        self.aircraft = self.backend.instance_aircraft(AircraftType.MAVIC)
        logger.info("Connected to Webot's Mavic 2 Pro")

    def create_quadrants(self):
        altitude = np.clip(self.vtarget.dimension[0] * 5, *self.flight_limits[:, -1]) * 2
        quadrants = np.array(
            [(self.flight_limits[0][0], self.flight_limits[1][1], altitude),
             (self.flight_limits[1][0], self.flight_limits[1][1], altitude),
             (self.flight_limits[1][0], self.flight_limits[0][1], altitude),
             (self.flight_limits[0][0], self.flight_limits[0][1], altitude)])
        quadrants /= 2.
        quadrants = np.round(quadrants, 2)
        return quadrants

    def set_reaction_intervals(self, frame_skip):
        self._frame_inter = [frame_skip - 5., frame_skip + 5.]

    def create_target(self, dimension=None):
        # virtualTarget
        return self.backend.instance_target(
            dimension=dimension
        )

    @property
    def action_limits(self):
        return np.array(self.aircraft.ACTION_LIMITS)

    # def norm_reward(self, reward):
    #     reward = min_max_norm(reward - 1e-8,  # avoids zero values
    #                           -1., 2., self.reward_limits[0],
    #                           self.reward_limits[1])
    #     return reward


    def init_runtime_vars(self):
        self._episode_steps = 0  # time limit control
        self._no_action_steps = 0  # no action control
        self._risk_zone_steps = 0  # time inside risk zone control
        self._out_area_steps = 0  # time outside flight area control
        self._zone_flags = [False, False, False]  # zone control flags
        self._end = False  # episode end flag
        self._prev_distance = 0  # reward helper
        self.last_info = dict()
        self.last_state = None

    def seed(self, seed=None):
        """Set seed for the environment random generations."""
        self.np_random, seed1 = seeding.np_random(seed)
        # Derive a random seed. This gets passed as a uint, but gets
        # checked as an int elsewhere, so we need to keep it below
        # 2**31. Taken from atari_env.py
        # seed2 = seeding.hash_seed(seed1 + 1) % 2**31
        seed2 = (seed1 + 1) % 2**31
        self.backend.seed(seed2)
        self.vtarget.seed(seed)
        return [seed1, seed2]

    def get_target_quadrant(self, quadrant=None):
        if quadrant is None:
            # random shuffle quadrant with no reposition
            if len(self.sample_quadrants) == 0:
                self.sample_quadrants = list(range(len(self.quadrants)))
                self.np_random.shuffle(self.sample_quadrants)
            quadrant = self.sample_quadrants.pop(0)
        return copy.deepcopy(self.quadrants[quadrant])

    def set_target(self, position=None, dimension=None):
        """Set target position and dimensions."""

        tpos = self._target_pos if position is None else position

        if isinstance(tpos, (int, np.integer)) or tpos is None:
            tpos = self.get_target_quadrant(tpos)

        local_position = np.asarray(tpos, dtype=float).copy()
        local_position = np.clip(
            local_position,
            self.flight_limits[0],
            self.flight_limits[1],
        )

        world_position = local_position.copy()
        world_position[:2] += self.xy_offset

        tdim = self._target_dim if dimension is None else dimension
        self.vtarget.set_dimension(*tdim)
        self.vtarget.set_position(world_position)

        logger.info(str(self.vtarget))

    def get_observation_2d(self, state_data, norm=False):
        return info2image(state_data, output_size=self.obs_shape[-1])

    def get_observation_1d(self, state_data, norm=False):
        return info2state(state_data)

    def get_state(self):
        """Process the environment to get a state."""
        state_data = self.aircraft.get_data()

        state_data["position_world"] = self.aircraft.position
        state_data["position_local"] = self.coordinate_frame.to_local(
            state_data["position_world"]
        )

        state_data["target_position_world"] = self.vtarget.position.copy()
        state_data["target_position_local"] = self.coordinate_frame.to_local(
            state_data["target_position_world"]
        )

        state_data["target_dim"] = self.vtarget.dimension

        if self.is_pixels:
            state = self.get_observation_2d(state_data)
        else:
            state = self.get_observation_1d(state_data)

        return state, state_data

    @property
    def goal_distance(self):
        """Compute the goal distance considering the Risk distance and half
        the Goal threshold."""
        return self.vtarget.get_risk_distance(self._goal_threshold / 2.)

    def distance2goal(self, position):
        """Compute the current distance to goal considering the Vehicle and
        Target's radius."""
        return self.vtarget.get_distance(position)

    def update_no_action_counter(self, info, step_length, pos_thr=0.003):
        same_pos = check_same_position(
            self.last_info['position_world'], info['position_world'], thr=pos_thr)
        if same_pos and not self._zone_flags[1]:
            self._no_action_steps += step_length
            logger.debug(f"[{info['timestamp']}] SamePosition {self._no_action_steps:02d} times")
        else:
            self._no_action_steps = 0

    @property
    def no_action_limit(self):
        return self._no_action_steps >= self._max_no_action_steps

    def update_risk_zone_counter(self, info):
        if self._zone_flags[0]:  # risk zone
            self._risk_zone_steps += 1
            logger.debug(f"[{info['timestamp']}] InsideRiskZone {self._risk_zone_steps:02d} times")
        else:
            self._risk_zone_steps = 0

    @property
    def risk_zone_limit(self):
        return self._risk_zone_steps > 1

    def update_out_area_counter(self, info):
        if any(check_flight_limits(info['position_local'], self.flight_limits)):
            self._out_area_steps += 1
            logger.debug(f"[{info['timestamp']}] OutFlightArea {self._out_area_steps:02d} times")
        else:
            self._out_area_steps = 0

    @property
    def out_area_limit(self):
        return self._out_area_steps > 1

    def __is_final_state(self, info):
        is_final = False
        # no action limit
        if self.no_action_limit:
            logger.info(f"[{info['timestamp']}] Final state, Same position")
            info['final'] = 'NoAction'
            is_final = True
        # is_flipped
        elif check_flipped(info["imu"], info["dist_sensors"]):
            logger.info(f"[{info['timestamp']}] Final state, Flipped")
            info['final'] = 'Flipped'
            is_final = True
        elif self.vtarget.get_distance(info['position_world']) > self.max_distance:
            logger.info(f"[{info['timestamp']}] Final state, MaxDistance")
            info['final'] = 'MaxDistance'
            is_final = True
        elif self.risk_zone_limit:
            logger.info(f"[{info['timestamp']}] Final state, InsideRiskZone")
            info['final'] = 'InsideRiskZone'
            is_final = True
        elif self.out_area_limit:
            logger.info(f"[{info['timestamp']}] Final state, OutFlightArea")
            info['final'] = 'OutFlightArea'
            is_final = True

        return is_final

    def __compute_penalization(self, info):
        near_object_threshold = [150 / 4000,  # front left
                                 150 / 4000,  # front right
                                 150 / 3200,  # rear top
                                 150 / 3200,  # rear bottom
                                 150 / 1000,  # left side
                                 150 / 1000,  # right side
                                 150 / 2200,  # down front
                                 150 / 2200,  # down back
                                 30 / 800]  # top
        penalization = 0
        penalization_str = []
        # object_near
        if any(check_near_object(info["dist_sensors"], near_object_threshold)):
            logger.info(f"[{info['timestamp']}] Penalty state, ObjectNear")
            penalization -= 1.
            penalization_str.append('ObjectNear')
        # is_collision
        if any(check_collision(info["dist_sensors"])):
            logger.info(f"[{info['timestamp']}] Penalty state, Near2Collision")
            penalization -= 2.
            penalization_str.append('Near2Collision')
        # outside flight area
        if self._out_area_steps > 0:
            logger.info(f"[{info['timestamp']}] Penalty state, OutFlightArea")
            penalization -= 2.
            penalization_str.append('OutFlightArea')
        # no movement
        if self._no_action_steps > 0:
            logger.info(f"[{info['timestamp']}] Penalty state, SamePosition")
            penalization -= 2.
            penalization_str.append('SamePosition')
        # risk zone trespassing
        if self._zone_flags[0]:
            logger.info(f"[{info['timestamp']}] Penalty state, InsideRiskZone")
            penalization -= 2.
            penalization_str.append('InsideRiskZone')

        if len(penalization_str) > 0:
            info['penalization'] = "|".join(penalization_str)

        return penalization

    def __compute_bonus(self, info):
        bonus = 0
        bonus_str = []
        # in-zone bonus
        if self._zone_flags[1] and self._out_area_steps == 0:
            bonus = 1.
            bonus_str.append('InsideGoalZone')
            logger.info(f"[{info['timestamp']}] Bonus state, InsideGoalZone")

        if len(bonus_str) > 0:
            info['bonus'] = "|".join(bonus_str)

        return bonus

    def check_zones(self, position):
        zones = check_target_distance(self.distance2goal(position),
                                      self.goal_distance,
                                      self._goal_threshold)
        return zones

    def compute_reward(self, obs, info):
        info['bonus'] = 'no'
        info['penalization'] = 'no'
        info['final'] = 'no'

        # capture essential info
        if len(self.last_info.keys()) == 0:
            uav_pos_t = info['position_world']  # pos_t
        else:
            uav_pos_t = self.last_info['position_world']  # pos_t
        uav_pos_t1 = info['position_world']  # pos_t+1
        uav_ori_t1 = info['north_rad']  # orientation_t+1
        delta_time = round(info['timestamp'] - self.last_info['timestamp'], 6)

        # not terminal, must be avoided
        penalty = self.__compute_penalization(info)
        if penalty < 0:
            return penalty, False

        # compute reward components
        reward, goal_reached = compute_vector_reward(
            self.vtarget, uav_pos_t, uav_pos_t1, uav_ori_t1, delta_time,
            goal_distance=self.goal_distance,
            distance_margin=self._goal_threshold)

        goal_reached = goal_reached and self._out_area_steps == 0

        # if self.is_pixels:
        #     reward += compute_visual_reward(obs)

        # must be encouraged
        # reward += self.__compute_bonus(info)

        return reward, goal_reached

    def __time_limit(self, step_length):
        # time limit control
        self._episode_steps += step_length
        return self._episode_steps >= self._max_episode_steps

    def constraint_action(self, action, info):
        return constrained_action(action, info['position_local'], info['north_rad'],
                                  self.flight_limits)

    def perform_action(self, action):
        # perform constrained action
        c_action = self.constraint_action(action, self.last_info)
        self.aircraft.send_action(c_action)
        # read new state
        observation, info = self.get_state()
        self._zone_flags = self.check_zones(info['position_world'])
        # terminal states
        self._end = self.__is_final_state(info)

        return observation, info

    def lift_uav(self):
        _, info = self.get_state()
        position = info['position_world']
        logger.debug(f"[{info['timestamp']}] Drone's taking off... alt: {self.init_altitude} {position}")
        self.aircraft.take_off(self.init_altitude)
        _, info = self.get_state()
        position = info['position_world']
        logger.debug(f"[{info['timestamp']}] Drone ready! {position}")

    def reset(self, seed=None, target_pos=None, target_dim=None, **kwargs):
        """Reset episode in the Webots simulation."""
        # restart simulation
        self.seed(seed)
        self.backend.reset()
        self.backend.play_fast()
        self.backend.sync()
        self.set_target(position=target_pos, dimension=target_dim)
        self.lift_uav()
        self.init_runtime_vars()
        self.last_state, self.last_info = self.get_state()

        return self.last_state, self.last_info

    def step(self, action):
        """Perform an action step in the simulation scene."""
        reward = 0
        truncated = False
        # reaction time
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
            if self._end:
                break

        # no action and zone steps counters
        self.update_risk_zone_counter(info)
        self.update_out_area_counter(info)
        self.update_no_action_counter(info, i + 1)

        # compute reward
        reward, goal_reached = self.compute_reward(observation, info)

        # timeout limit
        if self.__time_limit(step_length):
            truncated = True
            logger.info(f"[{info['timestamp']}] Final state, Time limit")
            info['final'] = 'TimeLimit'
        # goal state
        if goal_reached:
            reward += 10.
            truncated = True
            logger.info(f"[{info['timestamp']}] Final state, Goal reached")
            info['final'] = 'GoalFound'

        # penalize end states
        if self._end:
            reward -= 2.

        # normalize step reward
        # reward = self.norm_reward(reward)

        self.last_state, self.last_info = observation, info

        return observation, reward, self._end, truncated, info

    def render(self, mode='human'):
        """Render the environment from Webots simulation."""
        if mode == 'rgb_array':
            return self.last_info['camera']

        elif mode == 'human':
            if not hasattr(self, '_viewer_window'):
                self._viewer_window = False

            if 'camera' in self.last_info:
                if not self._viewer_window:
                    cv2.namedWindow(self.__class__.__name__, cv2.WINDOW_NORMAL)
                    self._viewer_window = True

                cv2.imshow(self.__class__.__name__, self.last_info['camera'])
                cv2.waitKey(1)

            return self._viewer_window


    def close(self):
        """Close the environment and stop the simulation."""
        if getattr(self, '_viewer_window', False):
            cv2.destroyWindow(self.__class__.__name__)
            cv2.waitKey(1)
            self._viewer_window = False

        if self.backend is not None:
            self.backend.close()
