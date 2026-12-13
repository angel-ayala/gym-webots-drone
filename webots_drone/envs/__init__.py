#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 29 19:07:31 2020

@author: Angel Ayala <angel4ayala [at] gmail.com>
"""

from webots_drone.envs.drone_continuous import MavicEnvContinuous
from webots_drone.envs.drone_discrete import MavicEnvDiscrete
from webots_drone.envs.crazyflie import CrazyflieEnvContinuous
from webots_drone.envs.crazyflie import CrazyflieEnvDiscrete
from webots_drone.envs.crazyflie_realworld import RealCrazyflieEnvContinuous

# new envs
from webots_drone.envs.mavic_env import Mavic2DPointGoalEnv
from webots_drone.envs.crazyflie_env import Crazyflie3DPointGoalEnv
