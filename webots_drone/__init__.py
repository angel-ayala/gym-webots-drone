"""
webots_drone.

A gym wrapper for Webots simulations scene with the DJI Mavic Pro 2 and
Crazyflie drones.
"""

import os
from gymnasium.envs.registration import register

# Simulated environment requires of Webots' environment variables
if "WEBOTS_HOME" in os.environ:
    from .backends.webots import WebotsBackend

    __all__ = ['WebotsBackend']


__version__ = "3.0.0"
__author__ = 'Angel Ayala'


register(
    id='webots_drone/MavicEnvContinuous-v0',
    entry_point='webots_drone.envs:MavicEnvContinuous',
)

register(
    id='webots_drone/MavicEnvDiscrete-v0',
    entry_point='webots_drone.envs:MavicEnvDiscrete',
)

register(
    id='webots_drone/CrazyflieEnvContinuous-v0',
    entry_point='webots_drone.envs:CrazyflieEnvContinuous',
)

register(
    id='webots_drone/CrazyflieEnvDiscrete-v0',
    entry_point='webots_drone.envs:CrazyflieEnvDiscrete',
)

register(
    id='webots_drone/RealCrazyflieEnvContinuous-v0',
    entry_point='webots_drone.envs:RealCrazyflieEnvContinuous',
)

# new envs
register(
    id='webots_drone/Mavic2DPointGoalEnv-v0',
    entry_point='webots_drone.envs:Mavic2DPointGoalEnv',
)

register(
    id='webots_drone/Crazyflie3DPointGoalEnv-v0',
    entry_point='webots_drone.envs:Crazyflie3DPointGoalEnv',
)
