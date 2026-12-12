"""Webots Supervisor-backed simulation infrastructure."""
from typing import Any, Optional, Type
import os
import sys
import traceback

import numpy as np

from webots_drone.backends.base import BackendBase
from .target_node import LocationTargetNode
from .aircrafts import  AircraftFactory, AircraftNode, AircraftType


def _load_supervisor_class() -> Any:
    """Import the Webots controller API using WEBOTS_HOME."""
    webots_home = os.environ.get("WEBOTS_HOME")
    if webots_home:
        controller_path = os.path.join(
            webots_home, "lib", "controller", "python"
        )
        if controller_path not in sys.path:
            sys.path.append(controller_path)
    try:
        from controller import Supervisor
    except ImportError as exc:
        raise ImportError(
            "Webots controller API could not be imported. Set WEBOTS_HOME "
            "and run this code from a Webots controller environment."
        ) from exc
    return Supervisor


Supervisor = _load_supervisor_class()


class WebotsBackend(Supervisor, BackendBase):
    """Owns Webots infrastructure and creates backend-specific adapters.

    Created vehicle and target instances are returned to the environment;
    the environment remains responsible for their higher-level lifecycle.
    """

    def __init__(
        self,
        aircraft_def: str = "Drone",
        target_def: str = "Target",
        initialize_forest: bool = False,
    ) -> None:
        super().__init__()
        self.np_random = np.random.RandomState()
        self.timestep = int(self.getBasicTimeStep())
        # aircraft
        self.aircraft_def = aircraft_def
        self._aircraft: AircraftNode = None
        self._aircraft_node: Any = None
        # target
        self.target_def = target_def
        self._target_node: Optional[LocationTargetNode] = None
        # communication nodes
        self.action = self.getDevice("ActionEmitter")
        self.state = self.getDevice("StateReceiver")
        self.state.enable(self.timestep)
        # available flight space
        self.forest_area = (
            self._read_forest_area() if initialize_forest else None
        )

    @property
    def is_running(self) -> bool:
        return self.SIMULATION_MODE_PAUSE != self.simulationGetMode()

    def pause(self) -> None:
        self.simulationSetMode(self.SIMULATION_MODE_PAUSE)

    def play(self) -> None:
        self.simulationSetMode(self.SIMULATION_MODE_REAL_TIME)

    def play_fast(self) -> None:
        self.simulationSetMode(self.SIMULATION_MODE_FAST)

    def seed(self, seed: Optional[int] = None) -> Optional[int]:
        self.np_random = np.random.RandomState(seed)
        return seed

    def do_step(self) -> Any:
        """Compatibility alias for a single simulation step."""
        return super().step(self.timestep)

    def _get_def_node(self, def_name: str) -> Any:
        node = self.getFromDef(def_name)
        if node is None:
            raise RuntimeError(
                "Webots DEF node {!r} was not found.".format(def_name)
            )
        return node

    def _read_forest_area(self) -> np.ndarray:
        shape = self._get_def_node("ForestArea").getField("shape")
        points = [
            shape.getMFVec2f(index) for index in range(shape.getCount())
        ]
        return np.asarray(points)

    def get_flight_area(self) -> np.ndarray:
        area_size = self._get_def_node("FlightArea").getField(
            "size"
        ).getSFVec2f()

        half_size = [value / 2.0 for value in area_size]

        bounds = [
            [-value for value in half_size]
            + [float(self._aircraft.ALT_LIMITS[0])],
            half_size
            + [float(self._aircraft.ALT_LIMITS[1])],
        ]

        return np.asarray(bounds, dtype=float)

    def instance_aircraft(
        self,
        aircraft_type: AircraftType,
        *,
        def_name: Optional[str] = None,
        **kwargs: Any
    ) -> Any:
        """Create a vehicle with its Webots node adapter injected."""
        if self._aircraft is not None:
            raise RuntimeError("This backend already has an aircraft instance.")

        webots_node = self._get_def_node(def_name or self.aircraft_def)

        aircraft = AircraftFactory.create(
            aircraft_type,
            node=webots_node,
            emitter=self.action,
            receiver=self.state,
            timestep=self.timestep,
            supervisor=self,
            **kwargs,
        )

        self._aircraft = aircraft
        self._aircraft_node = webots_node
        return aircraft

    def instance_target(
        self,
        target_class: Type[Any],
        *,
        def_name: Optional[str] = None,
        **kwargs: Any
    ) -> Any:
        """Create a target with its Webots node adapter injected."""
        if self._target_node is not None:
            raise RuntimeError("This backend already has a target instance.")
        adapter = LocationTargetNode(
            self._get_def_node(def_name or self.target_def)
        )
        target = target_class(node=adapter, **kwargs)
        self._target_node = adapter
        return target

    def reset(self) -> None:
        """Reset Webots and re-enable telemetry reception."""
        if self.is_running:
            self.state.disable()
            if self._aircraft_node is not None:
                self._aircraft_node.restartController()
            self.simulationReset()
            self.simulationResetPhysics()
            self.do_step()
            self.pause()
            self.state.enable(self.timestep)
            self._aircraft.reset_data()

    def sync(self) -> None:
        """Step until the vehicle adapter receives its first telemetry packet."""
        if self._aircraft is None:
            raise RuntimeError("Instantiate a vehicle before calling sync().")
        while not self._aircraft.get_data():
            self.do_step()
            self._aircraft.read_data()

    def get_kb_capturer(self) -> Any:
        keyboard = self.getKeyboard()
        keyboard.enable(self.timestep)
        return keyboard

    def close(self) -> None:
        """Pause the simulation; Webots owns controller process termination."""
        if self.is_running:
            self.pause()

    def __del__(self):
        """Stop simulation when is destroyed."""
        try:
            self.reset()
        except Exception as e:
            print('ERROR: unable to reset the environment!')
            traceback.print_tb(e.__traceback__)
            print(e)
