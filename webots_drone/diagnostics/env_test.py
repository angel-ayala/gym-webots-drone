#!/usr/bin/env python3
"""Run Gymnasium diagnostics against registered Webots drone environments."""

from __future__ import annotations

import argparse
import datetime
import time
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np

# Importing the package executes its Gymnasium environment registrations.
import webots_drone  # noqa: F401
from webots_drone.data import StoreStepData


class EnvironmentType(Enum):
    """Registered Webots drone environment identifiers."""

    MAVIC_CONTINUOUS = "webots_drone/Mavic2DPointGoalEnv-v0"
    MAVIC_DISCRETE = "webots_drone/MavicEnvDiscrete-v0"
    CRAZYFLIE_CONTINUOUS = "webots_drone/Crazyflie3DPointGoalEnv-v0"
    CRAZYFLIE_DISCRETE = "webots_drone/CrazyflieEnvDiscrete-v0"


ENVIRONMENT_DEFAULTS = {
    EnvironmentType.MAVIC_CONTINUOUS: {
        "time_limit_seconds": 60,
        "max_no_action_seconds": 5,
        "frame_skip": 125,
        "goal_threshold": 5.0,
        "init_altitude": 25.0,
        "target_pos": 2,
        "target_dim": [7.0, 3.5],
        "is_pixels": True,
        "flight_limits": [[-50.0, -50.0, 11.0], [50.0, 50.0, 75.0]],
    },
    EnvironmentType.MAVIC_DISCRETE: {
        "time_limit_seconds": 60,
        "max_no_action_seconds": 5,
        "frame_skip": 125,
        "goal_threshold": 5.0,
        "init_altitude": 25.0,
        "target_pos": 2,
        "target_dim": [7.0, 3.5],
        "is_pixels": True,
        "flight_limits": [[-50.0, -50.0, 11.0], [50.0, 50.0, 75.0]],
    },
    EnvironmentType.CRAZYFLIE_CONTINUOUS: {
        "time_limit_seconds": 60,
        "max_no_action_seconds": 5,
        "frame_skip": 6,
        "goal_threshold": 0.25,
        "init_altitude": 0.3,
        "target_pos": 2,
        "target_dim": [0.05, 0.02],
        "is_pixels": False,
        "flight_limits": [[-1.15, -1.15, 0.25], [1.15, 1.15, 2.0]],
    },
    EnvironmentType.CRAZYFLIE_DISCRETE: {
        "time_limit_seconds": 60,
        "max_no_action_seconds": 5,
        "frame_skip": 6,
        "goal_threshold": 0.25,
        "init_altitude": 0.3,
        "target_pos": 2,
        "target_dim": [0.05, 0.02],
        "is_pixels": False,
        "flight_limits": [[-1.15, -1.15, 0.25], [1.15, 1.15, 2.0]],
    },
}


def parse_args() -> argparse.Namespace:
    """Parse environment selection and common environment settings."""
    parser = argparse.ArgumentParser(
        description="Run random-action episodes in a Webots drone environment."
    )
    parser.add_argument(
        "--env",
        choices=[item.name.lower().replace("_", "-") for item in EnvironmentType],
        default="crazyflie-continuous",
        help="Registered environment to run.",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--max-no-action", type=float, default=None)
    parser.add_argument("--frame-skip", type=int, default=None)
    parser.add_argument("--goal-threshold", type=float, default=None)
    parser.add_argument("--init-altitude", type=float, default=None)
    parser.add_argument("--target-pos", type=int, default=None)
    parser.add_argument("--target-dim", type=float, nargs=2, default=None)
    parser.add_argument(
        "--flight-limits",
        type=float,
        nargs=6,
        metavar=("X_MIN", "Y_MIN", "Z_MIN", "X_MAX", "Y_MAX", "Z_MAX"),
        default=None,
    )
    parser.add_argument(
        "--pixels",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable pixel observations (overrides environment default).",
    )
    parser.add_argument(
        "--log-history",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("./logs"),
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='Display the simulation camera viewer.'
    )
    parser.add_argument(
        "--manual-control",
        action="store_true",
        help="Enable keyboard control instead of random actions.",
    )
    return parser.parse_args()


def resolve_environment(
    name: str, args: argparse.Namespace
) -> tuple[EnvironmentType, dict[str, Any]]:
    """Resolve the registered ID and merge CLI overrides with its defaults."""
    normalized_name = name.upper().replace("-", "_")
    env_type = EnvironmentType[normalized_name]
    env_kwargs = ENVIRONMENT_DEFAULTS[env_type].copy()

    overrides = {
        "time_limit_seconds": args.time_limit,
        "max_no_action_seconds": args.max_no_action,
        "frame_skip": args.frame_skip,
        "goal_threshold": args.goal_threshold,
        "init_altitude": args.init_altitude,
        "target_pos": args.target_pos,
        "target_dim": args.target_dim,
        "is_pixels": args.pixels,
    }
    env_kwargs.update(
        {key: value for key, value in overrides.items() if value is not None}
    )

    if args.flight_limits is not None:
        env_kwargs["flight_limits"] = [
            args.flight_limits[:3],
            args.flight_limits[3:],
        ]

    return env_type, env_kwargs


class EnvironmentRunner:
    """Execute a fixed number of episodes using random valid actions."""

    def __init__(
        self,
        env_type: EnvironmentType,
        episodes: int,
        env_kwargs: Optional[dict[str, Any]] = None,
        seed: Optional[int] = None,
        log_history: bool = True,
        log_dir: str = "./logs",
        render: bool = False,
        manual_control: bool = False,
    ) -> None:
        if episodes <= 0:
            raise ValueError("episodes must be greater than zero")

        self.env_type = env_type
        self.episodes = episodes
        self.env_kwargs = env_kwargs or {}
        self.seed = seed
        self.env: Optional[gym.Env] = None
        self.results: list[dict[str, Any]] = []
        # logging
        self.log_history = log_history
        self.log_dir = Path(log_dir)
        self.logs_callback = None
        self.render_enabled = render
        self.manual_control = manual_control

    def get_manual_action(self) -> tuple[np.ndarray, bool, bool]:
        return self.key_map(self.keyboard, self.env.unwrapped.aircraft.ACTION_LIMITS)

    def print_transition(self, previous_info, info, reward, terminated, truncated):
        """Print navigation state and reward information."""

        task = self.env.unwrapped.task
        target = task.vtarget

        previous_position = previous_info["position_world"]
        position = info["position_world"]
        target_position = target.position

        previous_distance = target.get_distance(previous_position)
        distance = target.get_distance(position)
        distance_delta = previous_distance - distance

        heading = info["north_rad"]
        target_heading = target.get_orientation(position)
        elevation = target.get_elevation_angle(position)

        print(
            f"\r"
            f"Pos: [{position[0]:+.3f}, {position[1]:+.3f}, "
            f"{position[2]:+.3f}] | "
            f"Heading: {heading:+.3f} | "
            f"Target heading: {target_heading:+.3f} | "
            f"Elevation: {elevation:+.3f} | "
            f"Distance: {distance:.3f} "
            f"(Δ {distance_delta:+.3f}) | "
            f"Reward: {reward:+.4f} | "
            f"Final: {info.get('final', 'no')}",
            flush=True,
        )

    def run_episode(self, episode: int) -> dict[str, Any]:
        """Run one episode and return its diagnostic summary."""
        assert self.env is not None

        episode_seed = None if self.seed is None else self.seed + episode
        observation, info = self.env.reset(seed=episode_seed)

        if self.log_history:
            if self.logs_callback is None:
                folder_name = (
                    f"{self.env.unwrapped.__class__.__name__}_"
                    + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                )
                self.log_path = self.log_dir / folder_name
                self.log_path.mkdir(parents=True, exist_ok=True)

                self.logs_callback = StoreStepData(
                    self.log_path / "history.csv",
                    n_sensors=len(info["dist_sensors"]),
                )
                self.logs_callback.init_store()
            else:
                self.logs_callback.new_episode()
            
            self.logs_callback.set_init_state(observation, info)

        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False
        start_time = time.perf_counter()

        while not (terminated or truncated):
            if self.manual_control:
                action, running, take_shot = self.get_manual_action()
                if not running:
                    break
            else:
                action = self.env.action_space.sample()

            previous_info = info.copy()

            next_observation, reward, terminated, truncated, info = (
                self.env.step(action)
            )

            self.print_transition(
                previous_info,
                info,
                reward,
                terminated,
                truncated,
            )

            if self.render_enabled:
                self.env.render()

            if self.logs_callback is not None:
                sample = (
                    observation,
                    action,
                    reward,
                    next_observation,
                    terminated,
                    truncated,
                )
                self.logs_callback(sample, info)

            observation = next_observation
            total_reward += float(reward)
            steps += 1

        duration = time.perf_counter() - start_time
        base_env = self.env.unwrapped
        final_distance = None
        position = info.get("position_world")
        if position is not None and hasattr(base_env, "distance2goal"):
            final_distance = float(base_env.distance2goal(position))

        return {
            "episode": episode + 1,
            "steps": steps,
            "total_reward": total_reward,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "final": info.get("final", "unknown"),
            "final_distance": final_distance,
            "duration_seconds": duration,
        }

    def run(self) -> list[dict[str, Any]]:
        """Instantiate the registered environment and execute all episodes."""
        self.env = gym.make(self.env_type.value, **self.env_kwargs)
        if self.manual_control:
            from .webots_backend import print_control_keys, KEYBOARD_MAPPINGS
    
            print_control_keys()
            self.key_map = KEYBOARD_MAPPINGS[self.env.unwrapped.backend._aircraft_type]
            self.keyboard = self.env.unwrapped.backend.get_kb_capturer()
            self.keyboard.enable(self.env.unwrapped.backend.timestep)
        try:
            for episode in range(self.episodes):
                result = self.run_episode(episode)
                self.results.append(result)
                distance = result["final_distance"]
                distance_text = (
                    "n/a" if distance is None else f"{distance:.3f}"
                )
                print(
                    f"Episode {result['episode']:03d}/{self.episodes:03d} | "
                    f"steps={result['steps']} | "
                    f"reward={result['total_reward']:.3f} | "
                    f"final={result['final']} | "
                    f"terminated={result['terminated']} | "
                    f"truncated={result['truncated']} | "
                    f"distance={distance_text} | "
                    f"duration={result['duration_seconds']:.2f}s"
                )
        finally:
            self.close()

        return self.results

    def close(self) -> None:
        """Close the environment and its underlying Webots simulation."""
        if self.env is not None:
            self.env.close()
            self.env = None


def main() -> None:
    args = parse_args()
    if args.episodes <= 0:
        raise SystemExit("--episodes must be greater than zero")

    env_type, env_kwargs = resolve_environment(args.env, args)
    runner = EnvironmentRunner(
        env_type=env_type,
        episodes=args.episodes,
        env_kwargs=env_kwargs,
        seed=args.seed,
        log_history=args.log_history,
        log_dir=args.log_dir,
        render=args.render,
        manual_control=args.manual_control
    )
    runner.run()


if __name__ == "__main__":
    main()
