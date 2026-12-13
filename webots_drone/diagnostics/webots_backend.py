"""Manual aircraft diagnostic using the Webots backend."""
from typing import Callable
import argparse
from datetime import datetime
from pathlib import Path

from webots_drone.backends.webots import WebotsBackend
from webots_drone.backends.webots import AircraftNode, AircraftType


def print_control_keys():
    """Display manual control message."""
    print("You can control the drone with your computer keyboard:")
    print("IMPORTANT! The Webots 3D window must be selected to work!")
    print("- 'up': move forward.")
    print("- 'down': move backward.")
    print("- 'right': strafe right.")
    print("- 'left': strafe left.")
    print("- 'w': increase the target altitude.")
    print("- 's': decrease the target altitude.")
    print("- 'd': turn right.")
    print("- 'a': turn left.")
    print("- 'q': exit.")


def kb2attitude_action(kb, limits):
    # capture control data
    key = kb.getKey()

    run_flag = True
    take_shot = False
    roll_angle = 0.
    pitch_angle = 0.
    yaw_angle = 0.  # drone.yaw_orientation
    altitude = 0.  # drone.target_altitude

    while key > 0:
        # roll
        if key == kb.LEFT:
            roll_angle = limits[0][0]
        elif key == kb.RIGHT:
            roll_angle = limits[1][0]
        # pitch
        elif key == kb.UP:
            pitch_angle = limits[1][1]
        elif key == kb.DOWN:
            pitch_angle = limits[0][1]
        # yaw
        elif key == ord('D'):
            yaw_angle = limits[0][2]
        elif key == ord('A'):
            yaw_angle = limits[1][2]
        # altitude
        elif key == ord('W'):
            altitude = limits[1][3]  # * 0.1
        elif key == ord('S'):
            altitude = limits[0][3]  # * 0.1
        # quit
        elif key == ord('Q'):
            print('Terminated')
            run_flag = False
        # take photo
        elif key == ord('P'):
            print('Camera frame saved')
            take_shot = True
        key = kb.getKey()

    action = [roll_angle, pitch_angle, yaw_angle, altitude]
    return action, run_flag, take_shot


def kb2velocity_action(kb, limits):
    # capture control data
    key = kb.getKey()

    run_flag = True
    take_shot = False
    vel_x = 0.
    vel_y = 0.
    vel_yaw = 0.  # drone.yaw_orientation
    vel_z = 0.  # drone.target_altitude

    while key > 0:
        # vel_y
        if key == kb.LEFT:
            vel_y = limits[1][1]
        elif key == kb.RIGHT:
            vel_y = limits[0][1]
        # vel_x
        elif key == kb.UP:
            vel_x = limits[1][0]
        elif key == kb.DOWN:
            vel_x = limits[0][0]
        # yaw
        elif key == ord('D'):
            vel_yaw = limits[0][2]
        elif key == ord('A'):
            vel_yaw = limits[1][2]
        # vel_z
        elif key == ord('W'):
            vel_z = limits[1][3]  # * 0.1
        elif key == ord('S'):
            vel_z = limits[0][3]  # * 0.1
        # quit
        elif key == ord('Q'):
            print('Terminated')
            run_flag = False
        # take photo
        elif key == ord('P'):
            print('Camera frame saved')
            take_shot = True
        key = kb.getKey()

    action = [vel_x, vel_y, vel_yaw, vel_z]
    return action, run_flag, take_shot


KEYBOARD_MAPPINGS = {
    AircraftType.MAVIC: kb2attitude_action,
    AircraftType.CRAZYFLIE: kb2velocity_action,
}


def run_manual_test(
    backend: WebotsBackend,
    aircraft: AircraftNode,
    show: bool = True,
    action_fn: Callable = kb2attitude_action,
    init_height: float = 1.0,
):
    """Run an interactive manual flight test."""
    import cv2

    print_control_keys()
    keyboard = backend.get_kb_capturer()

    backend.play()
    backend.sync()
    aircraft.take_off(init_height)

    run_flag = True
    take_shot = False

    while run_flag:
        state = aircraft.get_data()

        action, run_flag, take_shot = action_fn(
            keyboard,
            aircraft.ACTION_LIMITS,
        )

        if not run_flag:
            break

        aircraft.send_action(action)

        if show and state is not None:
            cv2.imshow("Aircraft live view", state["camera"])
            cv2.waitKey(1)

        if take_shot and state is not None:
            Path("photos").mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            cv2.imwrite(
                f"photos/picture_{timestamp}.png",
                state["camera"],
            )

    if show:
        cv2.destroyAllWindows()


def parse_arguments():
    """Parse manual diagnostic configuration."""
    parser = argparse.ArgumentParser(
        description="Run an interactive Webots aircraft diagnostic."
    )

    parser.add_argument(
        "--aircraft",
        choices=[item.value for item in AircraftType],
        default=AircraftType.MAVIC.value,
        help="Aircraft implementation to instantiate.",
    )
    parser.add_argument(
        "--init-height",
        type=float,
        default=1.0,
        help="Initial takeoff height.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable the camera display.",
    )

    return parser.parse_args()


def main():
    """Initialize the backend and run the interactive diagnostic."""
    args = parse_arguments()

    backend = None

    try:
        backend = WebotsBackend()

        aircraft_type = AircraftType(args.aircraft)

        aircraft = backend.instance_aircraft(aircraft_type)

        run_manual_test(
            backend=backend,
            aircraft=aircraft,
            show=not args.no_display,
            init_height=args.init_height,
            action_fn=KEYBOARD_MAPPINGS[aircraft_type]
        )

    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"Diagnostic failed: {exc}")

    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    main()
