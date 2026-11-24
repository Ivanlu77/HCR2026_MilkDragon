"""Read both arms' joints, or let go of them, outside a rollout.

Run with the LeRobot Python, from the folder that holds ``commands/``::

    python -m commands.arm_tool read    --robot-id follower_arm1 \
        --left-port /dev/serial/by-id/...  --right-port /dev/serial/by-id/...
    python -m commands.arm_tool release --robot-id ... --left-port ... --right-port ...
    python -m commands.arm_tool stow --stow-file ~/.ros/arm_station_stow.yaml \
        --robot-id ... --left-port ... --right-port ...

``read`` opens each servo board, reads ``Present_Position`` (calibrated:
degrees, gripper 0-100) and closes it again WITHOUT changing the torque:
an arm that holds keeps holding, a limp one stays limp. ``release`` turns
the torque off, so the arms can be moved by hand (they fall if nothing
holds them). ``stow`` moves both arms to the saved stow pose: it reads
where they are, sets that as their goal, turns the torque on, then moves
every joint along a straight line in joint space, at most ``--speed``
degrees a second (at least ``--min-s`` seconds), and holds there with the
torque on (``--release`` lets go at the end). It plans no path: arms tucked
under a table or crossed can hit something on the way. SIGINT or SIGTERM
stops the move where it is, holding (the station sends it for a stop; a
hard stop kills it and the servos hold their last goal).

The last line printed is JSON, one entry per arm:
``{"left": {"responding": true, "joints": {...}, "error": ""}, ...}``.
The calibration is the one the rollout uses: ``<robot-id>_left`` and
``<robot-id>_right`` (commands/calibrate_arm.py).
"""

import argparse
import json
import math
import signal
import sys
import time

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def build_arm(robot_id: str, side: str, port: str):
    """Build one follower arm as the dual rollout does (same calibration ID)."""
    from lerobot.robots.so_follower import SOFollowerRobotConfig

    from commands.mixed_so import _SixMotorSOFollower

    return _SixMotorSOFollower(SOFollowerRobotConfig(id=f"{robot_id}_{side}", port=port))


def read_arm(arm) -> dict:
    """Read one arm's joints; never change its torque."""
    if not arm.calibration:
        return {"responding": False, "joints": None,
                "error": f"no calibration for {arm.id} (commands/calibrate_arm.py)"}
    try:
        arm.bus.connect()
        positions = arm.bus.sync_read("Present_Position", num_retry=2)
        joints = {name: round(float(positions[name]), 2) for name in JOINTS}
        return {"responding": True, "joints": joints, "error": ""}
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return {"responding": False, "joints": None, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if arm.bus.is_connected:
            arm.bus.disconnect(disable_torque=False)


def release_arm(arm) -> dict:
    """Turn one arm's torque off."""
    try:
        arm.bus.connect()
        arm.bus.disconnect(disable_torque=True)
        return {"responding": True, "joints": None, "error": ""}
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        if arm.bus.is_connected:
            arm.bus.disconnect(disable_torque=False)
        return {"responding": False, "joints": None, "error": f"{type(exc).__name__}: {exc}"}


def smoothstep(x: float) -> float:
    """0 -> 0, 1 -> 1, with no speed at either end."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def plan_stow(start: dict, target: dict, speed_deg_s: float = 30.0,
              min_s: float = 3.0, hz: float = 30.0) -> list:
    """
    Return the goals, one per tick, from ``start`` to ``target``.

    Both are ``{side: {joint: value}}``. Every joint arrives together; the
    time is set by the joint that goes the farthest, so that none goes
    faster than ``speed_deg_s`` on average (1.5x that at most: smoothstep).
    """
    farthest = max((abs(target[side][joint] - start[side][joint])
                    for side in target for joint in JOINTS), default=0.0)
    seconds = max(min_s, farthest / max(speed_deg_s, 1e-6))
    steps = max(1, math.ceil(seconds * hz))
    goals = []
    for step in range(1, steps + 1):
        k = smoothstep(step / steps)
        goals.append({side: {joint: start[side][joint]
                             + (target[side][joint] - start[side][joint]) * k
                             for joint in JOINTS} for side in target})
    return goals


def load_pose(path: str) -> dict:
    """Read the stow file (YAML: {left: {joint: deg}, right: ...})."""
    import yaml

    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return {side: {joint: float(data[side][joint]) for joint in JOINTS}
            for side in ("left", "right")}


def stow(arms: dict, target: dict, speed: float, min_s: float, release: bool) -> dict:
    """Move both arms to ``target``; return the result for the JSON line."""
    stop = {"asked": False}

    def on_signal(_number, _frame):
        stop["asked"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    result = {side: {"responding": False, "joints": None, "error": ""} for side in arms}
    try:
        start = {}
        for side, arm in arms.items():
            arm.bus.connect()
            positions = arm.bus.sync_read("Present_Position", num_retry=2)
            start[side] = {joint: float(positions[joint]) for joint in JOINTS}
        # The goal register may hold an old goal: a limp arm would jump to
        # it the moment the torque comes on. Make it "stay here" first.
        for side, arm in arms.items():
            arm.bus.sync_write("Goal_Position", start[side], num_retry=2)
        for arm in arms.values():
            arm.bus.enable_torque(num_retry=2)
        period = 1.0 / 30.0
        next_tick = time.monotonic()
        for goal in plan_stow(start, target, speed, min_s, 30.0):
            if stop["asked"]:
                break
            for side, arm in arms.items():
                arm.bus.sync_write("Goal_Position", goal[side], num_retry=1)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))
        if not stop["asked"]:
            time.sleep(0.8)                 # let the servos settle
        for side, arm in arms.items():
            positions = arm.bus.sync_read("Present_Position", num_retry=2)
            result[side] = {"responding": True, "error": "",
                            "joints": {j: round(float(positions[j]), 2) for j in JOINTS}}
        if release and not stop["asked"]:
            for arm in arms.values():
                arm.bus.disable_torque(num_retry=2)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        for side in arms:
            if not result[side]["joints"]:
                result[side]["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for arm in arms.values():
            if arm.bus.is_connected:
                arm.bus.disconnect(disable_torque=False)   # keep holding
    result["stopped"] = stop["asked"]
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("read", "release", "stow"))
    parser.add_argument("--stow-file", help="stow: the saved pose")
    parser.add_argument("--speed", type=float, default=30.0,
                        help="stow: at most this many degrees a second (average)")
    parser.add_argument("--min-s", type=float, default=3.0, help="stow: the shortest move")
    parser.add_argument("--release", action="store_true",
                        help="stow: torque off once there")
    parser.add_argument("--robot-id", required=True)
    parser.add_argument("--left-port", required=True)
    parser.add_argument("--right-port", required=True)
    args = parser.parse_args(argv)
    if args.action == "stow":
        if not args.stow_file:
            parser.error("stow needs --stow-file")
        try:
            target = load_pose(args.stow_file)
            arms = {side: build_arm(args.robot_id, side, port)
                    for side, port in (("left", args.left_port), ("right", args.right_port))}
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            print(json.dumps({side: {"responding": False, "joints": None, "error": error}
                              for side in ("left", "right")} | {"stopped": False}))
            return 1
        missing = [arm.id for arm in arms.values() if not arm.calibration]
        if missing:
            error = f"no calibration for {', '.join(missing)}"
            print(json.dumps({side: {"responding": False, "joints": None, "error": error}
                              for side in arms} | {"stopped": False}))
            return 1
        result = stow(arms, target, args.speed, args.min_s, args.release)
        print(json.dumps(result))
        return 0 if all(result[side]["responding"] for side in arms) and not result["stopped"] else 1
    result = {}
    for side, port in (("left", args.left_port), ("right", args.right_port)):
        try:
            arm = build_arm(args.robot_id, side, port)
        except Exception as exc:  # noqa: BLE001
            result[side] = {"responding": False, "joints": None, "error": f"{type(exc).__name__}: {exc}"}
            continue
        result[side] = read_arm(arm) if args.action == "read" else release_arm(arm)
    print(json.dumps(result))
    return 0 if all(arm["responding"] for arm in result.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
