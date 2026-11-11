"""Task manager (first version): wake word -> answer and turn to the user -> listen -> plan.

It joins three existing parts on one Windows PC: voice/ (wake word, speech-to-text, LLM plan), sound_localization/
(direction, through task_manager/xvf_windows.py) and odometry/ (the omni base). Navigation and the arm are not
connected yet, so a plan is only printed. Every step is logged to task_manager/logs/ as one JSON line, including
where the user was after the turn: close to 0 deg when the voice and turn modules are aligned.

    python task_manager/task_manager.py turn-test 30         # check the base turns the right way (wheels off the floor)
    python task_manager/task_manager.py calibrate            # line up the mic directions with the base turns
    python task_manager/task_manager.py run                  # the full loop

Add --no-base to any of them to use a simulated base.
"""
import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "voice"), str(ROOT / "task_manager")]

import base_turn  # noqa: E402
import direction_calibration as calibration  # noqa: E402

LOG_DIR = ROOT / "task_manager" / "logs"
BASE_ADAPTER_SERIAL = "58CD176774"  # the base bus's USB-serial adapter (odometry/README.md); its COM number varies
MIN_TURN_DEG = 10.0   # smaller turns are skipped: the user is already in front
SAMPLE_SECONDS = 4.0  # how long the user speaks for each calibration reading


class TaskManager:
    """Keeps the task state, turns the base for the voice loop, and logs every step."""

    def __init__(self, turner, stop_base, log_path, min_turn_deg=MIN_TURN_DEG):
        self.turner = turner
        self.stop_base = stop_base
        self.min_turn = math.radians(min_turn_deg)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.state = "IDLE"
        self.task = 0

    def log(self, name, **data):
        record = {"time": datetime.now().isoformat(timespec="milliseconds"), "task": self.task,
                  "state": self.state, "event": name, **data}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def set_state(self, state):
        if state != self.state:
            print(f"  [task {self.task}] {self.state} -> {state}")
            self.state = state

    def turn(self, yaw_rad):
        """Called by the voice loop (in its own thread) while the answer plays."""
        if abs(yaw_rad) < self.min_turn:
            self.log("turn_skipped", requested_deg=math.degrees(yaw_rad))
            print(f"  [turn] {math.degrees(yaw_rad):+.0f} deg: already facing the user")
            return 0.0
        self.log("turn_start", requested_deg=math.degrees(yaw_rad))
        t = time.monotonic()
        try:
            turned = self.turner.turn(yaw_rad)
        except Exception as e:
            self.log("turn_failed", error=str(e))
            print(f"  [turn] failed: {e}")
            raise
        self.log("turn_done", requested_deg=math.degrees(yaw_rad), turned_deg=math.degrees(turned),
                 seconds=round(time.monotonic() - t, 2))
        print(f"  [turn] {math.degrees(turned):+.0f} deg in {time.monotonic() - t:.1f} s")
        return turned

    def on_event(self, name, **data):
        if name == "wake":
            self.task += 1
            self.set_state("RESPONDING")
            event, turn_to = data["event"], data["turn_to"]
            self.log("wake", wake_event=event, turn_to_deg=None if turn_to is None else math.degrees(turn_to))
        elif name == "listening":
            self.set_state("LISTENING")
            self.log("listening")
        elif name == "no_command":
            self.log("no_command")
            self.set_state("IDLE")
        elif name == "command":
            self.set_state("UNDERSTANDING")
            plan, direction = data["plan"], data["user_direction"]
            after_deg = None if direction is None else round(math.degrees(direction.yaw_rad), 1)
            self.log("command", text=data["text"], plan=plan.model_dump() if plan else None,
                     user_after_turn_deg=after_deg,
                     user_after_turn_confidence=None if direction is None else round(direction.confidence, 2))
            if after_deg is not None:
                print(f"  [align] user at {after_deg:+.0f} deg after the turn (0 = facing them)")
            if plan and any(step.action == "stop" for step in plan.steps):
                self.stop_base()
                self.log("stopped")
            elif plan and plan.understood:
                self.set_state("EXECUTING")
                self.log("execute", note="navigation and arm not connected; plan printed only")
            self.set_state("IDLE")


def find_base_port():
    """COM port of the base adapter, found by its USB serial number, or None."""
    from serial.tools import list_ports
    return next((p.device for p in list_ports.comports() if p.serial_number == BASE_ADAPTER_SERIAL), None)


def open_base(args):
    """odometry/base.py's Controller on the real base, or a simulated one."""
    if args.no_base:
        print("Base:    simulated")
        return base_turn.SimulatedController()
    sys.path.insert(0, str(ROOT / "odometry"))
    import base as odometry_base
    from phone_imu import PhoneImu
    port = args.port or find_base_port()
    if port is None:
        sys.exit(f"Base adapter (serial {BASE_ADAPTER_SERIAL}) not found; plug it in or pass --port.")
    base = odometry_base.Base(port)
    base.enable(True)
    imu = PhoneImu() if args.phone else None
    print(f"Base:    {port}, heading from {'phone compass + wheels' if imu else 'wheel encoders'}")
    return odometry_base.Controller(base, None, imu)  # the mouse only matters for translation


def start_mic(args):
    """Use --xvf-url if given, else start the Windows mic service in this process."""
    if args.xvf_url:
        return None
    from xvf_windows import WindowsMicService
    service = WindowsMicService().start()
    print(f"Mic:     {service.device_name} (device {service.device})")
    args.xvf_url = service.url
    time.sleep(1.5)  # let the first audio blocks and telemetry arrive
    return service


def tracking(url):
    with urlopen(f"{url}/api/tracking", timeout=2) as r:
        return json.load(r)


def collect_device_angles(url, seconds=SAMPLE_SECONDS):
    """Device angles (deg) while the user speaks, one per new measurement."""
    angles, seen, end = [], set(), time.monotonic() + seconds
    while time.monotonic() < end:
        t = tracking(url)
        angle, stamp = t.get("target_azimuth_device"), t.get("measurement_stamp")
        if t.get("valid") and angle is not None and stamp not in seen:
            seen.add(stamp)
            angles.append(float(angle))
        time.sleep(0.1)
    return angles


def measure(url, prompt):
    while True:
        input(f"\n{prompt}\nPress Enter, then talk steadily for {SAMPLE_SECONDS:.0f} s (for example, count to ten).")
        angles = collect_device_angles(url)
        if len(angles) < calibration.MIN_SAMPLES:
            print(f"  only {len(angles)} readings; speak louder or closer and try again")
            continue
        centre, inliers = calibration.main_cluster(angles)
        share = len(inliers) / len(angles)
        print(f"  {len(angles)} readings by direction (deg): {calibration.histogram(angles)}")
        if len(inliers) < calibration.MIN_SAMPLES or share < calibration.MIN_INLIER_FRACTION:
            print(f"  only {len(inliers)} of {len(angles)} readings agree (within {calibration.CLUSTER_DEG} deg); "
                  "the mic is hearing other sounds or echoes. Try again, closer and louder.")
            continue
        print(f"  device angle {centre:.1f} deg ({len(inliers)} of {len(angles)} readings agree)")
        return centre


def cmd_calibrate(args):
    controller = open_base(args)
    service = start_mic(args)
    turner = base_turn.BaseTurner(controller, max_rate=math.radians(args.turn_rate))
    try:
        front = measure(args.xvf_url, "Stand about 1 m in front of the robot (where the camera points).")
        input(f"\nThe robot will now turn LEFT by {math.degrees(calibration.TURN):.0f} deg. Stay where you are. "
              "Press Enter to turn.")
        turned = turner.turn(calibration.TURN)
        print(f"  turned {math.degrees(turned):+.1f} deg")
        after = measure(args.xvf_url, "Stay where you are (you are now on the robot's right).")
        input("\nThe robot will now turn back. Press Enter to turn.")
        turner.turn(-turned)
        back = measure(args.xvf_url, "Stay where you are (the robot faces you again).")
        result = calibration.solve(front, math.degrees(turned), after, back)
        print(f"\noffset {result['offset_deg']:.1f} deg, sign {result['sign']:+d}, "
              f"scale {result['scale']:.2f}, repeat error {result.get('repeat_error_deg', 0):+.1f} deg")
        for problem in result["problems"]:
            print(f"  WARNING: {problem}")
        if input("Save this calibration? [y/N] ").strip().lower() != "y":
            print("Not saved.")
            return
        body = json.dumps({"action": "set_offset", "offset_deg": result["offset_deg"]}).encode()
        urlopen(Request(f"{args.xvf_url}/api/orientation", data=body,
                        headers={"Content-Type": "application/json"}), timeout=5).read()
        calibration.save(result)
        print(f"Saved: offset in sound_localization/orientation.json, sign in {calibration.CALIBRATION_FILE.name}")
    finally:
        controller.shutdown()
        if service:
            service.stop()


def cmd_turn_test(args):
    controller = open_base(args)
    turner = base_turn.BaseTurner(controller, max_rate=math.radians(args.turn_rate))
    try:
        input(f"The base will turn {args.degrees:+.0f} deg ({'left' if args.degrees > 0 else 'right'}). "
              "Clear the area or lift the wheels, then press Enter.")
        turned = turner.turn(math.radians(args.degrees))
        print(f"Measured turn: {math.degrees(turned):+.1f} deg. Check that the robot really turned "
              f"{'left (counter-clockwise from above)' if args.degrees > 0 else 'right (clockwise from above)'}.")
    finally:
        controller.shutdown()


def cmd_run(args):
    import voice_command
    sign = calibration.load_sign()
    if sign is None:
        print("Direction not calibrated yet: run `task_manager.py calibrate` first for a real turn.")
    else:
        args.doa_sign = sign
    controller = open_base(args)
    service = start_mic(args)
    args.audio_source = "xvf"
    log_path = LOG_DIR / f"{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    manager = TaskManager(base_turn.BaseTurner(controller, max_rate=math.radians(args.turn_rate)),
                          stop_base=lambda: controller.command(0.0, 0.0, 0.0), log_path=log_path,
                          min_turn_deg=args.min_turn)
    print(f"Log:     {log_path.relative_to(ROOT)}")
    try:
        voice_command.run(args, manager, manager.on_event)
    finally:
        controller.shutdown()
        if service:
            service.stop()


def add_common(parser, xvf_url=True):
    parser.add_argument("--no-base", action="store_true", help="simulate the base instead of driving it")
    parser.add_argument("--port", help="base serial port (default: found by the adapter's serial number)")
    parser.add_argument("--phone", action="store_true", help="also use the phone compass for heading")
    parser.add_argument("--turn-rate", type=float, default=math.degrees(base_turn.MAX_RATE),
                        help="max turn speed, deg/s")
    if xvf_url:
        parser.add_argument("--xvf-url", help="use a running mic service instead of starting one")
    return parser


def build_parser():
    import voice_command
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    # run takes all of voice_command's options; its --xvf-url means "use a running mic service".
    run = add_common(sub.add_parser("run", parents=[voice_command.build_parser()], help="the full loop"),
                     xvf_url=False)
    run.set_defaults(xvf_url=None)
    run.add_argument("--min-turn", type=float, default=MIN_TURN_DEG, help="skip turns smaller than this, deg")
    add_common(sub.add_parser("calibrate", help="line up mic directions with base turns"))
    test = add_common(sub.add_parser("turn-test", help="turn the base by a given angle"))
    test.add_argument("degrees", type=float)
    return parser


def main():
    args = build_parser().parse_args()
    {"run": cmd_run, "calibrate": cmd_calibrate, "turn-test": cmd_turn_test}[args.command](args)


if __name__ == "__main__":
    main()
