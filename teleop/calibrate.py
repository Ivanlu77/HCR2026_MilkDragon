#!/usr/bin/env python3
"""Calibrate a leader arm against the follower arm.

Both arms are the same mechanical design, so each joint differs only by a
fixed zero offset. Pose BOTH arms the same way by hand, run this once, and it
records offset[j] = follower[j] - leader[j].

Nothing is written to either arm: the follower is only read through the
control server, and the leader is read-only by nature.

    python calibrate.py --port COM4 --host http://192.168.55.1:8000
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leader_bus import LeaderArm              # noqa: E402
from robot_api import RobotClient, DEFAULT_HOST  # noqa: E402

CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4", help="leader arm serial port")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--user", default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--samples", type=int, default=5, help="averaged readings")
    ap.add_argument("--out", default=CALIB_PATH)
    args = ap.parse_args()

    bot = RobotClient(args.host, args.user, args.password)
    bot.login()
    print(f"logged in to {args.host} as {bot.user} ({bot.role})")

    follower = bot.follower_pose_live()
    missing = [j for j, v in follower.items() if v is None]
    if missing:
        sys.exit(f"follower joints not answering: {missing}\n"
                 "Power the follower arm (needs 6-12V) and check its USB cable, then retry.")
    print("follower pose:", follower)

    with LeaderArm(args.port) as leader:
        volts = [v for v in (leader.voltage(i) for i in leader.ids) if v]
        print(f"leader on {args.port}, {len(volts)}/6 joints answering"
              + (f", {min(volts):.1f}V" if volts else ""))
        acc = {}
        for n in range(args.samples):
            p = leader.pose_strict()
            if p is None:
                sys.exit("leader arm did not answer on every joint; check its USB/power")
            for j, v in p.items():
                acc.setdefault(j, []).append(v)
            time.sleep(0.05)
    lead = {j: round(sum(v) / len(v)) for j, v in acc.items()}
    print("leader pose:  ", lead)

    offsets = {str(j): follower[j] - lead[j] for j in sorted(lead)}
    data = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "leader_port": args.port,
        "host": args.host,
        "leader_pose": {str(k): v for k, v in lead.items()},
        "follower_pose": {str(k): v for k, v in follower.items()},
        "offsets": offsets,
        "note": "follower_target = leader_position + offsets[joint]",
    }
    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)

    print("\n joint  leader  follower   offset")
    for j in sorted(lead):
        print(f"   J{j}  {lead[j]:>6}  {follower[j]:>8}  {offsets[str(j)]:>+7}")
    spread = max(abs(v) for v in offsets.values())
    print(f"\nsaved -> {args.out}")
    if spread > 1500:
        print("WARNING: an offset is very large. Were both arms really in the same "
              "pose? A wrong offset will drive the follower into its limits.")


if __name__ == "__main__":
    main()
