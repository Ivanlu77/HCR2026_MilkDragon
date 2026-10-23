#!/usr/bin/env python3
"""Show leader and follower joint positions side by side, live.

Use it while matching the two arms by hand before calibrating: the 'diff'
column is what the calibration offset would become. Read-only on both arms.

    python compare.py --port COM4 --loops 1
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
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--user", default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    saved = {}
    if os.path.exists(CALIB_PATH):
        with open(CALIB_PATH) as f:
            saved = {int(k): v for k, v in json.load(f)["offsets"].items()}

    bot = RobotClient(args.host, args.user, args.password)
    bot.login()
    with LeaderArm(args.port) as leader:
        for n in range(args.loops):
            fol = bot.follower_pose_live()
            lead = leader.pose()
            print(f"--- reading {n + 1} ---")
            print(" joint  leader  follower     diff   saved_offset   drift")
            for j in sorted(fol):
                l, f = lead.get(j), fol.get(j)
                if l is None or f is None:
                    print(f"   J{j}  {str(l):>6}  {str(f):>8}        -")
                    continue
                diff = f - l
                so = saved.get(j)
                drift = "" if so is None else f"{diff - so:+6}"
                print(f"   J{j}  {l:>6}  {f:>8}  {diff:>+7}   "
                      f"{('' if so is None else format(so, '+6'))}   {drift}")
            if n + 1 < args.loops:
                time.sleep(args.interval)


if __name__ == "__main__":
    main()
