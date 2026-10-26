#!/usr/bin/env python3
"""Stream a leader arm's pose to the follower arm over the control server.

    set ROBOT_PASS=...
    python teleop.py --port COM4 --host http://192.168.55.1:8000 --rate 30

Safety, in layers:
  * the server refuses to start unless the follower is already close to the
    leader pose, so nothing snaps across the workspace;
  * the server clamps every joint to a safe range and limits how far a joint
    may move per update, so lag or a jumpy link cannot become a lunge;
  * Ctrl+C (or any dropped connection) disarms streaming and the follower
    holds its last pose with torque still on, rather than going limp.
"""
import argparse
import json
import os
import sys
import time

import websocket  # websocket-client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leader_bus import LeaderArm              # noqa: E402
from robot_api import RobotClient, DEFAULT_HOST  # noqa: E402

CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json")


def load_calib(path):
    if not os.path.exists(path):
        sys.exit(f"no calibration at {path} - run calibrate.py first")
    with open(path) as f:
        d = json.load(f)
    return {int(k): v for k, v in d["offsets"].items()}, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--user", default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--rate", type=float, default=30.0, help="updates per second")
    ap.add_argument("--calib", default=CALIB_PATH)
    ap.add_argument("--force", action="store_true", help="seize control (admin)")
    args = ap.parse_args()

    offsets, meta = load_calib(args.calib)
    print(f"calibration from {meta.get('created')}: offsets={offsets}")

    bot = RobotClient(args.host, args.user, args.password)
    bot.login()
    bot.acquire_control(force=args.force)
    print(f"control acquired by {bot.user}")

    ws = websocket.create_connection(bot.ws_url(), timeout=5)
    ws.settimeout(0.5)
    period = 1.0 / args.rate
    sent = errs = 0
    t_report = time.time()

    try:
        with LeaderArm(args.port) as leader:
            # --- engage: wait until the follower is close to the leader pose ---
            while True:
                pose = leader.pose_strict()
                if pose is None:
                    print("leader not answering on all joints; retrying...")
                    time.sleep(0.5)
                    continue
                targets = {str(j): pose[j] + offsets.get(j, 0) for j in pose}
                ws.send(json.dumps({"type": "engage", "joints": targets}))
                reply = json.loads(ws.recv())
                if reply.get("ok"):
                    print("engaged - move the leader arm; Ctrl+C to stop")
                    break
                detail = reply.get("engage") or reply.get("error")
                print("cannot engage yet:", detail)
                print("  -> move the LEADER arm until it matches the follower's pose")
                time.sleep(1.5)

            # --- stream ---
            while True:
                t0 = time.time()
                pose = leader.pose_strict()
                if pose is not None:
                    targets = {str(j): pose[j] + offsets.get(j, 0) for j in pose}
                    ws.send(json.dumps({"type": "pose", "joints": targets}))
                    try:
                        r = json.loads(ws.recv())
                        sent += 1
                        if not r.get("ok"):
                            errs += 1
                            print("server:", r.get("error"))
                    except websocket.WebSocketTimeoutException:
                        errs += 1
                if time.time() - t_report > 2.0:
                    print(f"  {sent} updates sent, {errs} errors, "
                          f"{sent / max(1e-6, time.time() - t_report):.0f} Hz")
                    sent = errs = 0
                    t_report = time.time()
                dt = period - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)
    except KeyboardInterrupt:
        print("\nstopping (follower holds its pose)")
    finally:
        try:
            ws.send(json.dumps({"type": "release"}))
            ws.close()
        except Exception:  # noqa: BLE001
            pass
        bot.release_control()
        print("released control")


if __name__ == "__main__":
    main()
