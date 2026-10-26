#!/usr/bin/env python3
"""Record a matched leader/follower pose, and compare recorded poses.

The offset between a leader and follower joint is a constant, so measuring it
in two clearly different (but matched) poses validates the mapping without
powering the follower: offsets that agree mean the match and the joint
direction are right; one that shifts means that joint is mismatched or runs
the opposite way.

    python snapshot.py --label A --port COM4
    python snapshot.py --label B --port COM4
    python snapshot.py --compare A B
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leader_bus import LeaderArm              # noqa: E402
from robot_api import RobotClient, DEFAULT_HOST  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP_PATH = os.path.join(HERE, "snapshots.json")


def load():
    if os.path.exists(SNAP_PATH):
        with open(SNAP_PATH) as f:
            return json.load(f)
    return {}


def save(d):
    with open(SNAP_PATH, "w") as f:
        json.dump(d, f, indent=2)


def take(args):
    bot = RobotClient(args.host, args.user, args.password)
    bot.login()
    fol_acc, lead_acc = {}, {}
    with LeaderArm(args.port) as leader:
        for _ in range(args.samples):
            for j, v in bot.follower_pose_live().items():
                if v is not None:
                    fol_acc.setdefault(j, []).append(v)
            lp = leader.pose()
            for j, v in lp.items():
                if v is not None:
                    lead_acc.setdefault(j, []).append(v)
            time.sleep(0.1)

    def avg(d):
        return {j: round(sum(v) / len(v)) for j, v in d.items()}

    fol, lead = avg(fol_acc), avg(lead_acc)
    joints = sorted(set(fol) & set(lead))
    if len(joints) < 6:
        print(f"WARNING: only {len(joints)} joints answered on both arms")
    snap = {
        "taken": time.strftime("%Y-%m-%d %H:%M:%S"),
        "leader": {str(j): lead[j] for j in joints},
        "follower": {str(j): fol[j] for j in joints},
        "offsets": {str(j): fol[j] - lead[j] for j in joints},
    }
    d = load()
    d[args.label] = snap
    save(d)
    print(f"--- snapshot '{args.label}' ---")
    print(" joint  leader  follower   offset")
    for j in joints:
        print(f"   J{j}  {lead[j]:>6}  {fol[j]:>8}  {fol[j] - lead[j]:>+7}")
    print(f"saved to {SNAP_PATH}")


def compare(args):
    d = load()
    a, b = args.compare
    if a not in d or b not in d:
        sys.exit(f"need both snapshots; have: {sorted(d)}")
    oa, ob = d[a]["offsets"], d[b]["offsets"]
    la, lb = d[a]["leader"], d[b]["leader"]
    print(f"comparing '{a}' vs '{b}'")
    print(" joint   offsetA   offsetB     delta  leader_moved   verdict")
    worst = []
    for k in sorted(oa, key=int):
        if k not in ob:
            continue
        delta = ob[k] - oa[k]
        moved = lb[k] - la[k]
        if abs(moved) < 60:
            verdict = "pose barely changed - inconclusive"
        elif abs(delta) <= 60:
            verdict = "OK"
        elif abs(delta) > 1.4 * abs(moved):
            verdict = "LIKELY INVERTED"
        else:
            verdict = "MISMATCHED"
        if verdict not in ("OK",):
            worst.append((k, verdict, delta, moved))
        print(f"   J{k}  {oa[k]:>+8}  {ob[k]:>+8}  {delta:>+8}  {moved:>+12}   {verdict}")
    print()
    if not worst:
        print("ALL JOINTS CONSISTENT - mapping validated, offsets are trustworthy")
    else:
        for k, v, delta, moved in worst:
            print(f"J{k}: {v} (offset shifted {delta:+}, leader moved {moved:+})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=None)
    ap.add_argument("--compare", nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--user", default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()
    if args.compare:
        compare(args)
    elif args.label:
        take(args)
    else:
        ap.error("give --label to record, or --compare A B")


if __name__ == "__main__":
    main()
