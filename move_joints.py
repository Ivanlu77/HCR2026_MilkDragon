#!/usr/bin/env python3
# Gently move arm joints one at a time, holding the rest. Returns each to origin.
import sys, time
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech.feetech import FeetechMotorsBus

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM2"
JOINTS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3, 4, 5]
DELTA = int(sys.argv[3]) if len(sys.argv) > 3 else 150
ALL = [1, 2, 3, 4, 5, 6]

motors = {f"j{i}": Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for i in ALL}
bus = FeetechMotorsBus(port=PORT, motors=motors)
bus.connect(handshake=False)

def rd(name, m):
    try: return bus.read(name, m, normalize=False)
    except Exception as e: return f"<err>"

print("start positions:", {i: rd("Present_Position", f"j{i}") for i in ALL})
try:
    for i in ALL:
        bus.enable_torque(f"j{i}")
    print("all torque enabled (holding pose)")
    for jid in JOINTS:
        m = f"j{jid}"
        p0 = rd("Present_Position", m)
        if not isinstance(p0, int):
            print(f"joint {jid}: cannot read pos, skip"); continue
        tgt = p0 + DELTA
        print(f"joint {jid}: {p0} -> {tgt}")
        bus.write("Goal_Position", m, tgt, normalize=False)
        time.sleep(0.7)
        print(f"   mid: {rd('Present_Position', m)}")
        bus.write("Goal_Position", m, p0, normalize=False)
        time.sleep(0.7)
        print(f"   back: {rd('Present_Position', m)}")
finally:
    for i in ALL:
        try: bus.disable_torque(f"j{i}")
        except Exception: pass
    print("all torque disabled")
    try: bus.disconnect()
    except Exception: pass
print("JOINTS DONE")
