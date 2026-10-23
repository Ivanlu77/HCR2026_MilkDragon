#!/usr/bin/env python3
# Gentle, bounded move of ONE base wheel servo, then stop + disable torque.
import sys, time
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech.feetech import FeetechMotorsBus

PORT = sys.argv[2] if len(sys.argv) > 2 else "/dev/ttyACM0"
WID = int(sys.argv[1]) if len(sys.argv) > 1 else 7   # wheel id 7/8/9

bus = FeetechMotorsBus(port=PORT, motors={"w": Motor(WID, "sts3215", MotorNormMode.RANGE_M100_100)})
bus.connect(handshake=False)
print(f"connected, wheel id={WID}")

def rd(name):
    try:
        return bus.read(name, "w", normalize=False)
    except Exception as e:
        return f"<err {type(e).__name__}>"

mode = rd("Operating_Mode")
pos0 = rd("Present_Position")
volt = rd("Present_Voltage")
print(f"Operating_Mode={mode}  Present_Position={pos0}  Voltage(raw)={volt}")

moved_mode = None
try:
    bus.enable_torque("w")
    if mode == 1:
        moved_mode = "velocity"
        SPD = 1500
        print(f"velocity mode: forward raw={SPD} 1.5s, stop, reverse 1.5s ...")
        bus.write("Goal_Velocity", "w", SPD, normalize=False)
        for _ in range(3):
            time.sleep(0.5); print("   spinning fwd, pos=", rd("Present_Position"))
        bus.write("Goal_Velocity", "w", 0, normalize=False)
        time.sleep(0.5)
        bus.write("Goal_Velocity", "w", -SPD, normalize=False)
        for _ in range(3):
            time.sleep(0.5); print("   spinning rev, pos=", rd("Present_Position"))
        bus.write("Goal_Velocity", "w", 0, normalize=False)
        time.sleep(0.3)
    else:
        moved_mode = "position"
        if not isinstance(pos0, int):
            raise RuntimeError("could not read position; aborting move")
        DELTA = int(sys.argv[3]) if len(sys.argv) > 3 else 80
        target = pos0 + DELTA
        print(f"position mode: {pos0} -> {target} -> back")
        bus.write("Goal_Position", "w", target, normalize=False)
        time.sleep(0.8)
        print("  mid Present_Position =", rd("Present_Position"))
        bus.write("Goal_Position", "w", pos0, normalize=False)
        time.sleep(0.8)
finally:
    try:
        if moved_mode == "velocity":
            bus.write("Goal_Velocity", "w", 0, normalize=False)
    except Exception as e:
        print("stop warn:", e)
    try:
        bus.disable_torque("w")
        print("torque disabled")
    except Exception as e:
        print("disable warn:", e)

pos1 = rd("Present_Position")
print(f"Present_Position after = {pos1}")
try:
    bus.disconnect()
except Exception:
    pass
print(f"DONE (mode={moved_mode}). before={pos0} after={pos1}")
