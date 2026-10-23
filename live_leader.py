#!/usr/bin/env python3
"""Live read of a leader (teleop) arm's joint positions. READ-ONLY.

Move the arm by hand and watch the numbers change. Sends no writes, so
torque stays off and the arm remains back-drivable.

Usage: python live_leader.py [COM4] [seconds]
"""
import sys
import time
import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM4"
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
BAUD = 1000000
IDS = [1, 2, 3, 4, 5, 6]
ADDR_POS = 56


def _chk(vals):
    return (~sum(vals)) & 0xFF


def read_pos(ser, sid):
    pkt = bytes([0xFF, 0xFF, sid, 0x04, 0x02, ADDR_POS, 2,
                 _chk([sid, 0x04, 0x02, ADDR_POS, 2])])
    ser.reset_input_buffer()
    ser.write(pkt)
    data = ser.read(8)  # FF FF ID LEN ERR P0 P1 CHK
    i = data.find(b"\xff\xff")
    if i < 0 or len(data) < i + 8:
        return None
    b = data[i + 2:]
    if _chk([b[0], b[1], b[2], b[3], b[4]]) != b[5]:
        return None
    return b[3] | (b[4] << 8)


def main():
    ser = serial.Serial(PORT, BAUD, timeout=0.05)
    print(f"reading {PORT} for {SECONDS:.0f}s - move the arm by hand\n")
    print("   " + "".join(f"{'J'+str(i):>8}" for i in IDS))
    end = time.time() + SECONDS
    first = None
    last = None
    while time.time() < end:
        row = [read_pos(ser, i) for i in IDS]
        if first is None and all(v is not None for v in row):
            first = list(row)
        if all(v is not None for v in row):
            last = list(row)
        print("   " + "".join(f"{(v if v is not None else -1):>8}" for v in row))
        time.sleep(0.2)
    ser.close()
    if first and last:
        delta = [abs(a - b) for a, b in zip(first, last)]
        print("\nmoved (ticks) per joint:", delta)
        print("MOVEMENT DETECTED" if max(delta) > 15 else "no movement detected")


if __name__ == "__main__":
    main()
