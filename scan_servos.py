#!/usr/bin/env python3
# READ-ONLY Feetech bus scan. Pings servos and reads telemetry.
# Does NOT enable torque or write any goal position. Motors will not move.
import sys
from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
BAUDS = [1000000, 500000, 250000, 115200]
IDS = list(range(1, 13))

# STS3215 control table (read-only addresses)
ADDR_POS = 56   # 2 bytes
ADDR_VOLT = 62  # 1 byte
ADDR_TEMP = 63  # 1 byte

ph = PortHandler(PORT)
if not ph.openPort():
    print("ERROR: cannot open", PORT); sys.exit(1)

found_baud = None
for end in (0, 1):
  pk = PacketHandler(end)  # 0=STS/SMS, 1=SCS
  for baud in BAUDS:
    ph.setBaudRate(baud)
    hits = []
    for sid in IDS:
        model, comm, err = pk.ping(ph, sid)
        if comm == COMM_SUCCESS:
            hits.append((sid, model))
    if hits:
        found_baud = (baud, end)
        print(f"(protocol end={end})")
        print(f"=== Responding at baud {baud} ===")
        print(f"{'ID':>3} {'model':>6} {'pos(0-4095)':>12} {'volt(V)':>8} {'temp(C)':>8}")
        for sid, model in hits:
            pos, c1, e1 = pk.read2ByteTxRx(ph, sid, ADDR_POS)
            volt, c2, e2 = pk.read1ByteTxRx(ph, sid, ADDR_VOLT)
            temp, c3, e3 = pk.read1ByteTxRx(ph, sid, ADDR_TEMP)
            posd = pos if c1 == COMM_SUCCESS else -1
            voltd = (volt / 10.0) if c2 == COMM_SUCCESS else -1
            tempd = temp if c3 == COMM_SUCCESS else -1
            print(f"{sid:>3} {model:>6} {posd:>12} {voltd:>8.1f} {tempd:>8}")
        break
  if found_baud:
    break

ph.closePort()
if not found_baud:
    print("No servos responded on any baud. Check wiring/power.")
else:
    print(f"\nTotal servos found: communication OK at {found_baud} baud. (read-only, nothing moved)")
