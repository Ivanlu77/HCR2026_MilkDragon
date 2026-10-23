#!/usr/bin/env python3
"""READ-ONLY Feetech STS/SMS bus scan over a Windows COM port.

Implements just enough of the Feetech serial protocol (PING + READ) with
pyserial, so no vendor SDK is needed. Sends no write/torque/goal commands,
so the motors cannot move.

Usage: python scan_servos_win.py [COM4] [max_id]
"""
import sys
import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM4"
MAX_ID = int(sys.argv[2]) if len(sys.argv) > 2 else 20
BAUDS = [1000000, 500000, 250000, 115200, 57600]

ADDR_POS, ADDR_VOLT, ADDR_TEMP = 56, 62, 63  # STS3215 read-only registers


def _chk(vals):
    return (~sum(vals)) & 0xFF


def _txrx(ser, packet, expect_params):
    ser.reset_input_buffer()
    ser.write(packet)
    # response: FF FF ID LEN ERR [params] CHK
    need = 6 + expect_params
    data = ser.read(need)
    if len(data) < need:
        return None
    i = data.find(b"\xff\xff")
    if i < 0 or len(data) < i + need:
        return None
    body = data[i + 2:]
    sid, length, err = body[0], body[1], body[2]
    params = body[3:3 + expect_params]
    got = body[3 + expect_params] if len(body) > 3 + expect_params else None
    if got is None or got != _chk([sid, length, err] + list(params)):
        return None
    return err, params


def ping(ser, sid):
    pkt = bytes([0xFF, 0xFF, sid, 0x02, 0x01, _chk([sid, 0x02, 0x01])])
    return _txrx(ser, pkt, 0) is not None


def read_bytes(ser, sid, addr, count):
    pkt = bytes([0xFF, 0xFF, sid, 0x04, 0x02, addr, count,
                 _chk([sid, 0x04, 0x02, addr, count])])
    r = _txrx(ser, pkt, count)
    return r[1] if r else None


def main():
    for baud in BAUDS:
        try:
            ser = serial.Serial(PORT, baud, timeout=0.05)
        except Exception as e:  # noqa: BLE001
            print(f"ERROR: cannot open {PORT}: {e}")
            return
        hits = [sid for sid in range(1, MAX_ID + 1) if ping(ser, sid)]
        if hits:
            print(f"=== {PORT} @ {baud} baud: {len(hits)} servo(s) ===")
            print(f"{'ID':>3} {'pos(0-4095)':>12} {'volt(V)':>8} {'temp(C)':>8}")
            for sid in hits:
                p = read_bytes(ser, sid, ADDR_POS, 2)
                v = read_bytes(ser, sid, ADDR_VOLT, 1)
                t = read_bytes(ser, sid, ADDR_TEMP, 1)
                pos = (p[0] | (p[1] << 8)) if p else -1          # little-endian
                volt = (v[0] / 10.0) if v else -1
                temp = t[0] if t else -1
                print(f"{sid:>3} {pos:>12} {volt:>8.1f} {temp:>8}")
            ser.close()
            print("\n(read-only: nothing was moved)")
            return
        ser.close()
    print(f"No servos answered on {PORT} at any baud. Check power/wiring.")


if __name__ == "__main__":
    main()
