"""Read a hand-moved Feetech leader arm over a serial port.

Implements only PING and READ from the Feetech STS/SMS protocol, so a leader
arm needs no vendor SDK — and, because nothing is ever written, its torque
stays off and it remains back-drivable.
"""
import serial

ADDR_POS = 56        # Present_Position, 2 bytes little-endian
ADDR_VOLT = 62       # Present_Voltage, 1 byte (decivolts)
DEFAULT_BAUD = 1_000_000


def _chk(vals):
    return (~sum(vals)) & 0xFF


class LeaderArm:
    def __init__(self, port, ids=(1, 2, 3, 4, 5, 6), baud=DEFAULT_BAUD, timeout=0.05):
        self.ids = list(ids)
        self.ser = serial.Serial(port, baud, timeout=timeout)

    def close(self):
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- low level ----
    def _txrx(self, sid, packet, n_params):
        self.ser.reset_input_buffer()
        self.ser.write(packet)
        need = 6 + n_params
        data = self.ser.read(need)
        i = data.find(b"\xff\xff")
        if i < 0 or len(data) < i + need:
            return None
        b = data[i + 2:]
        params = list(b[3:3 + n_params])
        if _chk([b[0], b[1], b[2]] + params) != b[3 + n_params]:
            return None
        return params

    def ping(self, sid):
        pkt = bytes([0xFF, 0xFF, sid, 0x02, 0x01, _chk([sid, 0x02, 0x01])])
        return self._txrx(sid, pkt, 0) is not None

    def read_reg(self, sid, addr, count):
        pkt = bytes([0xFF, 0xFF, sid, 0x04, 0x02, addr, count,
                     _chk([sid, 0x04, 0x02, addr, count])])
        return self._txrx(sid, pkt, count)

    # ---- high level ----
    def position(self, sid, retries=2):
        for _ in range(retries + 1):
            p = self.read_reg(sid, ADDR_POS, 2)
            if p:
                return p[0] | (p[1] << 8)
        return None

    def voltage(self, sid):
        v = self.read_reg(sid, ADDR_VOLT, 1)
        return v[0] / 10.0 if v else None

    def pose(self):
        """{id: ticks} for every joint, or None for a joint that did not answer."""
        return {i: self.position(i) for i in self.ids}

    def pose_strict(self):
        """Like pose() but returns None if any joint failed to answer."""
        p = self.pose()
        return None if any(v is None for v in p.values()) else p
