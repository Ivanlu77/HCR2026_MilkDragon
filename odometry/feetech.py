"""Minimal Feetech STS/SCS bus-servo protocol (ping / read / write / sync write)."""
import threading
import serial

PING, READ, WRITE, SYNC_WRITE = 0x01, 0x02, 0x03, 0x83
BROADCAST = 0xFE

# STS3215 control table
TORQUE_ENABLE, ACCELERATION, GOAL_SPEED = 40, 41, 46
PRESENT_POSITION, PRESENT_SPEED, PRESENT_VOLTAGE = 56, 58, 62


def encode_signed(v, sign_bit=15):
    """Feetech sign-magnitude encoding."""
    v = int(round(v))
    mag = min(abs(v), (1 << sign_bit) - 1)
    return mag | (1 << sign_bit) if v < 0 else mag


def decode_signed(v, sign_bit=15):
    return -(v & ((1 << sign_bit) - 1)) if v & (1 << sign_bit) else v


class FeetechBus:
    def __init__(self, port, baud=1_000_000):
        self.s = serial.Serial(port, baud, timeout=0.02)
        self.lock = threading.Lock()

    @staticmethod
    def _pkt(sid, ins, params=b""):
        body = bytes([sid, len(params) + 2, ins]) + bytes(params)
        return b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])

    def _status(self, sid, n):
        r = self.s.read(6 + n)
        k = r.find(b"\xff\xff" + bytes([sid]))
        if k < 0 or len(r) < k + 6 + n:
            return None
        body = r[k + 2:k + 5 + n]
        if (~sum(body)) & 0xFF != r[k + 5 + n]:
            return None
        return r[k + 5:k + 5 + n]

    def ping(self, sid):
        with self.lock:
            self.s.reset_input_buffer()
            self.s.write(self._pkt(sid, PING))
            return self._status(sid, 0) is not None

    def read(self, sid, addr, n):
        with self.lock:
            self.s.reset_input_buffer()
            self.s.write(self._pkt(sid, READ, [addr, n]))
            return self._status(sid, n)

    def read_u16(self, sid, addr):
        r = self.read(sid, addr, 2)
        return None if r is None else r[0] | r[1] << 8

    def write(self, sid, addr, data):
        with self.lock:
            self.s.reset_input_buffer()
            self.s.write(self._pkt(sid, WRITE, [addr, *data]))
            return self._status(sid, 0) is not None

    def sync_write(self, addr, items):
        """items: {id: bytes}, all the same length. No status reply."""
        n = len(next(iter(items.values())))
        params = [addr, n]
        for sid, data in items.items():
            params += [sid, *data]
        with self.lock:
            self.s.write(self._pkt(BROADCAST, SYNC_WRITE, params))

    def close(self):
        self.s.close()
