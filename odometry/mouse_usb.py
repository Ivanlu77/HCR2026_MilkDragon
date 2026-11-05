"""Read the chassis odometry mouse directly over USB (WinUSB driver via Zadig), so it never moves the cursor.

Usage: python mouse_usb.py [seconds]
Same interface as mouse_odom.RawMouseReader: read(), reset(), error, last_event_time.
"""
import struct, sys, threading, time
import usb.core, usb.util, libusb_package

VID, PID = 0x03F0, 0x094A
HID_SET_PROTOCOL, BOOT_PROTOCOL = 0x0B, 0


class UsbMouseReader:
    def __init__(self, vid=VID, pid=PID):
        self.match = f"USB {vid:04X}:{pid:04X}"
        self.x = self.y = self.events = 0
        self.last_event_time = 0.0
        self.lock = threading.Lock()
        self.error = None
        try:
            self._open(vid, pid)
        except Exception as e:  # missing device / not on WinUSB yet
            self.error = f"{self.match}: {e}"
            return
        threading.Thread(target=self._run, daemon=True).start()

    def _open(self, vid, pid):
        dev = libusb_package.find(idVendor=vid, idProduct=pid)
        if dev is None:
            raise RuntimeError("device not found")
        try:
            dev.set_configuration()
        except usb.core.USBError as e:
            raise RuntimeError(f"cannot open ({e}); is the WinUSB driver installed with Zadig?") from e
        intf = dev.get_active_configuration()[(0, 0)]
        self.ep = usb.util.find_descriptor(
            intf, custom_match=lambda ep: usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_IN)
        # Boot protocol gives a fixed report: [buttons, dx:int8, dy:int8, ...]
        self.boot = intf.bInterfaceSubClass == 1
        if self.boot:
            dev.ctrl_transfer(0x21, HID_SET_PROTOCOL, BOOT_PROTOCOL, intf.bInterfaceNumber, None)
        self.dev = dev

    def _run(self):
        while True:
            try:
                r = bytes(self.ep.read(self.ep.wMaxPacketSize, timeout=1000))
            except usb.core.USBTimeoutError:
                continue
            except usb.core.USBError as e:
                self.error = f"{self.match}: {e}"
                return
            if not self.boot or len(r) < 3:
                self.error = f"non-boot report, raw={r.hex(' ')}"
                continue
            dx, dy = struct.unpack_from("<bb", r, 1)
            with self.lock:
                self.x += dx
                self.y += dy
                self.events += 1
                self.last_event_time = time.time()

    def read(self):
        with self.lock:
            return self.x, self.y, self.events

    def reset(self):
        with self.lock:
            self.x = self.y = 0


def main():
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 20
    reader = UsbMouseReader()
    if reader.error:
        sys.exit(reader.error)
    print(f"Listening {duration:.0f}s on {reader.match} (boot={reader.boot}) ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < duration:
        time.sleep(0.5)
        x, y, events = reader.read()
        print(f"t={time.time() - t0:5.1f}s  x={x:7d}  y={y:7d}  events={events}", flush=True)


if __name__ == "__main__":
    main()
