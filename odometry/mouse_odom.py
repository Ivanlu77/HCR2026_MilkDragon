"""Read raw dx/dy from one specific mouse via Windows Raw Input (other mice ignored).

Usage: python mouse_odom.py [seconds] [device_substring]
"""
import ctypes, sys, threading, time
from ctypes import wintypes as wt

DEFAULT_MATCH = "VID_03F0&PID_094A"  # HP wired mouse mounted on the chassis

user32 = ctypes.WinDLL("user32", use_last_error=True)
WM_INPUT, RID_INPUT, RIDI_DEVICENAME, RIM_TYPEMOUSE = 0x00FF, 0x10000003, 0x20000007, 0
RIDEV_INPUTSINK, HWND_MESSAGE = 0x100, wt.HWND(-3)

class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", wt.USHORT), ("usUsage", wt.USHORT),
                ("dwFlags", wt.DWORD), ("hwndTarget", wt.HWND)]

class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", wt.DWORD), ("dwSize", wt.DWORD),
                ("hDevice", wt.HANDLE), ("wParam", wt.WPARAM)]

class RAWMOUSE(ctypes.Structure):
    _fields_ = [("usFlags", wt.USHORT), ("ulButtons", wt.ULONG), ("ulRawButtons", wt.ULONG),
                ("lLastX", wt.LONG), ("lLastY", wt.LONG), ("ulExtraInformation", wt.ULONG)]

class RAWINPUT(ctypes.Structure):
    _fields_ = [("header", RAWINPUTHEADER), ("mouse", RAWMOUSE)]

user32.CreateWindowExW.restype = wt.HWND
user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
user32.GetRawInputData.argtypes = [wt.HANDLE, wt.UINT, wt.LPVOID, ctypes.POINTER(wt.UINT), wt.UINT]
user32.GetRawInputDeviceInfoW.argtypes = [wt.HANDLE, wt.UINT, wt.LPVOID, ctypes.POINTER(wt.UINT)]
user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]


class RawMouseReader:
    """Background thread accumulating raw counts from the mouse whose device path contains `match`."""

    def __init__(self, match=DEFAULT_MATCH):
        self.match = match.upper()
        self.x = self.y = self.events = 0
        self.last_event_time = 0.0
        self.lock = threading.Lock()
        self._names = {}
        self._ready = threading.Event()
        self.error = None
        threading.Thread(target=self._run, daemon=True).start()
        self._ready.wait(2)

    def _device_name(self, h):
        if h not in self._names:
            n = wt.UINT(0)
            user32.GetRawInputDeviceInfoW(h, RIDI_DEVICENAME, None, ctypes.byref(n))
            buf = ctypes.create_unicode_buffer(n.value + 1)
            user32.GetRawInputDeviceInfoW(h, RIDI_DEVICENAME, buf, ctypes.byref(n))
            self._names[h] = buf.value.upper()
        return self._names[h]

    def _run(self):
        # Raw input is delivered to the thread that owns the target window, so create it here.
        hwnd = user32.CreateWindowExW(0, "STATIC", "raw_mouse", 0, 0, 0, 0, 0, HWND_MESSAGE, None, None, None)
        rid = RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd)  # generic desktop / mouse
        if not user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(rid)):
            self.error = f"RegisterRawInputDevices failed: {ctypes.get_last_error()}"
        self._ready.set()
        msg, ri = wt.MSG(), RAWINPUT()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_INPUT:
                size = wt.UINT(ctypes.sizeof(ri))
                user32.GetRawInputData(msg.lParam, RID_INPUT, ctypes.byref(ri), ctypes.byref(size),
                                       ctypes.sizeof(RAWINPUTHEADER))
                if ri.header.dwType == RIM_TYPEMOUSE and self.match in self._device_name(ri.header.hDevice):
                    with self.lock:
                        self.x += ri.mouse.lLastX
                        self.y += ri.mouse.lLastY
                        self.events += 1
                        self.last_event_time = time.time()
            user32.DispatchMessageW(ctypes.byref(msg))

    def read(self):
        with self.lock:
            return self.x, self.y, self.events

    def reset(self):
        with self.lock:
            self.x = self.y = 0


def main():
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 20
    reader = RawMouseReader(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MATCH)
    if reader.error:
        sys.exit(reader.error)
    print(f"Listening {duration:.0f}s for device matching {reader.match} ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < duration:
        time.sleep(0.5)
        x, y, events = reader.read()
        print(f"t={time.time() - t0:5.1f}s  x={x:7d}  y={y:7d}  events={events}", flush=True)
    x, y, events = reader.read()
    print(f"DONE  total x={x}  y={y}  events={events}")


if __name__ == "__main__":
    main()
