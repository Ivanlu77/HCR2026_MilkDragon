"""
The robot's two OAK-D cameras, told apart by serial number. No ROS imports.

* ``NAV_OAK``, behind the USB hub: navigation (the DepthAI ROS driver,
  RTAB-Map, the obstacle cloud, object alignment) and the arm's head
  camera.
* ``GAZE_OAK``, plugged in directly: gaze detection only.

Every program that opens an OAK-D opens one of these by serial: opening
"the first free one" would take the other camera when its own is busy.
Swap a camera: change the serial here (``lsusb`` shows vendor 03e7; the
serial is in /sys/bus/usb/devices/*/serial while the camera runs).
"""

from pathlib import Path

NAV_OAK = '14442C10315F65D300'
GAZE_OAK = '14442C10A1CAC7D200'
# Both cameras run at once only with at least this link speed (Mbit/s):
# USB 3. At USB 2 (480) they would share too little.
CONCURRENT_MIN_MBPS = 5000
# The USB name DepthAI reports for a link, in Mbit/s.
DAI_SPEEDS = {'LOW': 1.5, 'FULL': 12, 'HIGH': 480, 'SUPER': 5000,
              'SUPER_PLUS': 10000}


def usb_speed(serial, root='/sys/bus/usb/devices'):
    """
    Return the USB link speed of a running OAK-D in Mbit/s, or None.

    A camera nobody has opened shows only its boot loader (product 2485,
    always USB 2, another serial): None until a program opens it.
    """
    for device in Path(root).glob('*'):
        try:
            if (device / 'idVendor').read_text().strip() != '03e7':
                continue
            if (device / 'serial').read_text().strip() != serial:
                continue
            return float((device / 'speed').read_text().strip())
        except (OSError, ValueError):
            continue
    return None


def available(dai, serial):
    """Return whether the OAK-D with this serial is free to open."""
    for info in dai.Device.getAllAvailableDevices():
        found = (info.getDeviceId() if hasattr(info, 'getDeviceId')
                 else info.getMxId())
        if found == serial:
            return True
    return False


def pipeline(dai, serial):
    """Return a ``dai.Pipeline`` on this OAK-D ('' = the first free one)."""
    if not serial:
        return dai.Pipeline()
    return dai.Pipeline(dai.Device(dai.DeviceInfo(serial)))
