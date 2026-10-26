"""Thin client for the robot web control server (webctl).

The USB-gadget link to the Jetson drops connections intermittently, so every
request goes through a session that retries connect/read failures.
"""
import os
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_HOST = os.environ.get("ROBOT_HOST", "http://192.168.55.1:8000")


def _session(retries=6):
    s = requests.Session()
    retry = Retry(total=retries, connect=retries, read=retries,
                  backoff_factor=0.4, allowed_methods=None,
                  status_forcelist=(502, 503, 504))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


class RobotClient:
    def __init__(self, host=DEFAULT_HOST, user=None, password=None, timeout=6):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.user = user or os.environ.get("ROBOT_USER", "admin")
        self.password = password or os.environ.get("ROBOT_PASS")
        if not self.password:
            raise SystemExit("set ROBOT_PASS (or pass --password) - no password given")
        self.http = _session()
        self.token = None
        self.role = None

    def _hdr(self):
        return {"Authorization": f"Bearer {self.token}"}

    def login(self):
        r = self.http.post(f"{self.host}/api/login", timeout=self.timeout,
                          json={"username": self.user, "password": self.password})
        r.raise_for_status()
        d = r.json()
        self.token, self.role = d["token"], d["role"]
        return d

    def state(self):
        r = self.http.get(f"{self.host}/api/state", headers=self._hdr(), timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def follower_pose(self):
        """{id: ticks} from the server's ~0.5s state cache (fine for display)."""
        motors = self.state()["state"]["arm"]["motors"]
        return {int(k): v.get("pos") for k, v in motors.items()}

    def follower_pose_live(self):
        """{id: ticks} read from the servos right now - use this for calibration."""
        r = self.http.get(f"{self.host}/api/arm/torque_preflight",
                         headers=self._hdr(), timeout=15)
        r.raise_for_status()
        joints = r.json()["joints"]
        if "error" in joints:
            raise RuntimeError(f"arm bus: {joints['error']}")
        return {int(k): v.get("present") for k, v in joints.items()}

    def acquire_control(self, force=False):
        url = f"{self.host}/api/control/acquire" + ("?force=1" if force else "")
        r = self.http.post(url, headers=self._hdr(), timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def release_control(self):
        try:
            self.http.post(f"{self.host}/api/control/release", headers=self._hdr(),
                          timeout=self.timeout)
        except Exception:  # noqa: BLE001
            pass

    def estop(self):
        self.http.post(f"{self.host}/api/estop", headers=self._hdr(), timeout=self.timeout)

    def ws_url(self, path="/ws/teleop"):
        base = self.host.replace("https://", "wss://").replace("http://", "ws://")
        return f"{base}{path}?token={self.token}"
