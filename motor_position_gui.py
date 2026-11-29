#!/usr/bin/env python3
"""Calibrated, one-joint-at-a-time position control for the follower arms."""

import json
import math
import os
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

# Before LeRobot is imported: it reads the folder at import.
os.environ.setdefault(
    "HF_LEROBOT_CALIBRATION", str(Path(__file__).resolve().parent / "extra_dependnecies" / "calibration")
)

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus  # noqa: E402
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS  # noqa: E402


MAX_STEP = 500
GOAL_TOLERANCE = 15

BUSES = {
    "follower_arm_right (SO101)": (
        "/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00",
        "right",
    ),
    "follower_arm_left (SO101)": (
        "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00",
        "left",
    ),
}
SO101_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def load_calibration(
    side: str, *, root: Path | None = None, follower_id: str | None = None
) -> tuple[Path, dict[str, MotorCalibration]]:
    """Load the named follower's calibration from LeRobot's default layout."""
    if side not in ("left", "right"):
        raise ValueError(f"Unknown follower side: {side}")
    root = Path(root) if root is not None else HF_LEROBOT_CALIBRATION
    follower_id = follower_id or os.getenv("FOLLOWER_ID", "follower_arm")
    path = root / ROBOTS / "so_follower" / f"{follower_id}_{side}.json"
    if not path.is_file():
        raise FileNotFoundError(f"No follower calibration file: {path}")
    data = json.loads(path.read_text())
    expected = SO101_NAMES
    if set(data) != set(expected):
        raise ValueError(f"Calibration motor names do not match {side} arm: {path}")
    calibration = {name: MotorCalibration(**data[name]) for name in expected}
    ids = [item.id for item in calibration.values()]
    if ids != list(range(1, 7)):
        raise ValueError(f"Calibration motor IDs must match the SO101 layout (1–6): {path}")
    if any(not 0 <= item.range_min < item.range_max <= 4095 for item in calibration.values()):
        raise ValueError(f"Calibration contains invalid position ranges: {path}")
    return path, calibration


class MotorPositionControl:
    """Guard calibrated degree or gripper-percent writes to one position servo."""

    def __init__(self, bus, motor: str, calibration: MotorCalibration):
        self.bus = bus
        self.motor = motor
        self.calibration = calibration
        self.engaged = False

    @property
    def unit(self) -> str:
        return "%" if self.motor == "gripper" else "°"

    @property
    def value_limits(self) -> tuple[float, float]:
        if self.motor == "gripper":
            return 0.0, 100.0
        mid = (self.calibration.range_min + self.calibration.range_max) / 2
        max_res = self.bus.resolution("sts3215") - 1
        return (
            (self.calibration.range_min - mid) * 360 / max_res,
            (self.calibration.range_max - mid) * 360 / max_res,
        )

    def refresh(self) -> dict[str, int | float]:
        return {
            "position": self.bus.read("Present_Position", self.motor, normalize=False),
            "goal": self.bus.read("Goal_Position", self.motor, normalize=False),
            "position_value": self.bus.read("Present_Position", self.motor, normalize=True),
            "goal_value": self.bus.read("Goal_Position", self.motor, normalize=True),
            "mode": self.bus.read("Operating_Mode", self.motor, normalize=False),
            "torque": self.bus.read("Torque_Enable", self.motor, normalize=False),
        }

    def engage(self) -> None:
        state = self.refresh()
        if state["mode"] != 0:
            raise RuntimeError("This motor is not in position mode.")
        if state["torque"]:
            raise RuntimeError("Torque is already on. Stop the other controller first.")

        position = state["position"]
        if not self.calibration.range_min <= position <= self.calibration.range_max:
            raise RuntimeError("Present position is outside the calibrated range; torque remains off.")
        self.bus.write("Goal_Position", self.motor, position, normalize=False)
        stored_goal = self.bus.read("Goal_Position", self.motor, normalize=False)
        if abs(stored_goal - position) > GOAL_TOLERANCE:
            raise RuntimeError(
                f"Refused torque: stored goal {stored_goal} differs from present position {position}."
            )
        self.bus.enable_torque(self.motor)
        self.engaged = True

    def move(self, target: float) -> None:
        if not self.engaged or not self.bus.read("Torque_Enable", self.motor, normalize=False):
            self.engaged = False
            raise RuntimeError("Torque is off. Enable it with the verified button first.")
        target = float(target)
        if not math.isfinite(target):
            raise ValueError("Target must be a finite number.")
        min_value, max_value = self.value_limits
        if not min_value <= target <= max_value:
            raise ValueError(
                f"Target is outside the calibrated range "
                f"({min_value:.1f} to {max_value:.1f}{self.unit})."
            )
        if self.motor == "gripper":
            value = 100 - target if self.calibration.drive_mode else target
            raw_target = int(
                value * (self.calibration.range_max - self.calibration.range_min) / 100
                + self.calibration.range_min
            )
        else:
            mid = (self.calibration.range_min + self.calibration.range_max) / 2
            raw_target = int(target * (self.bus.resolution("sts3215") - 1) / 360 + mid)
        if not self.calibration.range_min <= raw_target <= self.calibration.range_max:
            raise ValueError("Target is outside the calibrated range.")
        position = self.bus.read("Present_Position", self.motor, normalize=False)
        if abs(raw_target - position) > MAX_STEP:
            raise ValueError(f"Target is more than {MAX_STEP} ticks from the present position.")
        self.bus.write("Goal_Position", self.motor, target, normalize=True)

    def release(self) -> None:
        try:
            self.bus.disable_torque(self.motor)
        finally:
            self.engaged = False


class MotorPositionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Motor position control")
        self.root.resizable(False, False)
        self.bus = None
        self.control = None
        self.calibration = None
        self.calibration_path = None
        self.motor_labels = {}

        self.bus_name = tk.StringVar(value=next(iter(BUSES)))
        self.port = tk.StringVar()
        self.motor_id = tk.StringVar()
        self.target = tk.StringVar(value="0.0")
        self.status = tk.StringVar(value="Disconnected. Select a follower arm and motor.")
        self.position = tk.StringVar(value="—")
        self.goal = tk.StringVar(value="—")
        self.mode = tk.StringVar(value="—")
        self.torque = tk.StringVar(value="—")

        frame = ttk.Frame(root, padding=16)
        frame.grid(sticky="nsew")
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Bus").grid(row=0, column=0, sticky="w", pady=4)
        self.bus_box = ttk.Combobox(
            frame, textvariable=self.bus_name, values=list(BUSES), state="readonly", width=28
        )
        self.bus_box.grid(row=0, column=1, columnspan=2, sticky="ew", pady=4)
        self.bus_box.bind("<<ComboboxSelected>>", self._bus_changed)

        ttk.Label(frame, text="Serial port").grid(row=1, column=0, sticky="w", pady=4)
        self.port_entry = ttk.Entry(frame, textvariable=self.port, width=62)
        self.port_entry.grid(row=1, column=1, columnspan=2, sticky="ew", pady=4)

        ttk.Label(frame, text="Motor").grid(row=2, column=0, sticky="w", pady=4)
        self.motor_box = ttk.Combobox(frame, textvariable=self.motor_id, state="readonly", width=28)
        self.motor_box.grid(row=2, column=1, sticky="w", pady=4)
        self.connect_button = ttk.Button(frame, text="Connect", command=self._connect)
        self.connect_button.grid(row=2, column=2, sticky="e", pady=4)

        ttk.Separator(frame).grid(row=3, column=0, columnspan=3, sticky="ew", pady=10)
        for row, label, variable in (
            (4, "Present position", self.position),
            (5, "Stored goal", self.goal),
            (6, "Operating mode", self.mode),
            (7, "Torque", self.torque),
        ):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(frame, textvariable=variable).grid(row=row, column=1, sticky="w", pady=3)

        self.target_label = ttk.Label(frame, text="Target (degrees)")
        self.target_label.grid(row=8, column=0, sticky="w", pady=(16, 4))
        self.target_entry = ttk.Spinbox(
            frame, from_=-180, to=180, increment=0.1, textvariable=self.target, width=10
        )
        self.target_entry.grid(row=8, column=1, sticky="w", pady=(16, 4))
        self.slider = ttk.Scale(frame, from_=-180, to=180, command=self._slider_changed)
        self.slider.grid(row=9, column=0, columnspan=3, sticky="ew", pady=4)
        self.slider.set(0)

        controls = ttk.Frame(frame)
        controls.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(12, 4))
        self.refresh_button = ttk.Button(controls, text="Refresh", command=self._refresh)
        self.engage_button = ttk.Button(controls, text="Enable torque (verified)", command=self._engage)
        self.move_button = ttk.Button(controls, text="Move to target", command=self._move)
        self.release_button = ttk.Button(controls, text="Disable torque", command=self._release)
        self.disconnect_button = ttk.Button(controls, text="Disconnect", command=self._disconnect)
        for button in (self.refresh_button, self.engage_button, self.move_button,
                       self.release_button, self.disconnect_button):
            button.pack(side="left", padx=(0, 6))

        ttk.Label(frame, textvariable=self.status, wraplength=590).grid(
            row=11, column=0, columnspan=3, sticky="w", pady=(10, 0)
        )
        self._bus_changed()
        self._update_buttons()
        root.protocol("WM_DELETE_WINDOW", self._close)

    def _bus_changed(self, _event=None):
        port, side = BUSES[self.bus_name.get()]
        self.port.set(port)
        try:
            self.calibration_path, self.calibration = load_calibration(side)
            self.motor_labels = {
                f"{name} (ID {cal.id})": name for name, cal in self.calibration.items()
            }
            labels = list(self.motor_labels)
            self.motor_box.configure(values=labels)
            self.motor_id.set(labels[0])
            self.status.set(f"Loaded calibration: {self.calibration_path}")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.calibration = None
            self.calibration_path = None
            self.motor_labels = {}
            self.motor_box.configure(values=[])
            self.motor_id.set("")
            self.status.set(str(exc))
        self._update_buttons()

    def _slider_changed(self, value):
        self.target.set(f"{float(value):.1f}")

    def _configure_target(self):
        low, high = self.control.value_limits
        self.target_label.configure(text="Target (%)" if self.control.unit == "%" else "Target (degrees)")
        if self.control.unit == "°":
            low = math.ceil(low * 10) / 10
            high = math.floor(high * 10) / 10
        self.target_entry.configure(from_=low, to=high, increment=1 if self.control.unit == "%" else 0.1)
        self.slider.configure(from_=low, to=high)

    def _update_buttons(self):
        connected = self.control is not None
        self.connect_button.configure(state="normal" if not connected and self.calibration else "disabled")
        self.bus_box.configure(state="disabled" if connected else "readonly")
        self.motor_box.configure(state="disabled" if connected else "readonly")
        self.port_entry.configure(state="disabled" if connected else "normal")
        self.target_entry.configure(state="normal" if connected else "disabled")
        self.slider.configure(state="normal" if connected else "disabled")
        for button in (self.refresh_button, self.engage_button, self.release_button,
                       self.disconnect_button):
            button.configure(state="normal" if connected else "disabled")
        self.move_button.configure(state="normal" if connected and self.control.engaged else "disabled")

    def _error(self, exc):
        self.status.set(str(exc))
        messagebox.showerror("Motor control", str(exc), parent=self.root)

    def _connect(self):
        try:
            port = self.port.get().strip()
            if not port:
                raise ValueError("Select a serial port.")
            name = self.motor_labels[self.motor_id.get()]
            calibration = self.calibration[name]
            norm_mode = MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES
            self.bus = SerialMotorsBus(
                port=port,
                motors={name: Motor(calibration.id, "sts3215", norm_mode)},
                calibration={name: calibration},
            )
            self.bus.connect()
            if not self.bus.is_calibrated:
                raise RuntimeError(
                    "Saved calibration does not match this servo. "
                    "Recalibrate or restore its settings before moving."
                )
            self.control = MotorPositionControl(self.bus, name, calibration)
            self._configure_target()
            self._read_and_display()
            self.status.set(f"Connected with calibration {self.calibration_path}. Torque is off.")
        except Exception as exc:
            if self.bus is not None:
                try:
                    self.bus.disconnect(disable_torque=False)
                except Exception:
                    pass
            self.bus = None
            self.control = None
            self._error(exc)
        finally:
            self._update_buttons()

    def _read_and_display(self):
        state = self.control.refresh()
        self.position.set(f"{state['position_value']:.1f}{self.control.unit} ({state['position']} ticks)")
        self.goal.set(f"{state['goal_value']:.1f}{self.control.unit} ({state['goal']} ticks)")
        self.mode.set("position" if state["mode"] == 0 else str(state["mode"]))
        self.torque.set("on" if state["torque"] else "off")
        if not self.control.engaged:
            self.target.set(f"{state['position_value']:.1f}")
            self.slider.set(state["position_value"])

    def _refresh(self):
        try:
            self._read_and_display()
        except Exception as exc:
            self._error(exc)

    def _engage(self):
        try:
            self.control.engage()
            self._read_and_display()
            self.status.set("Torque enabled after checking that stored goal matches the present position.")
        except Exception as exc:
            self._error(exc)
        finally:
            self._update_buttons()

    def _move(self):
        try:
            target = float(self.target.get())
            self.control.move(target)
            self._read_and_display()
            self.status.set(
                f"Commanded {self.control.motor} to {target:.1f}{self.control.unit}. "
                "Click Refresh to read its position."
            )
        except Exception as exc:
            self._error(exc)
        finally:
            self._update_buttons()

    def _release(self):
        try:
            self.control.release()
            self._read_and_display()
            self.status.set("Torque disabled. Support the arm if it can fall.")
        except Exception as exc:
            self._error(exc)
        finally:
            self._update_buttons()

    def _disconnect(self):
        if self.bus is None:
            return
        try:
            self.bus.disconnect(disable_torque=self.control.engaged)
            self.status.set("Disconnected.")
        except Exception as exc:
            self._error(exc)
        finally:
            self.bus = None
            self.control = None
            self.position.set("—")
            self.goal.set("—")
            self.mode.set("—")
            self.torque.set("—")
            self._update_buttons()

    def _close(self):
        self._disconnect()
        self.root.destroy()


def main():
    root = tk.Tk()
    MotorPositionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
