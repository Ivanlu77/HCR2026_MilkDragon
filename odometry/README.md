# Base odometry + teleop — from a Windows PC

Drives the 3-omniwheel base (STS3215 IDs 7/8/9) from a Windows PC and tracks its pose in
metres in a north-referenced world frame. Three sensors:

| Sensor | What it gives | How it is read |
|--------|---------------|----------------|
| Optical mouse under the chassis (HP `03F0:094A`) | translation (the fused path) | `mouse_usb.py`: raw USB reports via WinUSB, so it never moves the cursor |
| Phone lying flat on the base | absolute heading (compass) | `phone_imu_app/` streams UDP to `phone_imu.py` |
| Wheel encoders | bridges the compass's 50–300 ms network lag; wheels-only path for comparison | `base.py` over the base bus |

The fused path is **mouse translation + compass heading**. The wheels do not move the
fused position; they only fill in the heading between delayed compass samples
(`base.HeadingPredictor`). World frame: origin = start / last reset, x = east, y = north.

## One-time setup

1. **Mouse:** install the WinUSB driver for `03F0:094A` with [Zadig](https://zadig.akeo.ie/)
   (Options → List All Devices; do not pick your own mouse). `pip install pyserial pyusb libusb-package numpy`.
2. **Phone app:** `python phone_imu_app/build.py --install` (bare Android SDK tools, no Gradle;
   set `ANDROID_DEV` to a folder holding `jdk/` and `sdk/` with platform 35 + build-tools 35.0.0).
   In the app set the target to the PC, e.g. `192.168.137.1:5005` on the Windows hotspot.
3. **Calibrate:** `python calibrate.py --runs 5` (see below). Results go to `calibration.json`,
   which `base.py` loads at import.

The base bus is `COM5` by default (`base.PORT`); it is the adapter with serial `58CD176774`.

## Scripts

| Script | Purpose |
|--------|---------|
| `robot_teleop.py` | Keyboard driving + live world map. W/S A/D Q/E move, Z/X speed, Space stop, R reset origin/home, **H drive back home**, F fit view. |
| `calibrate.py` | `--runs N`: drives forward with compass heading hold until you press Enter, you type the tape-measured distance, it backs up; averaged → mouse CPI, mouse yaw, wheel radius. Then a ±360° spin → effective base radius and mouse offset. Without `--runs` it uses the wheels as the distance reference. Raw data → `logs/`. |
| `phone_imu.py` | UDP receiver, phone→PC clock sync, compass / gyro samples. `python phone_imu.py` prints the live heading. |
| `mouse_viz.py` | Live trajectory of the mouse alone (counts / mm). |
| `base.py`, `feetech.py`, `mouse_usb.py`, `mouse_odom.py` | Kinematics + odometry, minimal Feetech protocol, USB and Raw Input mouse readers. |

## Things learned on this robot

- **Stale goal speed:** goal speed lives in servo RAM and survives torque-off (e.g. a killed
  process). Enabling torque would immediately spin the wheels, so `Base.enable()` always
  writes zero speed first.
- **Wheel 7 creeps** ~50 steps/s at goal speed 0 (same registers as 8/9). Open-loop driving
  veers; heading hold absorbs it, and 0.10 m/s holds a straighter line than 0.05 m/s.
- **Phone gyro-only yaw** (game rotation vector) missed slow turns while driving on this
  phone, so heading comes from the compass (`phone_imu.HEADING_SOURCE = "compass"`).
- **Wi-Fi batches the phone's packets** (up to ~250 ms). Each packet carries its sensor
  timestamp; without the wheel bridge the compass hold oscillated ~3× more.
- Check the app's *Magnetic field* tile: outside 25–65 µT the compass is disturbed.

## Safety

Keep the path clear; Ctrl+C or closing the window stops the wheels and disables torque.
A 0.25 s watchdog in the control loop stops the base if commands stop arriving.
