# ESP32-C3 + BNO08x IMU

Seeed XIAO ESP32-C3 reading a generic GY-BNO08x (I2C address 0x4B) and
streaming orientation over USB serial at 100 Hz. It replaces the earlier
Arduino Nano board. On the Jetson, the `esp32_imu` node
(`mlkdrg_control/esp32_imu.py`) reads it and publishes:

- `/bno/imu`: the robot heading (yaw and yaw rate) in `base_link`. The EKF
  (`odom:=mouse_bno` / `wheel_bno`) and the turns (`turn_heading:=bno`) use it.
- `/bno/imu_full`: full orientation (roll, pitch, yaw), gyro and
  acceleration in `bno_link`.
- `/bno/compass_status`: a JSON status message for the debug console.

## Wiring

| BNO08x | XIAO ESP32-C3        |
|--------|----------------------|
| SDA    | D0 (GPIO2)           |
| SCL    | D1 (GPIO3)           |
| VCC    | 3V3 (recommended; 5V also works on this board) |
| GND    | GND                  |

## Flash

```bash
pip install platformio
cd firmware/esp32_imu
pio run -t upload --upload-port /dev/ttyACM0
pio device monitor        # shows the $IMU lines; type s / r / p
```

## Serial protocol

`$IMU,t_us,qw,qx,qy,qz,head_acc_rad,gx,gy,gz,ax,ay,az,acc_q,acc_g,acc_a,acc_m*CS`

The quaternion is the BNO08x rotation vector (accelerometer, gyro and
magnetometer), going from the sensor frame to the ENU world frame. The
gyro is in rad/s. The accelerometer is in m/s² and includes gravity.
The `acc_*` fields are calibration status from 0 (unreliable) to 3 (high).
`CS` is the XOR of the characters between `$` and `*`. Lines starting with
`#` are status messages.

Commands: `s` saves the calibration to the BNO08x's flash, `r` reinitialises
the sensor, and `p` prints the status.

## Magnetometer calibration

Mount the IMU on the robot. Rotate the whole robot slowly through every
orientation you can, and spin it on the spot, until `acc_m` reaches 2–3 and
`head_acc` falls below about 0.2 rad. Then save the calibration, either by
sending `s` or by running
`ros2 service call /esp32_imu/save_calibration std_srvs/srv/Trigger`.
Recalibrate whenever you move the IMU or change the metal or motors near it.

The calibration lives in the BNO08x's own flash, not in this repository.
It moves with the board and survives power cycles. After power-up,
`head_acc` starts high (about 40°) and drops once the IMU has turned a
little.

## On the Jetson

The ESP32 is already flashed and calibrated. Plug it into the Jetson over
USB, then do the one-time setup:

```bash
sudo apt install python3-serial
sudo usermod -aG dialout $USER          # then log out and back in
cd ~/HCR_ws && colcon build --packages-select mlkdrg_control && source install/setup.bash
```

Ways to run it:

- **With the robot:** start with `odom:=mouse_bno` or `odom:=wheel_bno` (EKF
  heading), or with `turn_heading:=bno` (turns), and the node starts with
  the base. You can also switch "BNO08x compass" on from the console's
  System page.
- **On its own:**
  `ros2 run mlkdrg_control esp32_imu --ros-args --params-file install/mlkdrg_control/share/mlkdrg_control/config/odometry_sensors.yaml`
  then `ros2 topic echo /bno/imu_full --field orientation`.

The `esp32_imu` parameters are in `config/odometry_sensors.yaml`. With
`port: auto`, the node finds the first Espressif USB device. Set
`heading_axis` and `mount_yaw_deg` to match how the board is mounted.
