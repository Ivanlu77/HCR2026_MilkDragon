# ESP32-C3 + BNO08x wiring and integration

Seeed XIAO ESP32-C3 reading a generic GY-BNO08x (I2C address 0x4B) and
streaming orientation over USB serial at 100 Hz. It replaces the earlier
Arduino Nano board. On the main ROS host (the laptop in the split deployment), the `esp32_imu` node
([ROS driver](../../code/mlkdrg_control/esp32_imu.py)) reads it and publishes:

- `/bno/imu`: the robot heading (yaw and yaw rate) in `base_link`. The EKF
  (`odom:=mouse_bno` / `wheel_bno`) and the turns (`turn_heading:=bno`) use it.
- `/bno/imu_full`: full orientation (roll, pitch, yaw), gyro and
  acceleration in `bno_link`.
- `/bno/compass_status`: a JSON status message for the debug console.

Firmware source and build configuration: [code/firmware/esp32_imu](../../code/firmware/esp32_imu/README.md).
Mount models: [imu_mount](../3d_models/imu_mount/). The relationship between the
two platform files and the final physical assembly still needs team confirmation.

## Wiring

| BNO08x | XIAO ESP32-C3        |
|--------|----------------------|
| SDA    | D0 (GPIO2)           |
| SCL    | D1 (GPIO3)           |
| VCC    | 3V3 (matches the firmware wiring notes) |
| GND    | GND                  |

Connect the ESP32 to the main ROS host with a USB data cable; the BNO08x
connects to the ESP32 over I2C. The source sets the I2C address to `0x4B`
and uses GPIO2/GPIO3 explicitly, rather than relying on default I2C pins.
Confirm the exact sensor breakout and its address against the built robot.

## Flash

```bash
pip install platformio
cd ~/HCR_ws/src/HCR2026_MilkDragon/code/firmware/esp32_imu
pio run -t upload --upload-port /dev/ttyACM0
pio device monitor        # shows the $IMU lines; type s / r / p
```

## Serial protocol

`$IMU,t_us,qw,qx,qy,qz,head_acc_rad,gx,gy,gz,ax,ay,az,acc_q,acc_g,acc_a,acc_m*CS`

The quaternion is the BNO08x **game** rotation vector (accelerometer and
gyro, no magnetometer), going from the sensor frame to a world frame with
z up whose yaw origin is arbitrary and drifts slowly (about 0.1°/min at
rest on the robot). The magnetometer is left out because the motors and
steel on the robot bend its field: with it, the heading never settled
(±50°) and could have jumped by tens of degrees once the chip trusted it.
Odometry only needs changes of heading, and RTAB-Map corrects the drift
against the map. `head_acc_rad` is always -1, because the game rotation
vector has no heading accuracy. The
gyro is in rad/s. The accelerometer is in m/s² and includes gravity.
The `acc_*` fields are calibration status from 0 (unreliable) to 3 (high).
`CS` is the XOR of the characters between `$` and `*`. Lines starting with
`#` are status messages.

Commands: `s` saves the calibration to the BNO08x's flash, `r` reinitialises
the sensor, and `p` prints the status.

## Magnetometer calibration

The streamed orientation does not use the magnetometer any more, so this
is only needed if the firmware goes back to `SH2_ROTATION_VECTOR`.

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

## Level (mount) calibration

This step is separate from the magnetometer calibration. It tells the node
how the board sits on the robot, using `level_up` in
[odometry_sensors.yaml](../../code/config/odometry_sensors.yaml): the up direction in the board frame while
the robot stands still on level floor. The robot's z is that direction. The
robot's front is `heading_axis` laid flat on the floor plane and turned by
`mount_yaw_deg`. From these the node gives the robot's roll and pitch (on
`/bno/compass_status` and in the log), takes the yaw of the robot's own x
axis, and publishes `base_link -> bno_link` (static TF) for
`/bno/imu_full`. To measure it again, leave the robot still on level floor and run:

```bash
ros2 service call /esp32_imu/calibrate_level std_srvs/srv/Trigger
```

It applies the value at once and prints it; copy it into the YAML to keep
it.

## On the main ROS host

For the existing robot, the ESP32 was documented as already flashed and calibrated.
A replacement board must first be flashed and its mounting calibrated. Plug it into the main ROS host over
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

The `esp32_imu` parameters are in [odometry_sensors.yaml](../../code/config/odometry_sensors.yaml). With
`port: auto`, the node finds the first Espressif USB device. Set
`heading_axis` and `mount_yaw_deg` to match how the board is mounted.

## Handover still needed

Add a labelled wiring/assembly photo or schematic, exact sensor breakout part
number and datasheet, final IMU platform selection, fasteners and mounting
orientation. The pin table above is transcribed from the firmware, not a
physical wiring inspection. Re-measure level calibration after remounting.
