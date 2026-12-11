# ESP32-C3 + BNO08x firmware

Firmware for a Seeed XIAO ESP32-C3 reading the BNO08x over I2C and streaming
orientation, gyro and acceleration to the main ROS host over USB serial.

| File | Purpose |
|---|---|
| [src/main.cpp](src/main.cpp) | Sensor setup, 100 Hz reports, serial framing, calibration commands and recovery |
| [platformio.ini](platformio.ini) | XIAO ESP32-C3 board, Arduino framework and pinned dependencies |

Physical wiring, mounting and ROS integration instructions are in
[hardware/imu/README.md](../../../hardware/imu/README.md). IMU mount STL files
are indexed in [the 3D model inventory](../../../hardware/3d_models/README.md).

## Build and flash

From the repository root:

```bash
python -m pip install platformio
cd code/firmware/esp32_imu
pio run
pio run -t upload --upload-port /dev/ttyACM0
pio device monitor
```

Use the serial port of the actual ESP32. The monitor shows `$IMU,...*CS`
frames; `s`, `r` and `p` save calibration, reinitialize the sensor and print
status. See the hardware guide for the complete serial protocol and calibration.
The default orientation is the game rotation vector (accelerometer and gyro,
without magnetometer heading).
