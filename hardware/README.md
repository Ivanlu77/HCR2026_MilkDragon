# Hardware

Mechanical models and physical connection/assembly documentation live here.
Executable firmware remains under `code/` so that implementation source has
one authoritative location.

| Material | Location | Status |
|---|---|---|
| Structural parts, head holders and IMU platforms | [3D model inventory](3d_models/README.md) | Supplied STL geometry preserved; print parameters and final variants need confirmation |
| Character head shell and print plates | [Naiwa head print set](3d_models/naiwa_head_p2s/README.md) | Original notes say not yet test-sliced or printed |
| ESP32-C3 + BNO08x connections and integration | [IMU wiring guide](imu/README.md) | Pin assignments checked against firmware; physical wiring not inspected |
| ESP32 firmware and PlatformIO build | [Firmware](../code/firmware/esp32_imu/README.md) | Existing source and board/dependency configuration included |
| ROS IMU reader | [esp32_imu.py](../code/mlkdrg_control/esp32_imu.py) | Host-side ROS node |
| IMU mounting and odometry parameters | [odometry_sensors.yaml](../code/config/odometry_sensors.yaml) | Saved robot configuration; recalibrate if remounted |
| Robot geometry used by ROS | [URDF](../code/urdf/mlkdrg.urdf.xacro) | Runtime description; does not replace editable mechanical CAD |

Still needed for a complete hardware handover: labelled assembly/wiring photos or
schematics, an exact bill of materials and datasheets, editable CAD/generator
sources, final part selection and print settings, and fastener/assembly details.
See [the root handover summary](../README.md#contributors-and-handover) for the wider gap list.
