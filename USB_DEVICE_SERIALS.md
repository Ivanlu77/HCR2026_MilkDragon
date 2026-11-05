# USB device serial numbers

Adapter and camera paths were verified on 2026-11-02. The current SO101
arm mapping assumes the same USB adapters were retained after replacement. `/dev/ttyACM*` and
`/dev/video*` numbers may change when devices reconnect. The two EMEET cameras
report the same serial, so their `by-path` entries identify their USB ports
only while the cables remain in the same ports.

| Device | Reported serial / ID | Device path |
| --- | --- | --- |
| Chassis / base motor bus | `58CD176774` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00` |
| SO101 `follower_arm_right` | `58CD176748` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00` |
| SO101 `leader_arm_right` | `5A46084459` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00` |
| SO101 `follower_arm_left` | `5AE6085963` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00` |
| SO101 `leader_arm_left` | `58FA092587` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58FA092587-if00` |
| SO-101 wrist camera (right; EMEET C950) | `SN0001` (shared) | `/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.2:1.0-video-index0` |
| SO101 wrist camera (left; EMEET C950) | `SN0001` (shared) | `/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.4.3:1.0-video-index0` |
| OAK-D head camera | DepthAI device ID `14442C10315F65D300` | Identified through DepthAI; no `/dev/v4l/by-id/` path |

All four arm buses now use the stock SO101 motor IDs 1–6 (gripper ID 6).
Verify the left adapter paths if the adapters were replaced with the arms.
The OAK-D USB descriptor's `iSerial` value is
`03e72485`; use its DepthAI device ID above to distinguish the camera.

The EMEET `by-id` link currently points to the new SO101 wrist camera. It
cannot reliably distinguish these two cameras because both report `SN0001`.
