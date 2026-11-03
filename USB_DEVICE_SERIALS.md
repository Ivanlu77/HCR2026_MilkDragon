# USB device serial numbers

Verified against connected devices on 2026-11-02. `/dev/ttyACM*` and
`/dev/video*` numbers may change when devices reconnect. The two EMEET cameras
report the same serial, so their `by-path` entries identify their USB ports
only while the cables remain in the same ports.

| Device | Reported serial / ID | Device path |
| --- | --- | --- |
| Chassis / base motor bus | `58CD176774` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00` |
| SO-101 follower arm (right) | `58CD176748` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00` |
| SO-101 leader arm (right) | `5A46084459` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00` |
| SO-100 follower arm (left; identified on `/dev/ttyACM3`) | `5AE6085963` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00` |
| SO-100 leader arm (left; identified on `/dev/ttyACM4`) | `58FA092587` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58FA092587-if00` |
| SO-101 wrist camera (right; EMEET C950) | `SN0001` (shared) | `/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.2:1.0-video-index0` |
| SO-100 wrist camera (left; EMEET C950) | `SN0001` (shared) | `/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.4.3:1.0-video-index0` |
| OAK-D head camera | DepthAI device ID `14442C10315F65D300` | Identified through DepthAI; no `/dev/v4l/by-id/` path |

The SO-100 arm labels are based on the devices identified by the operator;
`/dev/ttyACM3`, `/dev/ttyACM4`, and their adapter serials were verified with
udev. A servo scan could not run because `scservo_sdk` is not installed in
the project environment. The OAK-D USB descriptor's `iSerial` value is
`03e72485`; use its DepthAI device ID above to distinguish the camera.

The EMEET `by-id` link currently points to the new SO-100 wrist camera. It
cannot reliably distinguish these two cameras because both report `SN0001`.
