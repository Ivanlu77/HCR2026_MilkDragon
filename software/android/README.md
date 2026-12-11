# Android app: Talking Naiwa

This directory archives the supplied Android package for the robot's character
display and task-status interface. Android source code was not supplied.

## Package inventory

| Item | Inspected value |
|---|---|
| File | [naiwa_talking_1.6_voice_vc7_signed.apk](naiwa_talking_1.6_voice_vc7_signed.apk) |
| Original filename | `naiwa-task-status.apk` |
| Application label | 会说话的奶娃 |
| Package / launcher | `app.naiwa.talking` / `app.naiwa.talking.MainActivity` |
| Version name / code | `1.6-voice` / `7` |
| Minimum / target SDK | API 24 / API 34 |
| Size | 65,057,873 bytes (about 62.04 MiB) |
| Signing status | Signing data present: v1 certificate entry and v2/v3 APK signing blocks; apksigner verification not performed |
| Declared permissions | Internet, record audio, modify audio settings, vibrate |
| Bundled assets | Character GLB, task-status UI, audio and an English speech-model archive |
| Integrity / metadata | [SHA256SUMS](SHA256SUMS), [apk_metadata.json](apk_metadata.json) |

The supplied signed APK replaces the earlier unsigned archive. Its bytes were
preserved; only the filename changed. ZIP CRC passed, and every application entry
outside `META-INF/` matches the previously inspected APK byte-for-byte. Signing
data and the signer certificate SHA-256 are recorded in `apk_metadata.json`.
No Android device installation or end-to-end robot test was performed. Android SDK
`apksigner` was unavailable, so no cryptographic signature verification was run.

## Install the signed package

The supplied package contains v1 signing material and v2/v3 APK signing blocks.
The signer certificate SHA-256 is recorded in the metadata. This is a structural
inspection, not a full cryptographic verification or an Android installation test.
With Android SDK Build Tools installed, verify it using
[apksigner](https://developer.android.com/tools/apksigner):

```bash
apksigner verify --verbose --print-certs naiwa_talking_1.6_voice_vc7_signed.apk
```

Transfer the signed APK to the intended Android device and install through its
permitted installation flow. For a development device with ADB configured, from
the repository root:

```bash
adb install -r software/android/naiwa_talking_1.6_voice_vc7_signed.apk
```

Installation compatibility and upgrade signing must be checked on the actual
phone/tablet. Keep private signing material outside the repository. Signing does
not change the client/server limitations described below.

## Connect to the robot

These steps describe the bundled UI and the current server code; they are not
a record of a successful device test.

1. Connect the Android device and the main robot laptop to the same LAN/Wi-Fi.
2. Start the normal robot task launch. It enables `phone_app:=true` by default
   and starts the bridge on TCP port `8766`. The separate browser console uses
   port `8090`.
3. Find the main laptop's Wi-Fi/LAN IPv4 address, for example with `hostname -I`.
   Use an address reachable by the phone, not `127.0.0.1` or the isolated
   laptop-to-Jetson Ethernet address.
4. On the phone, test `http://<laptop-ip>:8766/state` in a browser. It should
   return JSON. Check the bridge process, network and host firewall if unavailable.
5. In the app, tap **连机器人** and enter the laptop IP manually. The bundled
   page defaults to port `8766`; it also accepts `ip:port`.
6. Check that task states update while a task is run from the robot console.
   The main robot voice pipeline receives project commands; the app's connection
   logic disables its standalone listening mode when connected to the robot.

Server implementation: [phone_bridge.py](../../code/mlkdrg_control/phone_bridge.py).
Launch parameters: [task_manager.launch.py](../../code/launch/task_manager.launch.py).

## Known client/server mismatch

| APK feature | Current repository bridge | Handover implication |
|---|---|---|
| Task status polling | `GET /state?since=...` implemented | Manually entering the IP can reach this path; verify on device |
| Spoken responses | `GET /tts?text=...` implemented | Requires the configured Piper model and runtime; without them the server returns no voice |
| Automatic discovery | APK requests `GET /hello`; server does not implement it | Discovery will not identify this bridge; use manual IP entry |
| Robot control buttons | APK requests `GET /control/...`; server does not implement them | Control UI is unsupported by this server snapshot; use the existing robot console |

The current server is read-only with respect to robot commands. Adding the APK
does not add its missing control endpoints. Obtain the matching demonstrated
server version or reconcile the interface before claiming full app integration.

This APK is the Naiwa character app, not the separate Phone IMU compass app
mentioned by `phone_compass.py`. No Phone IMU APK was supplied.

## Remaining handover material

- Android SDK signature verification and an installation test on the demo device;
  record the device model and OS version. The signed package itself is now included.
- Buildable Android source, Gradle/build instructions and relevant asset/license notices.
- The matching bridge implementation, or documented results for the supported subset.
- A brief screenshot/video and installation/connection test on the actual device.
- Piper voice artifacts and versioned download information if robot speech is required.
