"""Read-only XVF3800 USB control bridge, following the official xvf_host API."""
from __future__ import annotations

import json
import math
import queue
import struct
import sys
import time

import usb.core
import usb.util

VID, PID = 0x2886, 0x001A
CONTROL_SUCCESS = 0
SERVICER_COMMAND_RETRY = 64

# (service/resource id, command id, number of values, value type), matching
# respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY/python_control/xvf_host.py.
COMMANDS = {
    "VERSION": (48, 0, 3, "uint8"),
    "DOA_VALUE": (20, 18, 2, "uint16"),
    "AEC_AZIMUTH_VALUES": (33, 75, 4, "float"),
    "AEC_SPENERGY_VALUES": (33, 80, 4, "float"),
    "AUDIO_MGR_OP_L": (35, 15, 2, "uint8"),
    "AUDIO_MGR_OP_R": (35, 19, 2, "uint8"),
    "AEC_ASROUTONOFF": (33, 35, 1, "int32"),
    "AUDIO_MGR_SELECTED_CHANNELS": (35, 12, 2, "uint8"),
    "AEC_FIXEDBEAMSONOFF": (33, 37, 1, "int32"),
    "AEC_FIXEDBEAMSAZIMUTH_VALUES": (33, 81, 2, "float"),
    "AEC_FIXEDBEAMSELEVATION_VALUES": (33, 82, 2, "float"),
    "AEC_FIXEDBEAMSGATING": (33, 83, 1, "uint8"),
    "USB_BIT_DEPTH": (48, 8, 2, "uint8"),
}

# Official xvf_host.py read/write parameter map, limited to persistent runtime
# controls. Excludes reboot/reset actions and the special AEC filter protocol.
RW_COMMANDS = {
    "USB_BIT_DEPTH": (48, 8, 2, "uint8"),
    "AIC3104_HP_LEVEL": (48, 11, 1, "uint8"), "AIC3104_LINEOUT_LEVEL": (48, 12, 1, "uint8"),
    "SHF_BYPASS": (33, 70, 1, "uint8"),
    "AEC_FIXEDBEAMSAZIMUTH_VALUES": (33, 81, 2, "float"),
    "AEC_FIXEDBEAMSELEVATION_VALUES": (33, 82, 2, "float"), "AEC_FIXEDBEAMSGATING": (33, 83, 1, "uint8"),
    "AEC_HPFONOFF": (33, 1, 1, "int32"), "AEC_AECSILENCELEVEL": (33, 2, 2, "float"),
    "AEC_AECEMPHASISONOFF": (33, 4, 1, "int32"), "AEC_FAR_EXTGAIN": (33, 5, 1, "float"),
    "AEC_PCD_COUPLINGI": (33, 6, 1, "float"), "AEC_PCD_MINTHR": (33, 7, 1, "float"),
    "AEC_PCD_MAXTHR": (33, 8, 1, "float"), "AEC_ASROUTONOFF": (33, 35, 1, "int32"),
    "AEC_ASROUTGAIN": (33, 36, 1, "float"), "AEC_FIXEDBEAMSONOFF": (33, 37, 1, "int32"),
    "AEC_FIXEDBEAMNOISETHR": (33, 38, 2, "float"), "AUDIO_MGR_MIC_GAIN": (35, 0, 1, "float"),
    "AUDIO_MGR_REF_GAIN": (35, 1, 1, "float"), "I2S_INPUT_PACKED": (35, 10, 1, "uint8"),
    "AUDIO_MGR_SELECTED_CHANNELS": (35, 12, 2, "uint8"), "AUDIO_MGR_OP_PACKED": (35, 13, 2, "uint8"),
    "AUDIO_MGR_OP_UPSAMPLE": (35, 14, 2, "uint8"), "AUDIO_MGR_OP_L": (35, 15, 2, "uint8"),
    "AUDIO_MGR_OP_L_PK0": (35, 16, 2, "uint8"), "AUDIO_MGR_OP_L_PK1": (35, 17, 2, "uint8"),
    "AUDIO_MGR_OP_L_PK2": (35, 18, 2, "uint8"), "AUDIO_MGR_OP_R": (35, 19, 2, "uint8"),
    "AUDIO_MGR_OP_R_PK0": (35, 20, 2, "uint8"), "AUDIO_MGR_OP_R_PK1": (35, 21, 2, "uint8"),
    "AUDIO_MGR_OP_R_PK2": (35, 22, 2, "uint8"), "AUDIO_MGR_OP_ALL": (35, 23, 12, "uint8"),
    "AUDIO_MGR_FAR_END_DSP_ENABLE": (35, 25, 1, "uint8"), "AUDIO_MGR_SYS_DELAY": (35, 26, 1, "int32"),
    "I2S_DAC_DSP_ENABLE": (35, 27, 1, "uint8"), "AUDIO_MGR_OP_CH3": (35, 28, 2, "uint8"),
    "AUDIO_MGR_OP_CH4": (35, 29, 2, "uint8"), "AUDIO_MGR_OP_CH5": (35, 30, 2, "uint8"),
    "AUDIO_MGR_OP_CH6": (35, 31, 2, "uint8"), "GPO_PORT_PIN_INDEX": (20, 2, 2, "uint32"),
    "GPO_PIN_ACTIVE_LEVEL": (20, 4, 1, "uint32"), "LED_EFFECT": (20, 12, 1, "uint8"),
    "LED_BRIGHTNESS": (20, 13, 1, "uint8"), "LED_GAMMIFY": (20, 14, 1, "uint8"),
    "LED_SPEED": (20, 15, 1, "uint8"), "LED_COLOR": (20, 16, 1, "uint32"),
    "LED_DOA_COLOR": (20, 17, 2, "uint32"), "LED_RING_COLOR": (20, 19, 12, "uint32"),
    "GPI_INDEX": (36, 1, 1, "uint8"), "GPI_EVENT_CONFIG": (36, 2, 1, "uint8"),
    "GPI_ACTIVE_LEVEL": (36, 3, 1, "uint8"), "MUTE_FUNCTION_ENABLE": (36, 8, 1, "uint8"),
    "PP_AGCONOFF": (17, 10, 1, "int32"), "PP_AGCMAXGAIN": (17, 11, 1, "float"),
    "PP_AGCDESIREDLEVEL": (17, 12, 1, "float"), "PP_AGCGAIN": (17, 13, 1, "float"),
    "PP_AGCTIME": (17, 14, 1, "float"), "PP_AGCFASTTIME": (17, 15, 1, "float"),
    "PP_AGCALPHAFASTGAIN": (17, 16, 1, "float"), "PP_AGCALPHASLOW": (17, 17, 1, "float"),
    "PP_AGCALPHAFAST": (17, 18, 1, "float"), "PP_LIMITONOFF": (17, 19, 1, "int32"),
    "PP_LIMITPLIMIT": (17, 20, 1, "float"), "PP_MIN_NS": (17, 21, 1, "float"),
    "PP_MIN_NN": (17, 22, 1, "float"), "PP_ECHOONOFF": (17, 23, 1, "int32"),
    "PP_GAMMA_E": (17, 24, 1, "float"), "PP_GAMMA_ETAIL": (17, 25, 1, "float"),
    "PP_GAMMA_ENL": (17, 26, 1, "float"), "PP_NLATTENONOFF": (17, 27, 1, "int32"),
    "PP_NLAEC_MODE": (17, 28, 1, "int32"), "PP_MGSCALE": (17, 29, 3, "float"),
    "PP_FMIN_SPEINDEX": (17, 30, 1, "float"), "PP_DTSENSITIVE": (17, 31, 1, "int32"),
    "PP_ATTNS_MODE": (17, 32, 1, "int32"), "PP_ATTNS_NOMINAL": (17, 33, 1, "float"),
    "PP_ATTNS_SLOPE": (17, 34, 1, "float"),
}
WRITE_COMMANDS = {name: definition for name, definition in RW_COMMANDS.items() if name != "USB_BIT_DEPTH"}
for _name, _definition in RW_COMMANDS.items():
    COMMANDS.setdefault(_name, _definition)


class XVFControl:
    def __init__(self):
        self.device = usb.core.find(idVendor=VID, idProduct=PID)
        if self.device is None:
            raise RuntimeError("XVF3800 USB control device not found")

    def read(self, name: str):
        resid, cmdid, count, kind = COMMANDS[name]
        width = 2 if kind == "uint16" else 4 if kind in ("float", "int32", "uint32") else 1
        size = 1 + count * width
        retries = 0
        while True:
            response = self.device.ctrl_transfer(
                usb.util.CTRL_IN | usb.util.CTRL_TYPE_VENDOR |
                usb.util.CTRL_RECIPIENT_DEVICE,
                0, 0x80 | cmdid, resid, size, 100000)
            if response[0] == CONTROL_SUCCESS:
                break
            if response[0] != SERVICER_COMMAND_RETRY or retries >= 100:
                raise RuntimeError(f"XVF3800 read {name} failed: status {response[0]}")
            retries += 1
            time.sleep(0.01)
        payload = bytes(response[1:])
        if kind == "uint8":
            return list(payload[:count])
        if kind == "uint16":
            return list(struct.unpack("<" + "H" * count, payload))
        if kind == "int32":
            return list(struct.unpack("<" + "i" * count, payload))
        if kind == "uint32":
            return list(struct.unpack("<" + "I" * count, payload))
        return list(struct.unpack("<" + "f" * count, payload))

    def write(self, name: str, values):
        if name not in WRITE_COMMANDS:
            raise ValueError(f"{name} is not an approved runtime setting")
        resid, cmdid, count, kind = WRITE_COMMANDS[name]
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"{name} requires {count} value(s)")
        formats = {"uint8": ("B", 0, 255), "uint32": ("I", 0, 0xffffffff),
                   "int32": ("i", -0x80000000, 0x7fffffff), "float": ("f", None, None)}
        code, low, high = formats[kind]
        cast = float if kind == "float" else int
        packed_values = [cast(v) for v in values]
        if kind == "float" and not all(math.isfinite(v) for v in packed_values):
            raise ValueError(f"{name} values must be finite")
        if low is not None and any(v < low or v > high for v in packed_values):
            raise ValueError(f"{name} value is out of range")
        payload = struct.pack("<" + code * count, *packed_values)
        retries = 0
        while True:
            self.device.ctrl_transfer(
                usb.util.CTRL_OUT | usb.util.CTRL_TYPE_VENDOR | usb.util.CTRL_RECIPIENT_DEVICE,
                0, cmdid, resid, payload, 100000)
            # Match the official host API: SET has no status payload. Read back
            # to confirm the setting and surface firmware-side rejection.
            actual = self.read(name)
            if actual != packed_values:
                if kind == "float" and all(abs(a - b) < 1e-5 for a, b in zip(actual, packed_values)):
                    return actual
                raise RuntimeError(f"XVF3800 write {name} readback mismatch: {actual}")
            return actual

    def backup(self):
        values, errors = {}, {}
        for name in RW_COMMANDS:
            try:
                values[name] = self.read(name)
            except Exception as exc:
                errors[name] = str(exc)
        return {"values": values, "errors": errors}

    def snapshot(self):
        result = {name: self.read(name) for name in (
            "DOA_VALUE", "AEC_AZIMUTH_VALUES", "AEC_SPENERGY_VALUES",
            "AUDIO_MGR_OP_L", "AUDIO_MGR_OP_R", "AEC_ASROUTONOFF",
            "AUDIO_MGR_SELECTED_CHANNELS", "AEC_FIXEDBEAMSONOFF",
            "AEC_FIXEDBEAMSAZIMUTH_VALUES", "AEC_FIXEDBEAMSELEVATION_VALUES",
            "AEC_FIXEDBEAMSGATING")}
        result["VERSION"] = self.read("VERSION")
        result["timestamp"] = time.time()
        return result

    def close(self):
        usb.util.dispose_resources(self.device)


def worker():
    """Persistent official USB control bridge; writes require explicit requests."""
    device = None
    for line in sys.stdin:
        try:
            if device is None:
                device = XVFControl()
            request = json.loads(line or "{}")
            action = request.get("action", "snapshot")
            if action == "snapshot":
                result = device.snapshot()
            elif action == "backup":
                result = device.backup()
            elif action == "write":
                result = device.write(request.get("name"), request.get("values"))
            else:
                raise ValueError("Unknown control action")
            print(json.dumps({"ok": True, "data": result}), flush=True)
        except Exception as exc:
            if device is not None:
                try:
                    device.close()
                except Exception:
                    pass
                device = None
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
    if device is not None:
        device.close()


if __name__ == "__main__" and "--worker" in sys.argv:
    worker()
