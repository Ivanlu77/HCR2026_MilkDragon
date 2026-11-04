"""PipeWire playback target discovery and player process helpers."""
from __future__ import annotations

import os
import re
import shutil
import subprocess


def resolve_speaker_target():
    """Prefer a built-in analog speaker sink over the XVF3800 playback sink."""
    override = os.environ.get("XVF_MVP_PLAYBACK_TARGET")
    if override:
        return override, f"Configured output: {override}"
    wpctl = shutil.which("wpctl")
    if wpctl:
        status = subprocess.run([wpctl, "status", "-n"], text=True,
                                capture_output=True, timeout=3, check=False)
        if status.returncode == 0:
            sinks = []
            in_sinks = False
            for line in status.stdout.splitlines():
                if "Sinks:" in line:
                    in_sinks = True
                    continue
                if in_sinks and "Sources:" in line:
                    break
                if not in_sinks:
                    continue
                match = re.search(r"(\d+)\.\s+(alsa_output\.[^\s]+)", line)
                if match:
                    sink_id, name = match.groups()
                    if "respeaker" not in name.lower() and "seeed" not in name.lower() and "usb-" not in name.lower():
                        description = name
                        inspect = subprocess.run([wpctl, "inspect", sink_id], text=True,
                                                 capture_output=True, timeout=3, check=False)
                        desc_match = re.search(r'node\.description\s*=\s*"([^"]+)"', inspect.stdout)
                        if desc_match:
                            description = desc_match.group(1)
                        sinks.append((name, description))
            if sinks:
                sinks.sort(key=lambda item: (
                    0 if "analog-stereo" in item[0] and ".pci-" in item[0] else
                    1 if "analog-stereo" in item[0] else 2,
                    item[0]))
                return sinks[0]
    if shutil.which("pw-play") and shutil.which("pw-cat"):
        return "", "PipeWire default output (no separate built-in sink detected)"
    return "default", "ALSA default output"


def start_live_player(rate: int, target: str):
    executable = shutil.which("pw-cat")
    if executable and target:
        return subprocess.Popen([
            executable, "--playback", "--raw", "--format", "s16",
            "--rate", str(rate), "--channels", "1", "--target", target, "-",
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
           stderr=subprocess.PIPE, bufsize=0)
    return subprocess.Popen([
        "aplay", "-q", "-D", target or "default", "-t", "raw", "-f", "S16_LE",
        "-r", str(rate), "-c", "1",
    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
       stderr=subprocess.PIPE, bufsize=0)


def start_file_player(path: str, target: str):
    executable = shutil.which("pw-play")
    if executable:
        command = [executable, "--volume", "1.0"]
        if target:
            command.extend(["--target", target])
        command.append(path)
    else:
        command = ["aplay", "-q", "-D", target or "default", path]
    return subprocess.Popen(command, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
