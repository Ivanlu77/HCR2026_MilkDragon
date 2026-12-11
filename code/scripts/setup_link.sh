#!/usr/bin/env bash
# One-time setup of the laptop and the arm Jetson for the Ethernet cable
# between them. Run it once on each, as the normal user (it asks for sudo):
#
#   scripts/setup_link.sh main [--ifname enx50f8ade25dd8]   # on the laptop
#   scripts/setup_link.sh arm  [--ifname enP8p1s0] [--service]   # on the Jetson
#
# It sets:
#   both   static address on the cable (laptop 192.168.50.1, Jetson
#          192.168.50.2, /24, no gateway, IPv6 link-local kept), the
#          NetworkManager profile "mlkdrg-link" with priority 100;
#          bigger socket buffers for DDS (/etc/sysctl.d/60-ros-dds.conf);
#          chrony: the Jetson's clock follows the laptop's.
#   main   the udev rules in config/ (OAK-D, floor mouse, reSpeaker), no
#          USB autosuspend for the OAK-Ds; the lid closed does not suspend,
#          GNOME does not suspend when idle.
#   arm    --service: install and enable mlkdrg-arm.service (arm_station at boot).
#
# On the Jetson, run it over Wi-Fi SSH, not over the cable: the cable's
# address changes. code/arm_station/README.md, section 1.

set -euo pipefail

say()  { printf '\033[1;36m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[setup] warning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[setup] error:\033[0m %s\n' "$*" >&2; exit 1; }

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
LAPTOP=192.168.50.1 JETSON=192.168.50.2

role="" ifname="" service=false
while (($#)); do
    case "$1" in
        main|arm) role="$1" ;;
        --ifname) ifname="${2:?--ifname needs a name}"; shift ;;
        --service) service=true ;;
        -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
        *) die "unknown argument: $1 (main | arm, --ifname NAME, --service)" ;;
    esac
    shift
done
[[ -n "$role" ]] || die "say which machine: main (the laptop) or arm (the Jetson)"
[[ $EUID -ne 0 ]] || die "run it as the normal user; it uses sudo where needed"
if [[ "$role" == main ]]; then address=$LAPTOP peer=$JETSON; else address=$JETSON peer=$LAPTOP; fi

# --- The cable -----------------------------------------------------------------
if [[ -z "$ifname" ]]; then
    mapfile -t wired < <(nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="ethernet"{print $1}')
    ((${#wired[@]} == 1)) ||
        die "found ${#wired[@]} Ethernet ports (${wired[*]:-none}): plug the cable / adapter in, or give --ifname"
    ifname="${wired[0]}"
fi
say "cable on $ifname: $address/24"
nm_settings=(connection.interface-name "$ifname"
    ipv4.method manual ipv4.addresses "$address/24" ipv4.gateway ""
    ipv4.never-default yes ipv6.method link-local
    connection.autoconnect yes connection.autoconnect-priority 100)
if nmcli -t -f NAME connection show | grep -qx mlkdrg-link; then
    sudo nmcli connection modify mlkdrg-link "${nm_settings[@]}"
else
    sudo nmcli connection add type ethernet con-name mlkdrg-link "${nm_settings[@]}"
fi
# Other profiles on this port would fight for it at plug-in.
while IFS=: read -r name dev type; do
    [[ "$type" == 802-3-ethernet && "$name" != mlkdrg-link ]] || continue
    bound="$(nmcli -g connection.interface-name connection show "$name" 2>/dev/null || true)"
    if [[ "$bound" == "$ifname" ]]; then
        say "profile \"$name\" on $ifname: autoconnect off (mlkdrg-link replaces it)"
        sudo nmcli connection modify "$name" connection.autoconnect no
    fi
done < <(nmcli -t -f NAME,DEVICE,TYPE connection show)
if nmcli -t -f DEVICE device | grep -qx "$ifname"; then
    sudo nmcli connection up mlkdrg-link >/dev/null && say "mlkdrg-link is up"
else
    warn "$ifname is not plugged in now; mlkdrg-link comes up when it is"
fi

# --- DDS socket buffers -----------------------------------------------------------
# A head picture is 50-100 kB, many UDP fragments; Fast DDS takes the
# system's default buffer size, so raise the defaults, not only the maximum.
say "socket buffers: /etc/sysctl.d/60-ros-dds.conf"
sudo tee /etc/sysctl.d/60-ros-dds.conf >/dev/null <<'EOF'
# DDS over the cable between the laptop and the arm Jetson (scripts/setup_link.sh)
net.core.rmem_max=2147483647
net.core.wmem_max=2147483647
net.core.rmem_default=8388608
net.core.wmem_default=8388608
net.ipv4.ipfrag_time=3
net.ipv4.ipfrag_high_thresh=134217728
EOF
sudo sysctl -q --system

# --- Clock -----------------------------------------------------------------------
# The Jetson tells how old a head picture is from its stamp, so the clocks
# must agree to a few milliseconds.
if ! command -v chronyd >/dev/null; then
    say "installing chrony (replaces systemd-timesyncd)"
    sudo apt-get install -y chrony
fi
sudo mkdir -p /etc/chrony/conf.d
if [[ "$role" == main ]]; then
    sudo tee /etc/chrony/conf.d/mlkdrg-link.conf >/dev/null <<EOF
# The arm Jetson follows this clock over the cable (scripts/setup_link.sh).
allow 192.168.50.0/24
local stratum 10
EOF
else
    sudo tee /etc/chrony/conf.d/mlkdrg-link.conf >/dev/null <<EOF
# Follow the laptop's clock over the cable (scripts/setup_link.sh).
server $LAPTOP iburst prefer minpoll 2 maxpoll 4
makestep 0.1 3
EOF
fi
grep -qE '^\s*(confdir|include)\s+/etc/chrony/conf\.d' /etc/chrony/chrony.conf ||
    echo 'confdir /etc/chrony/conf.d' | sudo tee -a /etc/chrony/chrony.conf >/dev/null
sudo systemctl enable --now chrony >/dev/null 2>&1 || true
sudo systemctl restart chrony
say "chrony restarted ($( [[ $role == main ]] && echo "serving $peer" || echo "following $peer"))"

# --- The laptop's own settings -------------------------------------------------------
if [[ "$role" == main ]]; then
    say "udev rules: OAK-D, floor mouse, reSpeaker"
    sudo cp "$REPO"/config/80-mlkdrg-oak.rules "$REPO"/config/99-mlkdrg-odom-mouse.rules \
        "$REPO"/config/99-mlkdrg-respeaker.rules /etc/udev/rules.d/
    sudo udevadm control --reload-rules && sudo udevadm trigger
    id -nG | grep -qw dialout || { sudo usermod -aG dialout "$USER"; warn "added $USER to dialout: log out and in"; }
    id -nG | grep -qw plugdev || { sudo usermod -aG plugdev "$USER"; warn "added $USER to plugdev: log out and in"; }

    say "closing the lid does not suspend (after a reboot)"
    sudo mkdir -p /etc/systemd/logind.conf.d
    sudo tee /etc/systemd/logind.conf.d/mlkdrg-lid.conf >/dev/null <<'EOF'
# The laptop rides on the robot with the lid closed (scripts/setup_link.sh).
[Login]
HandleLidSwitch=ignore
HandleLidSwitchExternalPower=ignore
HandleLidSwitchDocked=ignore
EOF
    if command -v gsettings >/dev/null; then
        gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type nothing || true
        gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-battery-type nothing || true
        say "GNOME: no suspend when idle"
    fi
fi

# --- The Jetson's service ---------------------------------------------------------------
if [[ "$role" == arm ]] && $service; then
    say "mlkdrg-arm.service: arm_station at boot"
    sudo cp "$REPO/scripts/mlkdrg-arm.service" /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable mlkdrg-arm
    say "start it now with: sudo systemctl start mlkdrg-arm"
fi

say "done. Check: ping $peer, then scripts/ros2_link_test.py (code/arm_station/README.md)"
