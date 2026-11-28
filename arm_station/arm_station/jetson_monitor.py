"""
The arm Jetson's own state, for the laptop's console.

Publishes ``/arm_jetson/system`` (``std_msgs/String``, JSON) once a second.

What a Jetson tells about itself, from ``/proc``, ``/sys`` and
``tegrastats`` (whichever is there; a field that cannot be read is null):

* the board: model, L4T release, power mode (``nvpmodel -q``), uptime;
* CPU: all cores together and each core (busy share, clock), load average;
* memory and swap (on a Jetson the GPU shares this memory);
* GPU: busy share and clock; the memory controller (EMC) share;
* temperatures (thermal zones), power rails (mW), the fan;
* the root disk;
* the Ethernet cable to the laptop: its speed, traffic, errors and drops;
* the clock against the laptop's (``chronyc tracking``);
* the processes using the most CPU, and the arm station's own.

Everything but the node itself is free of ROS, for the tests.
"""

import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import threading
import time

TOP_PROCESSES = 6

# ---- reading /proc ---------------------------------------------------------


def cpu_lines(text):
    """Return ``{'cpu': (busy, total), 'cpu0': ..., ...}`` from /proc/stat."""
    found = {}
    for line in text.splitlines():
        if not line.startswith('cpu'):
            continue
        name, *values = line.split()
        values = [int(v) for v in values]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        total = sum(values[:8])
        found[name] = (total - idle, total)
    return found


def shares(before, after):
    """Return each CPU's busy percent between two :func:`cpu_lines`."""
    result = {}
    for name, (busy, total) in after.items():
        if name not in before:
            continue
        d_total = total - before[name][1]
        d_busy = busy - before[name][0]
        result[name] = (round(100.0 * d_busy / d_total, 1)
                        if d_total > 0 else 0.0)
    return result


def meminfo(text):
    """Return memory and swap in MB from /proc/meminfo."""
    fields = {}
    for line in text.splitlines():
        name, _, rest = line.partition(':')
        parts = rest.split()
        if parts:
            fields[name] = int(parts[0]) / 1024.0
    total = fields.get('MemTotal')
    available = fields.get('MemAvailable', fields.get('MemFree'))
    swap_total = fields.get('SwapTotal', 0.0)
    swap_free = fields.get('SwapFree', 0.0)
    if not total or available is None:
        return None
    return {
        'total_mb': round(total), 'used_mb': round(total - available),
        'cached_mb': round(fields.get('Cached', 0.0)),
        'swap_total_mb': round(swap_total),
        'swap_used_mb': round(swap_total - swap_free),
    }


# ---- tegrastats --------------------------------------------------------------

_GR3D = re.compile(r'GR3D_FREQ (\d+)%(?:@\[?(\d+))?')
_EMC = re.compile(r'EMC_FREQ (\d+)%(?:@(\d+))?')
_RAIL = re.compile(r'\b([A-Z][A-Z0-9_]+) (\d+)mW/(\d+)mW')
_TEMP = re.compile(r'\b([A-Za-z][\w-]*)@(-?\d+(?:\.\d+)?)C\b')
_CPU = re.compile(r'CPU \[([^\]]*)\]')


def tegrastats(line):
    """
    Return what one ``tegrastats`` line says, or {}.

    For example (Orin, JetPack 6): ``... CPU [2%@1510,off,...] EMC_FREQ
    0%@2133 GR3D_FREQ 31%@[612] ... cpu@46.5C gpu@46.1C ... VDD_IN
    4510mW/4510mW VDD_CPU_GPU_CV 476mW/476mW``. The fields vary between
    JetPack releases: whatever matches is taken.
    """
    found = {}
    match = _GR3D.search(line)
    if match:
        found['gpu_percent'] = float(match.group(1))
        if match.group(2):
            found['gpu_mhz'] = float(match.group(2))
    match = _EMC.search(line)
    if match:
        found['emc_percent'] = float(match.group(1))
        if match.group(2):
            found['emc_mhz'] = float(match.group(2))
    rails = {name: {'mw': int(now), 'avg_mw': int(avg)}
             for name, now, avg in _RAIL.findall(line)}
    if rails:
        found['power'] = rails
    temps = {name: float(value) for name, value in _TEMP.findall(line)
             if not name.startswith(('EMC', 'GR3D'))}
    if temps:
        found['temps'] = temps
    match = _CPU.search(line)
    if match:
        cores = []
        for item in match.group(1).split(','):
            item = item.strip()
            parts = re.match(r'(\d+)%@(\d+)', item)
            cores.append(None if item == 'off' or not parts else
                         {'percent': float(parts.group(1)),
                          'mhz': float(parts.group(2))})
        found['cpu_cores'] = cores
    return found


class Tegrastats:
    """``tegrastats --interval`` in the background; its latest line, parsed."""

    def __init__(self, interval_ms=1000, command='tegrastats'):
        """Start tegrastats if it is installed (it is on every Jetson)."""
        self.latest = {}
        self.at = None
        self.process = None
        if shutil.which(command) is None:
            return
        try:
            self.process = subprocess.Popen(
                [command, '--interval', str(int(interval_ms))],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                start_new_session=True)
        except OSError:
            self.process = None
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            parsed = tegrastats(line)
            if parsed:
                self.latest, self.at = parsed, time.monotonic()

    def fresh(self, max_age_s=3.0):
        """Return the latest reading if recent, else {}."""
        if self.at is None or time.monotonic() - self.at > max_age_s:
            return {}
        return self.latest

    def close(self):
        """Stop tegrastats."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()


# ---- reading /sys ------------------------------------------------------------

def read(path, default=None):
    """Return a small file's text, stripped, or ``default``."""
    try:
        return Path(path).read_text(encoding='utf-8', errors='replace').strip()
    except OSError:
        return default


def number(path, scale=1.0, default=None):
    """Return a file's number times ``scale``, or ``default``."""
    text = read(path)
    try:
        return float(text.split()[0]) * scale
    except (AttributeError, ValueError, IndexError):
        return default


def thermal_zones(root='/sys/class/thermal'):
    """Return ``{zone type: degrees C}``."""
    temps = {}
    for zone in sorted(Path(root).glob('thermal_zone*')):
        kind = read(zone / 'type')
        value = number(zone / 'temp', 0.001)
        # -256 C and similar: a zone without a sensor behind it.
        if kind and value is not None and -40.0 < value < 150.0:
            temps[kind] = round(value, 1)
    return temps


def core_clocks(root='/sys/devices/system/cpu'):
    """Return each online core's clock in MHz (None when off)."""
    clocks = []
    for core in sorted(Path(root).glob('cpu[0-9]*'),
                       key=lambda p: int(p.name[3:])):
        online = read(core / 'online', '1') != '0'
        mhz = number(core / 'cpufreq' / 'scaling_cur_freq', 0.001)
        clocks.append(round(mhz) if online and mhz else None)
    return clocks


GPU_LOAD_FILES = (
    '/sys/devices/platform/bus@0/17000000.gpu/load',     # Orin
    '/sys/devices/platform/17000000.gpu/load',
    '/sys/devices/platform/gpu.0/load',                  # Xavier, Nano
    '/sys/devices/gpu.0/load',
)


def gpu_sysfs():
    """Return the GPU's busy percent and clock from /sys, if they are there."""
    found = {}
    for path in GPU_LOAD_FILES:
        load = number(path, 0.1)            # per mille
        if load is not None:
            found['gpu_percent'] = round(load, 1)
            break
    for device in Path('/sys/class/devfreq').glob('*'):
        name = device.resolve().name
        if 'gpu' in name or name.startswith(('17000000', '57000000')):
            mhz = number(device / 'cur_freq', 1e-6)
            if mhz:
                found['gpu_mhz'] = round(mhz)
                found['gpu_max_mhz'] = round(
                    number(device / 'max_freq', 1e-6, 0.0))
            break
    return found


def fan(root='/sys/class/hwmon'):
    """Return the fan's PWM percent and speed, if there is one."""
    for hwmon in Path(root).glob('hwmon*'):
        name = read(hwmon / 'name', '')
        if 'fan' not in name:
            continue
        pwm = number(hwmon / 'pwm1')
        rpm = number(hwmon / 'rpm', default=number(hwmon / 'fan1_input'))
        return {'percent': None if pwm is None else round(pwm / 2.55),
                'rpm': rpm}
    return None


def board():
    """Return the board's model, L4T release and power mode."""
    model = read('/proc/device-tree/model', '')
    model = model.replace('\x00', '').strip() if model else ''
    release = read('/etc/nv_tegra_release', '')
    match = re.search(r'R(\d+).*REVISION: ([\d.]+)', release or '')
    l4t = f'{match.group(1)}.{match.group(2)}' if match else ''
    mode = ''
    if shutil.which('nvpmodel'):
        try:
            done = subprocess.run(['nvpmodel', '-q'], capture_output=True,
                                  text=True, timeout=3)
            found = re.search(r'NV Power Mode:\s*(\S+)', done.stdout)
            mode = found.group(1) if found else ''
        except (OSError, subprocess.SubprocessError):
            pass
    return {'model': model, 'l4t': l4t, 'power_mode': mode,
            'hostname': socket.gethostname()}


# ---- the cable and the clock -----------------------------------------------------

def link_interface(prefix='192.168.50.'):
    """Return (interface, address) of the cable to the laptop, or ('', '')."""
    try:
        done = subprocess.run(['ip', '-4', '-o', 'addr', 'show'],
                              capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return '', ''
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[3].startswith(prefix):
            return parts[1], parts[3].split('/')[0]
    return '', ''


def link_counters(interface, root='/sys/class/net'):
    """Return the interface's speed and byte, error and drop counters."""
    base = Path(root) / interface
    stats = base / 'statistics'
    speed = number(base / 'speed')
    return {
        'speed_mbps': None if speed is None or speed < 0 else speed,
        'up': read(base / 'operstate', '') == 'up',
        'rx_bytes': number(stats / 'rx_bytes', default=0.0),
        'tx_bytes': number(stats / 'tx_bytes', default=0.0),
        'rx_errors': number(stats / 'rx_errors', default=0.0),
        'tx_errors': number(stats / 'tx_errors', default=0.0),
        'rx_dropped': number(stats / 'rx_dropped', default=0.0),
        'tx_dropped': number(stats / 'tx_dropped', default=0.0),
    }


def chrony(text):
    """Return the clock offset (ms, + = ahead) and source from chronyc tracking."""
    found = {}
    match = re.search(r'Reference ID\s*:\s*\S+\s*\(([^)]*)\)', text)
    if match:
        found['source'] = match.group(1)
    match = re.search(r'System time\s*:\s*([\d.]+) seconds (fast|slow)', text)
    if match:
        sign = 1.0 if match.group(2) == 'fast' else -1.0
        found['offset_ms'] = round(sign * float(match.group(1)) * 1000.0, 3)
    match = re.search(r'Leap status\s*:\s*(.+)', text)
    if match:
        found['status'] = match.group(1).strip()
    return found


def clock():
    """Return :func:`chrony` of ``chronyc tracking`` now, or {}."""
    if not shutil.which('chronyc'):
        return {}
    try:
        done = subprocess.run(['chronyc', 'tracking'], capture_output=True,
                              text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return {}
    return chrony(done.stdout)


# ---- processes -----------------------------------------------------------------

def process_table(root='/proc'):
    """Return ``{pid: (name, cpu ticks, rss MB, command line)}``."""
    page_mb = os.sysconf('SC_PAGE_SIZE') / 2**20
    table = {}
    for entry in Path(root).iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / 'stat').read_text()
            command = (entry / 'cmdline').read_bytes().replace(
                b'\x00', b' ').decode(errors='replace').strip()
        except OSError:
            continue
        # The name is in parentheses and may hold spaces.
        name = stat[stat.find('(') + 1:stat.rfind(')')]
        fields = stat[stat.rfind(')') + 2:].split()
        try:
            ticks = int(fields[11]) + int(fields[12])      # utime + stime
            rss = int(fields[21]) * page_mb
        except (IndexError, ValueError):
            continue
        table[int(entry.name)] = (name, ticks, rss, command)
    return table


def role(command):
    """Return what a process is for the robot ('' for anything else)."""
    if 'commands.policy_worker' in command:
        return 'policy worker'
    if 'arm_station/arm_station' in command or 'lib/arm_station/arm_station' in command:
        return 'arm station'
    if 'jetson_monitor' in command:
        return 'this monitor'
    if 'commands.arm_tool' in command:
        return 'arm tool'
    return ''


def top_processes(before, after, seconds, count=TOP_PROCESSES):
    """
    Return the processes using the most CPU between two tables.

    Each ``{'pid', 'name', 'role', 'cpu_percent' (of one core), 'rss_mb'}``;
    the robot's own processes are always in, after the busiest others.
    """
    hz = os.sysconf('SC_CLK_TCK')
    rows = []
    for pid, (name, ticks, rss, command) in after.items():
        old = before.get(pid)
        if old is None or old[3] != command:
            continue
        percent = 100.0 * (ticks - old[1]) / hz / max(seconds, 1e-6)
        rows.append({'pid': pid, 'name': name, 'role': role(command),
                     'cpu_percent': round(percent, 1), 'rss_mb': round(rss)})
    rows.sort(key=lambda r: -r['cpu_percent'])
    ours = [r for r in rows if r['role']]
    others = [r for r in rows if not r['role']][:count]
    return sorted(ours + others, key=lambda r: -r['cpu_percent'])


# ---- one reading ---------------------------------------------------------------

class Monitor:
    """What the Jetson says about itself; :meth:`read` once a second."""

    def __init__(self, link_prefix='192.168.50.', stats=None):
        """Take the first CPU and process counts to measure against."""
        self.link_prefix = link_prefix
        self.board = board()
        self.stats = Tegrastats() if stats is None else stats
        self.cpu = cpu_lines(read('/proc/stat', ''))
        self.processes = process_table()
        self.at = time.monotonic()
        self.link = ('', '')
        self.link_at = 0.0
        self.counters = None
        self.clock = {}
        self.clock_at = 0.0

    def read(self):
        """Return one reading as a dict (JSON-ready)."""
        now = time.monotonic()
        seconds = max(now - self.at, 1e-3)
        cpu = cpu_lines(read('/proc/stat', ''))
        busy = shares(self.cpu, cpu)
        processes = process_table()
        top = top_processes(self.processes, processes, seconds)
        self.cpu, self.processes, self.at = cpu, processes, now

        clocks = core_clocks()
        cores = []
        for index, mhz in enumerate(clocks):
            share = busy.get(f'cpu{index}')
            cores.append({'percent': share if mhz is not None else None,
                          'mhz': mhz})
        teg = self.stats.fresh()
        gpu = gpu_sysfs()
        for key in ('gpu_percent', 'gpu_mhz'):
            if key in teg:
                gpu[key] = teg[key]
        temps = thermal_zones() or teg.get('temps', {})

        if now - self.link_at > 10.0:       # the address rarely changes
            self.link, self.link_at = link_interface(self.link_prefix), now
        interface, address = self.link
        link = None
        if interface:
            counters = link_counters(interface)
            link = {'interface': interface, 'address': address,
                    'speed_mbps': counters['speed_mbps'],
                    'up': counters['up']}
            if self.counters and self.counters[0] == interface:
                old, span = self.counters[1], now - self.counters[2]
                for key in ('rx', 'tx'):
                    delta = counters[f'{key}_bytes'] - old[f'{key}_bytes']
                    link[f'{key}_mbit_s'] = round(
                        max(delta, 0) * 8 / 1e6 / max(span, 1e-3), 2)
            for key in ('rx_errors', 'tx_errors', 'rx_dropped', 'tx_dropped'):
                link[key] = int(counters[key])
            self.counters = (interface, counters, now)
        if now - self.clock_at > 5.0:
            self.clock, self.clock_at = clock(), now

        try:
            uptime = float(read('/proc/uptime', '0').split()[0])
        except (ValueError, IndexError):
            uptime = None
        try:
            load = os.getloadavg()
        except OSError:
            load = None
        disk = shutil.disk_usage('/')
        return {
            'time': time.time(),
            'board': self.board,
            'uptime_s': uptime,
            'cpu': {'percent': busy.get('cpu'), 'cores': cores,
                    'load': None if load is None
                    else [round(x, 2) for x in load]},
            'memory': meminfo(read('/proc/meminfo', '')),
            'gpu': gpu or None,
            'emc_percent': teg.get('emc_percent'),
            'temps': temps,
            'power': teg.get('power') or {},
            'fan': fan(),
            'disk': {'total_gb': round(disk.total / 1e9, 1),
                     'used_gb': round(disk.used / 1e9, 1)},
            'link': link,
            'clock': self.clock,
            'processes': top,
            'tegrastats': bool(teg),
        }

    def close(self):
        """Stop tegrastats."""
        self.stats.close()


def main(args=None):
    """Publish :meth:`Monitor.read` on /arm_jetson/system once a second."""
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_msgs.msg import String

    rclpy.init(args=args)
    node = Node('jetson_monitor')
    period = float(node.declare_parameter('period_s', 1.0).value)
    prefix = str(node.declare_parameter('link_prefix', '192.168.50.').value)
    monitor = Monitor(prefix)
    publisher = node.create_publisher(String, '/arm_jetson/system', 10)

    def tick():
        try:
            publisher.publish(String(data=json.dumps(monitor.read())))
        except Exception as error:      # noqa: BLE001 - keep publishing
            node.get_logger().warn(f'Reading the Jetson failed: {error}')

    node.create_timer(period, tick)
    node.get_logger().info(
        'Jetson monitor: /arm_jetson/system every '
        f'{period:g} s (tegrastats {"on" if monitor.stats.process else "not found"})')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        monitor.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
