"""
CPU and memory use of the computer the console runs on. No ROS imports.

Read from ``/proc`` (Linux, the Jetson): the CPU share is the busy part
of the time between two readings, so the first reading has none.
"""

from pathlib import Path


def cpu_times(text):
    """Return (busy, total) jiffies from the ``cpu`` line of /proc/stat."""
    for line in text.splitlines():
        if line.startswith('cpu '):
            values = [int(v) for v in line.split()[1:]]
            # idle + iowait are not busy; guest time is already in user.
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            total = sum(values[:8])
            return total - idle, total
    return None


def memory(text):
    """Return (used, total) bytes from /proc/meminfo, or None."""
    fields = {}
    for line in text.splitlines():
        name, _, rest = line.partition(':')
        parts = rest.split()
        if parts:
            fields[name] = int(parts[0]) * 1024
    total = fields.get('MemTotal')
    available = fields.get('MemAvailable', fields.get('MemFree'))
    if not total or available is None:
        return None
    return total - available, total


class Load:
    """CPU share since the last reading, and memory in use."""

    def __init__(self, proc='/proc'):
        """Read from ``proc`` (another folder in tests)."""
        self.proc = Path(proc)
        self.last = None        # (busy, total) of the previous reading

    def _read(self, name):
        try:
            return (self.proc / name).read_text()
        except OSError:
            return ''

    def read(self):
        """Return {cpu_percent, cores, mem_used, mem_total, mem_percent}."""
        state = {'cpu_percent': None, 'cores': None, 'mem_used': None,
                 'mem_total': None, 'mem_percent': None}
        stat = self._read('stat')
        now = cpu_times(stat)
        if now is not None:
            state['cores'] = sum(
                1 for line in stat.splitlines()
                if line.startswith('cpu') and line[3:4].isdigit())
            if self.last is not None and now[1] > self.last[1]:
                busy = now[0] - self.last[0]
                state['cpu_percent'] = round(
                    100.0 * busy / (now[1] - self.last[1]), 1)
            self.last = now
        used = memory(self._read('meminfo'))
        if used is not None:
            state.update(mem_used=used[0], mem_total=used[1],
                         mem_percent=round(100.0 * used[0] / used[1], 1))
        return state
