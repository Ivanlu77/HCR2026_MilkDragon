"""
The wake score each wake word needs, one threshold per wake word.

The voice node starts with the thresholds in :data:`THRESHOLD_FILE`, on
this machine only, or :data:`DEFAULT` for a wake word it has none for.
The console's Debug > Voice changes them while the robot runs and its
Apply button saves them there, so the next start uses them too.
"""

from datetime import datetime
import json
from pathlib import Path

THRESHOLD_FILE = Path.home() / '.ros' / 'mlkdrg_wake_thresholds.json'
# Wake words with a threshold of their own, and the text found in the
# openWakeWord model names (file names) of each.
WAKE_KEYS = {'milk_dragon': ('milk',), 'nailong': ('nailong',)}
# The retrained models wake on ordinary sound well above 0.2, so they
# start high and are lowered in Debug > Voice.
DEFAULT = 0.8
LOW, HIGH = 0.05, 0.95


def wake_key(model):
    """Return the WAKE_KEYS key of an openWakeWord model name, or None."""
    name = model.lower()
    for key, parts in WAKE_KEYS.items():
        if any(part in name for part in parts):
            return key
    return None


def load(path=THRESHOLD_FILE):
    """{key: threshold} for every wake word: saved, else DEFAULT."""
    values = dict.fromkeys(WAKE_KEYS, DEFAULT)
    try:
        saved = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return values
    for key in WAKE_KEYS:
        try:
            values[key] = min(HIGH, max(LOW, float(saved[key])))
        except (KeyError, TypeError, ValueError):
            pass
    return values


def save(values, path=THRESHOLD_FILE):
    """Write {key: threshold} for the wake words; return what was written."""
    data = {key: round(min(HIGH, max(LOW, float(values[key]))), 3)
            for key in WAKE_KEYS}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {**data, 'saved_at': datetime.now().isoformat(timespec='seconds')},
        indent=2) + '\n')
    return data
