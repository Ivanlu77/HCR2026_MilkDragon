"""Load named, task-specific empirical episode-end state ranges."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

DEFAULT_END_RANGES_PATH = Path(__file__).resolve().parent / "end_state_ranges/annotated_combined_1202_224.json"


@dataclass(frozen=True)
class EndStateTarget:
    task_index: int
    task_name: str
    names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    episode_count: int
    source_path: str = ""

    def validate(self):
        if not self.names or any(not isinstance(key, str) or not key.endswith(".pos") for key in self.names) or len(set(self.names)) != len(self.names):
            raise ValueError("End-state ranges require unique named position actuators")
        if len(self.lower) != len(self.names) or len(self.upper) != len(self.names):
            raise ValueError("End-state range dimensions do not match joint names")
        if any(not math.isfinite(lo) or not math.isfinite(hi) or lo > hi for lo, hi in zip(self.lower, self.upper, strict=True)):
            raise ValueError("End-state range bounds must be finite with min <= max")
        if type(self.task_index) is not int or self.task_index < 0 or self.episode_count < 1:
            raise ValueError("Invalid task index or endpoint count in end-state ranges")


class EndStateRanges:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        try:
            saved = json.loads(self.path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot load COMPLETE_END_RANGES_PATH {self.path}: {error}") from error
        if not isinstance(saved, dict) or saved.get("format") != "act_multi_end_state_ranges_v1" or saved.get("runtime_feature") != "observation.state":
            raise ValueError("Expected an act_multi_end_state_ranges_v1 measured-state summary")
        self.targets = {}
        try:
            names = tuple(saved["state_names"])
            for key, task in saved["tasks"].items():
                target = EndStateTarget(int(key), task["task_name"], names,
                                        tuple(map(float, task["state"]["min"])),
                                        tuple(map(float, task["state"]["max"])),
                                        int(task["episode_count"]), str(self.path))
                target.validate()
                if target.task_index != task["task_index"] or target.task_index in self.targets:
                    raise ValueError("Inconsistent task index in end-state summary")
                self.targets[target.task_index] = target
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid end-state summary {self.path}: {error}") from error
        if not self.targets:
            raise ValueError("End-state summary contains no tasks")

    def for_task(self, task_index, names, task_name=""):
        try:
            target = self.targets[task_index]
        except KeyError as error:
            raise ValueError(f"No end-state range for task_index={task_index}") from error
        if len(names) != len(target.names) or set(names) != set(target.names):
            raise ValueError("End-state summary joint names do not match the deployed action/state names")
        if task_name and task_name != target.task_name:
            raise ValueError(f"End-state range task name does not match checkpoint task_index={task_index}")
        order = [target.names.index(name) for name in names]
        return EndStateTarget(target.task_index, target.task_name, tuple(names),
                              tuple(target.lower[index] for index in order), tuple(target.upper[index] for index in order),
                              target.episode_count, target.source_path)
