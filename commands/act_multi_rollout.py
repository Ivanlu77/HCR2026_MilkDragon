"""Task-index selection and ACT Multi compatibility for the existing dual-arm rollout."""

from __future__ import annotations

from contextlib import contextmanager
import sys

from commands.act_multi_compat import adapted_dino_policy
from commands.act_multi_alignment import AlignmentConfig, alignment_inference
from commands.act_multi_completion import CompletionConfig, completion_inference


def select_task(config: dict, selector: str = "") -> tuple[int, str]:
    """Resolve an actual dataset task index or an exact saved task name."""
    if config.get("type") != "act_multi":
        raise ValueError("Expected an act_multi checkpoint")
    indices = config.get("task_indices") or list(range(config.get("num_tasks") or 0))
    names = config.get("task_names") or []
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(type(index) is not int or index < 0 for index in indices)
        or config.get("num_tasks", len(indices)) != len(indices)
        or (names and (len(names) != len(indices) or len(set(names)) != len(names)))
    ):
        raise ValueError("Invalid task-to-expert mapping in checkpoint")
    if not selector:
        index = config.get("default_task_index")
        if index is None:
            index = 2 if 2 in indices else indices[0]
    elif selector.lstrip("-").isdigit():
        index = int(selector)
    else:
        if selector not in names:
            raise ValueError(
                "Unknown task prompt; use --list-tasks for the checkpoint's saved mapping"
            )
        index = indices[names.index(selector)]
    if index not in indices:
        raise ValueError(
            f"Unknown task_index {index}; valid dataset indices: {indices}. Indices are zero-based."
        )
    name = names[indices.index(index)] if names else ""
    if "\n" in name or "\r" in name:
        raise ValueError("This shell launcher requires a single-line task name")
    return index, name


@contextmanager
def adapted_act_multi_policy():
    """Load every expert strictly and allow RGB resizing only inside the policy backbone."""
    from lerobot.policies.act_multi.modeling_act_multi import ACTMultiPolicy

    with adapted_dino_policy(ACTMultiPolicy) as policy_class:
        yield policy_class


def main() -> None:
    from commands.mixed_rollout import main as rollout_main

    alignment = AlignmentConfig.from_environment()
    completion = CompletionConfig.from_environment()
    if alignment is not None or completion is not None:
        # Fresh state and no queued interpolation at control/stop boundaries.
        for index, value in enumerate(sys.argv[1:], 1):
            if value.startswith("--interpolation_multiplier=") and value.split("=", 1)[1] != "1":
                raise ValueError("Visual monitoring/control requires --interpolation_multiplier=1")
            if value == "--interpolation_multiplier" and sys.argv[index+1] != "1":
                raise ValueError("Visual monitoring/control requires --interpolation_multiplier=1")
    with adapted_act_multi_policy(), alignment_inference(alignment), completion_inference(completion):
        rollout_main()


if __name__ == "__main__":
    main()
