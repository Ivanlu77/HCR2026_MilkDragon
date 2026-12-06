"""Optional completion-head confirmation plus dataset end-state range stopping."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
import math
import os
import time

from commands.act_multi_end_states import DEFAULT_END_RANGES_PATH, EndStateRanges

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompletionConfig:
    hz: float = 5.
    threshold: float = .8
    count: int = 3
    joint_margin: float = 3.
    gripper_margin: float = 5.
    end_seconds: float = .5
    end_ranges_path: str = str(DEFAULT_END_RANGES_PATH)

    def validate(self, fps=None):
        if any(not math.isfinite(value) or value <= 0 for value in (self.hz, self.end_seconds)):
            raise ValueError("Completion frequency and end-state hold time must be finite and positive")
        if any(not math.isfinite(value) or value < 0 for value in (self.joint_margin, self.gripper_margin)):
            raise ValueError("End-state range margins must be finite and nonnegative")
        if not math.isfinite(self.threshold) or not 0 < self.threshold <= 1:
            raise ValueError("COMPLETE_THRESHOLD must be in (0,1]")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("COMPLETE_COUNT must be a positive integer")
        if fps is not None and (not math.isfinite(fps) or self.hz > fps):
            raise ValueError("COMPLETE_HZ must not exceed rollout FPS")

    @classmethod
    def from_environment(cls):
        def enabled(variable):
            value = os.environ.get(variable, "0").lower()
            if value in ("0", "false", "no", "off", ""):
                return False
            if value in ("1", "true", "yes", "on"):
                return True
            raise ValueError(f"{variable} must be true/false or 1/0")
        current, legacy = enabled("STOP_ON_COMPLETE_END"), enabled("STOP_ON_COMPLETE_RETURN")
        if not (current or legacy):
            return None
        values = {}
        for field, variable, old in (
            ("hz", "COMPLETE_HZ", ""), ("threshold", "COMPLETE_THRESHOLD", ""),
            ("joint_margin", "COMPLETE_END_JOINT_MARGIN", "COMPLETE_RETURN_TOL"),
            ("gripper_margin", "COMPLETE_END_GRIPPER_MARGIN", "COMPLETE_GRIPPER_TOL"),
            ("end_seconds", "COMPLETE_END_HOLD_SECONDS", "COMPLETE_RETURN_SECONDS"),
        ):
            value = os.environ.get(variable, os.environ.get(old))
            if value is not None:
                values[field] = float(value)
        if "COMPLETE_COUNT" in os.environ:
            values["count"] = int(os.environ["COMPLETE_COUNT"])
        if "COMPLETE_END_RANGES_PATH" in os.environ:
            values["end_ranges_path"] = os.environ["COMPLETE_END_RANGES_PATH"]
        config = cls(**values)
        config.validate()
        return config


class CompletionEndController:
    """Latch N fresh positives, then require every measured joint in its task's end range.

    The first observed state is logged for audit only. No initial-pose distance
    or departure test participates in confirmation or stopping.
    """

    def __init__(self, config, names, target, emit=None):
        config.validate()
        self.config, self.names = config, list(names)
        self.emit = emit or (lambda *args, **kwargs: None)
        self.set_target(target)

    def set_target(self, target):
        target.validate()
        if tuple(self.names) != target.names:
            raise ValueError("End-state target must follow deployed actuator order")
        self.target = target
        margins = [self.config.gripper_margin if "gripper" in key else self.config.joint_margin for key in self.names]
        self.lower = [lo-margin for lo, margin in zip(target.lower, margins, strict=True)]
        self.upper = [hi+margin for hi, margin in zip(target.upper, margins, strict=True)]
        if not all(math.isfinite(value) for value in self.lower+self.upper):
            raise ValueError("Expanded end-state bounds must remain finite")
        self.reset()

    def reset(self):
        self.started = False
        self.consecutive = 0
        self.confirmed = False
        self.done = False
        self.near_since = None
        self.next_prediction = -math.inf
        self.last_probability = None

    def step(self, measured, predict, now=None):
        if self.done:
            return True
        now = time.monotonic() if now is None else now
        measured = [float(value) for value in measured]
        if len(measured) != len(self.names) or any(not math.isfinite(value) for value in measured):
            raise ValueError("End-state checking needs finite measured positions for every actuator")
        if not self.started:
            self.started = True
            self.emit("completion_run_start", positions=dict(zip(self.names, measured, strict=True)))
            self.emit("completion_end_range", task_index=self.target.task_index, task=self.target.task_name,
                      source=self.target.source_path, episode_count=self.target.episode_count,
                      lower=dict(zip(self.names, self.lower, strict=True)), upper=dict(zip(self.names, self.upper, strict=True)))
        outside = [name for name, value, lo, hi in zip(self.names, measured, self.lower, self.upper, strict=True)
                   if not lo-1e-6 <= value <= hi+1e-6]
        inside = not outside
        prediction_due = now >= self.next_prediction
        if prediction_due:
            self.next_prediction = now + 1/self.config.hz
            probability = float(predict())
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Invalid task-completion probability")
            self.last_probability = probability
            if not self.confirmed:
                self.consecutive = self.consecutive + 1 if probability >= self.config.threshold else 0
                if self.consecutive >= self.config.count:
                    self.confirmed = True
                    self.emit("completion_confirmed", probability=probability, consecutive=self.consecutive)
        if self.confirmed and inside:
            if self.near_since is None:
                self.near_since = now
                self.emit("completion_end_wait", hold_seconds=self.config.end_seconds)
            if now-self.near_since + 1e-9 >= self.config.end_seconds:
                self.done = True
                self.emit("completion_end_stop", task_index=self.target.task_index,
                          positions=dict(zip(self.names, measured, strict=True)), probability=self.last_probability)
        else:
            self.near_since = None
        if prediction_due or self.done:
            held = 0. if self.near_since is None else min(now-self.near_since, self.config.end_seconds)
            self.emit("completion_prediction" if prediction_due else "completion_status",
                      probability=self.last_probability, threshold=self.config.threshold,
                      consecutive=self.consecutive, required_count=self.config.count,
                      confirmed=self.confirmed, end_trigger=self.done, task_index=self.target.task_index,
                      in_end_range=inside, outside_joints=outside, end_hold_seconds=held,
                      required_end_seconds=self.config.end_seconds)
        return self.done

    @property
    def outcome(self):
        if self.done:
            return "complete_in_end_range"
        return "confirmed_end_not_reached" if self.confirmed else "completion_not_confirmed"


def attach_completion_monitor(engine, config, **kwargs):
    """Decorate one commands-owned sync engine; preserve its action/guard behavior."""
    import torch
    from lerobot.policies import prepare_observation_for_inference

    policy = kwargs["policy"]
    config.validate(float(kwargs["fps"]))
    if policy.name != "act_multi" or not getattr(policy.config, "use_task_complete_head", False):
        raise ValueError("Completion stopping requires ACT Multi with use_task_complete_head=true")
    if kwargs.get("use_torch_compile"):
        raise ValueError("Completion stopping requires eager synchronous inference")
    keys = kwargs["ordered_action_keys"]
    names = kwargs["dataset_features"]["observation.state"]["names"]
    if len(names) != len(keys) or set(names) != set(keys):
        raise ValueError("Completion stopping needs one named measured position per action joint")
    ranges = EndStateRanges(config.end_ranges_path)

    def current_target():
        if engine.task:
            if engine.task not in policy.config.task_names:
                raise ValueError("End-state stopping needs an exact saved ACT task name")
            index = policy.config.task_indices[policy.config.task_names.index(engine.task)]
        else:
            index = policy.config.default_task_index
        return ranges.for_task(index, keys, engine.task)

    target = current_target()
    robot = kwargs["robot_wrapper"]
    if not robot.supports_position_hold:
        raise ValueError("Completion stopping requires position-hold support")
    robot.configure_position_hold()
    shutdown = kwargs["shutdown_event"]
    if shutdown is None:
        raise ValueError("Completion stopping requires the rollout shutdown event")

    def emit(event, **fields):
        if event in ("completion_prediction", "completion_status"):
            logger.info(
                "completion_status probability=%.3f threshold=%.2f stacked_complete=%d/%d "
                "completion_latched=%s task_index=%s in_end_range=%s outside_joints=%s "
                "end_hold=%.2f/%.2fs end_trigger=%s",
                fields["probability"], fields["threshold"], fields["consecutive"], fields["required_count"],
                "ON" if fields["confirmed"] else "OFF", fields["task_index"],
                "ON" if fields["in_end_range"] else "OFF", ",".join(fields["outside_joints"]) or "none",
                fields["end_hold_seconds"], fields["required_end_seconds"], "ON" if fields["end_trigger"] else "OFF",
            )
        else:
            logger.info("%s %s", event, fields)
        from commands import mixed_rollout
        if mixed_rollout._action_trace is not None:
            mixed_rollout._action_trace.write(event, **fields)

    controller = CompletionEndController(config, keys, target, emit)
    engine.completion_controller = controller
    state_order = [names.index(key) for key in keys]
    task_version = engine.task_version
    original_get_action, original_reset = engine.get_action, engine.reset
    original_dispatch, original_stop, original_pause = engine.dispatch_allowed, engine.stop, engine.pause

    def predict(frame):
        observation = prepare_observation_for_inference(
            {key: frame[key] for key in policy.config.image_features}, engine._device)
        with torch.inference_mode():
            result = policy.predict_task_completion(observation)
        if result.shape != (1,) or not torch.isfinite(result).all():
            raise ValueError("Invalid task-completion head output")
        return float(result[0])

    def get_action(frame):
        if controller.done or frame is None:
            return None
        if engine.task_version != task_version:
            reset()
        measured = torch.as_tensor(frame["observation.state"]).reshape(-1).tolist()
        measured = [measured[index] for index in state_order]
        if controller.step(measured, lambda: predict(frame)):
            shutdown.set()  # successful shutdown, using the normal dispatch hold gate/teardown
            return None
        return original_get_action(frame)

    def reset():
        nonlocal task_version
        original_reset()
        controller.set_target(current_target())
        task_version = engine.task_version

    def pause():
        if not controller.confirmed:
            controller.consecutive = 0
        controller.near_since = None
        original_pause()

    def stop():
        emit("completion_result", outcome=controller.outcome, confirmed=controller.confirmed,
             end_reached=controller.done, task_index=controller.target.task_index, probability=controller.last_probability)
        original_stop()

    engine.get_action = get_action
    engine.dispatch_allowed = lambda: not controller.done and original_dispatch()
    engine.reset, engine.pause, engine.stop = reset, pause, stop
    return engine


@contextmanager
def completion_inference(config):
    if config is None:
        yield
        return
    import lerobot.rollout.context as context
    original = context.create_inference_engine

    def create(inference_config, **kwargs):
        if inference_config.type != "sync":
            raise ValueError("Completion stopping supports only synchronous inference")
        return attach_completion_monitor(original(inference_config, **kwargs), config, **kwargs)

    context.create_inference_engine = create
    try:
        yield
    finally:
        context.create_inference_engine = original
