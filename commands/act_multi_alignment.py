"""Opt-in pause alignment or a right-pan guard on ACT output actions.

All pan limits/gains use the robot driver's calibrated position-command units.
ALIGN_IMAGE_SIGN is the sign of d(image object x)/d(shoulder pan), NOT the
direction the physical arm turns. It must be supplied explicitly (+1 or -1).
Pixel error is evaluated on a configurable reference width (224 by default).
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import math
import os
import time

logger = logging.getLogger(__name__)
PAN_KEY = "right_shoulder_pan.pos"


@dataclass(frozen=True)
class AlignmentConfig:
    image_sign: int
    hz: float = 5.
    tolerance_px: float = 5.
    pixel_width: float = 224.
    stop_seconds: float = .5
    stop_epsilon: float = .3
    rearm_delta: float = 1.
    confidence: float = .8
    # Approximate reference: 80 px at width 224 corresponds to 30 degrees.
    kp: float = 30. / 80.
    max_step: float = 3.
    max_speed: float = 15.
    max_offset: float = 35.
    max_seconds: float = 12.
    lost_seconds: float = 1.
    mode: str = "stop"

    def validate(self, fps=None):
        if self.mode not in ("stop", "pan_guard"):
            raise ValueError("Visual control mode must be stop or pan_guard")
        if self.image_sign not in (-1, 1):
            raise ValueError("ALIGN_IMAGE_SIGN must be +1 or -1: sign of object image-x change when pan increases")
        positive = (self.hz, self.pixel_width, self.stop_seconds, self.stop_epsilon, self.rearm_delta,
                    self.kp, self.max_step, self.max_speed, self.max_offset, self.max_seconds, self.lost_seconds)
        if any(not math.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Alignment rates, durations, gains and position bounds must be finite and positive")
        if not math.isfinite(self.tolerance_px) or not 0 <= self.tolerance_px < self.pixel_width/2:
            raise ValueError("ALIGN_TOLERANCE_PX must be nonnegative and smaller than half ALIGN_PIXEL_WIDTH")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("ALIGN_CONFIDENCE must be in [0,1]")
        if self.lost_seconds < 1/self.hz:
            raise ValueError("ALIGN_LOST_SECONDS must allow at least one predictor interval")
        if fps is not None and (not math.isfinite(fps) or self.hz > fps):
            raise ValueError("ALIGN_HZ must not exceed rollout FPS")

    @classmethod
    def from_environment(cls):
        def enabled(variable):
            value = os.environ.get(variable, "0").lower()
            if value in ("0", "false", "no", "off", ""):
                return False
            if value in ("1", "true", "yes", "on"):
                return True
            raise ValueError(f"{variable} must be true/false or 1/0")

        on_stop = enabled("ALIGN_ON_STOP")
        pan_guard = enabled("VISUAL_PAN_GUARD")
        if on_stop and pan_guard:
            raise ValueError("Choose only one of ALIGN_ON_STOP and VISUAL_PAN_GUARD")
        if not (on_stop or pan_guard):
            return None
        if "ALIGN_IMAGE_SIGN" not in os.environ:
            raise ValueError("Set ALIGN_IMAGE_SIGN=+1 if increasing pan moves OBJECT image x right, or -1 if left; physical arm direction alone is insufficient")
        values = {"image_sign": int(os.environ["ALIGN_IMAGE_SIGN"]),
                  "mode": "pan_guard" if pan_guard else "stop"}
        for field, variable in (
            ("hz", "ALIGN_HZ"), ("tolerance_px", "ALIGN_TOLERANCE_PX"),
            ("pixel_width", "ALIGN_PIXEL_WIDTH"), ("stop_seconds", "ALIGN_STOP_SECONDS"),
            ("stop_epsilon", "ALIGN_STOP_EPS"), ("rearm_delta", "ALIGN_REARM_DELTA"),
            ("confidence", "ALIGN_CONFIDENCE"), ("kp", "ALIGN_PAN_KP"),
            ("max_step", "ALIGN_MAX_STEP"), ("max_speed", "ALIGN_MAX_SPEED"),
            ("max_offset", "ALIGN_MAX_OFFSET"), ("max_seconds", "ALIGN_MAX_SECONDS"),
            ("lost_seconds", "ALIGN_LOST_SECONDS"),
        ):
            if variable in os.environ:
                values[field] = float(os.environ[variable])
        config = cls(**values)
        config.validate()
        return config


class StopAlignmentController:
    """Hardware-free state machine; outputs canonical raw position targets.

    Both measured positions and ACT targets must stay stable over the stop
    window. The other joints retain their last ACT targets throughout alignment.
    Once a pause is handled, cumulative ACT movement must rearm the trigger.
    Invalid/lost detections, total offset or time limits latch a fault and
    prohibit automatic ACT continuation until an explicit controller reset.
    """

    def __init__(self, config, pan_index, size, emit=None):
        config.validate()
        self.config, self.pan_index, self.size = config, pan_index, size
        self.emit = emit or (lambda *args, **kwargs: None)
        self.reset()

    def reset(self):
        self.mode = "act"
        self.fault = None
        self.history = deque()
        self.last_act = None
        self.held = None
        self.armed = True
        self.rearm_anchor = None
        self.next_prediction = -math.inf

    def _vector(self, values):
        result = [float(value) for value in values]
        if len(result) != self.size or any(not math.isfinite(value) for value in result):
            raise ValueError("Alignment requires finite measured positions and targets for every actuator")
        return result

    def _fault(self, message):
        self.fault = message
        self.mode = "fault"
        self.emit("alignment_fault", reason=message)
        return None

    def _resume(self, measured, act, reset):
        anchor = (tuple(measured), tuple(self.held))
        reset()  # clear queued ACT actions, temporal ensemble and processor state
        self.mode, self.armed = "act", False
        self.rearm_anchor = anchor
        self.history.clear()
        self.emit("alignment_complete")
        self.last_act = self._vector(act())  # infer ACT NOW from this tick's observation
        return self.last_act.copy()

    def _correct(self, detection, measured, now, act, reset):
        if detection is None:
            if now - self.last_seen >= self.config.lost_seconds:
                return self._fault("Object lost during alignment")
            return self.held.copy()
        x, probability = map(float, detection)
        if not (math.isfinite(x) and math.isfinite(probability) and 0 <= x <= 1 and 0 <= probability <= 1):
            return self._fault("Invalid object prediction")
        if probability < self.config.confidence:
            return self._correct(None, measured, now, act, reset)
        self.last_seen = now
        error = (x - .5) * self.config.pixel_width
        if abs(error) <= self.config.tolerance_px + 1e-6:
            self.emit("alignment_centered", error_px=error, probability=probability)
            return self._resume(measured, act, reset)
        step_limit = min(self.config.max_step, self.config.max_speed/self.config.hz)
        step = max(-step_limit, min(step_limit, -self.config.image_sign * self.config.kp * error))
        target = measured[self.pan_index] + step
        if abs(target - self.initial_pan) > self.config.max_offset:
            return self._fault("Alignment exceeded maximum pan offset")
        self.held[self.pan_index] = target
        self.emit("alignment_correction", error_px=error, probability=probability,
                  pan_target=target, pan_step=step)
        return self.held.copy()

    def step(self, measured, act, predict, reset, now=None):
        now = time.monotonic() if now is None else now
        measured = self._vector(measured)
        if self.fault:
            return None
        if self.mode == "align":
            if now - self.started >= self.config.max_seconds:
                return self._fault("Alignment timed out")
            if abs(measured[self.pan_index] - self.initial_pan) > self.config.max_offset:
                return self._fault("Measured pan exceeded maximum alignment offset")
            if now < self.next_prediction:
                return self.held.copy()
            self.next_prediction = now + 1/self.config.hz
            return self._correct(predict(), measured, now, act, reset)
        if self.last_act is not None:
            if not self.armed and self.rearm_anchor is not None:
                measured_change = max(abs(a-b) for a, b in zip(measured, self.rearm_anchor[0]))
                command_change = max(abs(a-b) for a, b in zip(self.last_act, self.rearm_anchor[1]))
                if max(measured_change, command_change) > self.config.rearm_delta:
                    self.armed = True
                    self.history.clear()
            self.history.append((now, tuple(measured), tuple(self.last_act)))
            while len(self.history) > 1 and self.history[1][0] <= now-self.config.stop_seconds:
                self.history.popleft()
            stopped = self.armed and now-self.history[0][0] >= self.config.stop_seconds
            if stopped:
                for part in (1, 2):
                    if any(max(row[part][i] for row in self.history)-min(row[part][i] for row in self.history)
                           > self.config.stop_epsilon for i in range(self.size)):
                        stopped = False
                        break
            if stopped and now >= self.next_prediction:
                self.next_prediction = now + 1/self.config.hz
                detection = predict()
                if detection is not None:
                    x, probability = map(float, detection)
                    if not (math.isfinite(x) and math.isfinite(probability) and 0 <= x <= 1 and 0 <= probability <= 1):
                        return self._fault("Invalid object prediction")
                    if probability >= self.config.confidence:
                        self.held = self.last_act.copy()
                        self.initial_pan = measured[self.pan_index]
                        self.held[self.pan_index] = self.initial_pan
                        self.started = self.last_seen = now
                        self.mode = "align"
                        reset()  # discard the stale ACT continuation immediately
                        self.emit("alignment_start", pan=self.initial_pan)
                        return self._correct(detection, measured, now, act, reset)
        self.last_act = self._vector(act())
        return self.last_act.copy()


class PanGuardController(StopAlignmentController):
    """Add a small, nonaccumulating visual adjustment to each fresh ACT pan.

    Without a confident off-center detection actions pass through. Otherwise,
    only the visual adjustment is held between detector updates; the ACT pan
    trajectory keeps advancing. Bounds apply to deviation from ACT, not the
    robot's travel. Invalid output still faults. ACT queues/processors are never
    reset here.
    """

    def reset(self):
        super().reset()
        self.pan_adjustment = 0.

    def _release_guard(self):
        if self.mode == "guard":
            self.emit("pan_guard_released", reason="Object missing or below confidence threshold")
        self.mode = "act"
        self.pan_adjustment = 0.

    def _fault(self, message):
        self.fault = message
        self.mode = "fault"
        self.emit("pan_guard_fault", reason=message)
        return None

    def step(self, measured, act, predict, reset, now=None):
        now = time.monotonic() if now is None else now
        measured = self._vector(measured)
        if self.fault:
            return None
        correction = None
        if now >= self.next_prediction:
            self.next_prediction = now + 1/self.config.hz
            detection = predict()
            if detection is None:
                self._release_guard()
            if detection is not None:
                x, probability = map(float, detection)
                if not (math.isfinite(x) and math.isfinite(probability) and 0 <= x <= 1 and 0 <= probability <= 1):
                    return self._fault("Invalid object prediction")
                if probability >= self.config.confidence:
                    if self.mode != "guard":
                        self.mode = "guard"
                        self.emit("pan_guard_start", pan=measured[self.pan_index])
                    error = (x - .5) * self.config.pixel_width
                    limit = min(self.config.max_step, self.config.max_speed/self.config.hz, self.config.max_offset)
                    self.pan_adjustment = 0. if abs(error) <= self.config.tolerance_px + 1e-6 else max(
                        -limit, min(limit, -self.config.image_sign * self.config.kp * error))
                    correction = {"error_px": error, "probability": probability}
                else:
                    self._release_guard()
        action = self._vector(act())
        policy_pan = action[self.pan_index]
        action[self.pan_index] += self.pan_adjustment
        if not math.isfinite(action[self.pan_index]):
            return self._fault("Non-finite adjusted pan target")
        if correction is not None:
            self.emit("pan_guard_correction", **correction, policy_pan=policy_pan,
                      pan_adjustment=self.pan_adjustment, pan_target=action[self.pan_index])
        return action


def make_alignment_engine(config, **kwargs):
    """Keep project behavior scoped to the ACT Multi synchronous engine."""
    import torch
    from lerobot.inference.sync import SyncInferenceEngine
    from lerobot.policies import prepare_observation_for_inference

    policy = kwargs["policy"]
    robot = kwargs["robot_wrapper"]
    keys = kwargs["ordered_action_keys"]
    config.validate(float(kwargs["fps"]))
    if policy.name != "act_multi" or getattr(policy, "_object_box_head", None) is None:
        raise ValueError("Alignment requires ACT Multi with OBJECT_HEAD_PATH loaded")
    if policy._object_box_head.camera != "observation.images.right_wrist":
        raise ValueError("Visual control requires a right-wrist object head")
    if kwargs.get("use_torch_compile"):
        raise ValueError("Visual control requires eager synchronous inference; disable torch_compile")
    if PAN_KEY not in keys or any(not key.endswith(".pos") for key in keys):
        raise ValueError("Alignment requires position actions including right_shoulder_pan.pos")
    names = kwargs["dataset_features"]["observation.state"]["names"]
    if set(names) != set(keys) or len(names) != len(keys):
        raise ValueError("Alignment needs one named measured position per action joint")
    if not robot.supports_position_hold:
        raise ValueError("Robot does not support retaining position targets")
    robot.configure_position_hold()

    class AligningACTMultiEngine(SyncInferenceEngine):
        def __init__(self):
            super().__init__(policy, kwargs["preprocessor"], kwargs["postprocessor"],
                             kwargs["dataset_features"], keys, kwargs["task"], kwargs["device"], robot.robot_type)
            controller = PanGuardController if config.mode == "pan_guard" else StopAlignmentController
            self.controller = controller(config, keys.index(PAN_KEY), len(keys), self._emit_alignment)
            self._alignment_task_version = self.task_version
            self._state_order = [names.index(key) for key in keys]
            self._alignment_object()  # validate task/head mapping before autonomous motion

        def _emit_alignment(self, event, **fields):
            logger.info("%s %s", event, fields)
            from commands import mixed_rollout
            if mixed_rollout._action_trace is not None:
                mixed_rollout._action_trace.write(event, **fields)

        def _alignment_object(self):
            if self.task:
                if self.task not in policy.config.task_names:
                    raise ValueError("Alignment needs an exact saved ACT task name")
                task_index = policy.config.task_indices[policy.config.task_names.index(self.task)]
            else:
                task_index = policy.config.default_task_index
            try:
                return policy._object_task_mapping[task_index]
            except KeyError as exc:
                raise ValueError("No object-head mapping for this ACT task") from exc

        def _predict_object(self, frame):
            camera = policy._object_box_head.camera
            # ACT Multi uses identity visual normalization; its DINO wrapper owns
            # resizing/normalization. No state processor or other cameras needed.
            observation = prepare_observation_for_inference({camera: frame[camera]}, self._device)
            with torch.inference_mode():
                result = policy.predict_object(observation, object_name=self._alignment_object())
            box = result["bbox_xywh"]
            score = result["presence_probability"]
            if box.shape != (1, 4) or score.shape != (1,) or not torch.isfinite(box).all() or not torch.isfinite(score).all():
                raise ValueError("Invalid object-head output during alignment")
            return float(box[0, 0]), float(score[0])

        def _reset_act(self):
            SyncInferenceEngine.reset(self)

        def reset(self):
            super().reset()
            self.controller.reset()
            self._alignment_task_version = self.task_version

        def pause(self):
            if not self.controller.fault:
                self.controller.reset()
                self._reset_act()
            super().pause()

        def get_action(self, frame):
            if frame is None:
                return None
            if self.task_version != self._alignment_task_version:
                self.reset()
            measured = torch.as_tensor(frame["observation.state"]).reshape(-1).tolist()
            measured = [measured[i] for i in self._state_order]
            def act():
                return SyncInferenceEngine.get_action(self, frame).tolist()
            try:
                target = self.controller.step(measured, act, lambda: self._predict_object(frame), self._reset_act)
            except Exception as exc:
                self.controller._fault(f"Alignment/inference error: {exc}")
                raise
            return None if target is None else torch.tensor(target, dtype=torch.float32)

        def dispatch_allowed(self):
            return not self.controller.fault and super().dispatch_allowed()

        @property
        def failed(self):
            return self.controller.fault is not None

        @property
        def failure_traceback(self):
            return self.controller.fault

    return AligningACTMultiEngine()


@contextmanager
def alignment_inference(config):
    if config is None:
        yield
        return
    import lerobot.rollout.context as context
    original = context.create_inference_engine
    def create(inference_config, **kwargs):
        if inference_config.type != "sync":
            raise ValueError("Visual control supports only synchronous inference")
        return make_alignment_engine(config, **kwargs)
    context.create_inference_engine = create
    try:
        yield
    finally:
        context.create_inference_engine = original
