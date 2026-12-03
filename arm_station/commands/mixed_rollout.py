"""Run local dual SO101 policy inference with LeRobot rollout."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from commands import mixed_so  # noqa: F401
from commands.mixed_entrypoint import run_with_cleanup
import lerobot.rollout.context as rollout_context
import lerobot.scripts.lerobot_rollout as app

logger = logging.getLogger(__name__)
_action_trace = None
_policy_state_trace = None
_policy_state_index = 0
_previous_policy_state_sha256 = None


def _jsonable(value):
    """Copy common tensor/array values into JSON-safe Python values."""
    if hasattr(value, "detach"):
        return _jsonable(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


class _NormalizedStateClampStep:
    """Clip raw state to the checkpoint's normalized range before normalization."""

    def __init__(self, normalizer, *, limit: float, model_path: str,
                 pin_below_std: float | None = None):
        import torch

        stats = normalizer._tensor_stats.get("observation.state", {})
        mean = stats.get("mean")
        std = stats.get("std")
        if mean is None or std is None:
            raise ValueError(
                "State clipping requires observation.state mean/std in the checkpoint "
                f"preprocessor stats (model={model_path})"
            )
        self.mean = torch.as_tensor(mean).reshape(-1).detach().clone()
        self.std = torch.as_tensor(std).reshape(-1).detach().clone()
        stats_valid = (
            self.mean.shape == self.std.shape
            and torch.isfinite(self.mean).all()
            and torch.isfinite(self.std).all()
        )
        if not stats_valid:
            raise ValueError(f"Invalid observation.state mean/std in checkpoint preprocessor (model={model_path})")
        if (self.std < 0).any() or not math.isfinite(limit) or limit <= 0:
            raise ValueError("State clamp limit and checkpoint standard deviations must be valid")
        self.eps = float(normalizer.eps)
        self.limit = float(limit)
        # Joints that never moved in the training data (e.g. the idle arm of a
        # one-arm task) have a near-zero std: the model only ever saw them at
        # normalized 0, and any live offset would saturate to +-limit. Feed
        # those joints the training mean instead.
        if pin_below_std is not None and (not math.isfinite(pin_below_std) or pin_below_std < 0):
            raise ValueError("pin_below_std must be a finite non-negative value")
        self.pinned = (
            self.std < float(pin_below_std) if pin_below_std is not None
            else torch.zeros_like(self.std, dtype=torch.bool))

    def __call__(self, transition):
        import torch

        observation = transition.get("observation")
        if not observation or "observation.state" not in observation:
            return transition

        state = observation["observation.state"]
        state = torch.as_tensor(state)
        if not torch.isfinite(state).all():
            raise ValueError("Cannot normalize observation.state: raw robot state contains NaN or infinity")
        mean = self.mean.to(device=state.device, dtype=state.dtype)
        std = self.std.to(device=state.device, dtype=state.dtype)
        normalized = (state - mean) / (std + self.eps)
        clipped = normalized.clamp(min=-self.limit, max=self.limit)
        if self.pinned.any():
            clipped = torch.where(self.pinned.to(device=state.device), torch.zeros_like(clipped), clipped)
        # Return to raw joint units. The following saved normalizer step then maps
        # this clipped value back into [-limit, limit] for the model.
        clipped_raw = clipped * (std + self.eps) + mean

        new_transition = transition.copy()
        new_observation = dict(observation)
        new_observation["observation.state"] = clipped_raw
        new_transition["observation"] = new_observation
        return new_transition


def _enable_normalized_state_clamp(preprocessor, *, model_path: str, limit: float = 3.0,
                                   pin_below_std: float | None = None) -> None:
    """
    Clamp normalized state to a bounded range using this checkpoint's stats.

    With ``pin_below_std``, state joints whose training std is below it (in
    joint units) are fed the training mean.
    """
    if any(isinstance(step, _NormalizedStateClampStep) for step in preprocessor.steps):
        return

    normalizer_index = next(
        (i for i, step in enumerate(preprocessor.steps) if type(step).__name__ == "NormalizerProcessorStep"),
        None,
    )
    if normalizer_index is None:
        raise ValueError("State clipping requires the saved NormalizerProcessorStep")
    normalizer = preprocessor.steps[normalizer_index]
    clamp_step = _NormalizedStateClampStep(normalizer, limit=limit, model_path=model_path,
                                           pin_below_std=pin_below_std)
    preprocessor.steps.insert(normalizer_index, clamp_step)
    pinned = [int(i) for i in clamp_step.pinned.nonzero().reshape(-1)]
    logger.info(
        "Normalized observation.state clamp enabled: clipped to [%.1f, %.1f] "
        "using checkpoint stats from %s; pinned to the training mean: %s",
        -limit,
        limit,
        model_path,
        pinned,
    )
    if _action_trace is not None:
        _action_trace.write(
            "state_input_clamp",
            normalized_limit=limit,
            state_key="observation.state",
            stats_model_path=model_path,
            pinned_to_mean=pinned,
        )


class _ActionTrace:
    """Write rollout events from a background thread so control ticks do not hit disk."""

    _STOP = object()

    def __init__(self, path: Path, *, session_id: str | None = None):
        self.path = path
        self.session_id = session_id or uuid4().hex
        self._queue = queue.Queue(maxsize=8192)
        self._thread = threading.Thread(target=self._run, name=f"{path.stem}Writer", daemon=True)
        self._dropped = 0
        self._closed = False
        self._thread.start()

    def write(self, event: str, **fields) -> None:
        if self._closed:
            return
        record = {
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_s": time.monotonic(),
            "session_id": self.session_id,
            "event": event,
            **{key: _jsonable(value) for key, value in fields.items()},
        }
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self._dropped += 1

    def _run(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", buffering=1) as stream:
            while True:
                record = self._queue.get()
                if record is self._STOP:
                    self._queue.task_done()
                    break
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
                self._queue.task_done()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(self._STOP)
        self._thread.join(timeout=5.0)
        if self._dropped:
            logger.warning("Action trace dropped %d records because its queue filled", self._dropped)


def _find_nonfinite_values(value, prefix="action") -> list[str]:
    """Return paths of non-finite numeric values in a motor command."""
    if isinstance(value, dict):
        return [
            path
            for key, item in value.items()
            for path in _find_nonfinite_values(item, f"{prefix}.{key}")
        ]
    if isinstance(value, (list, tuple)):
        return [
            path
            for index, item in enumerate(value)
            for path in _find_nonfinite_values(item, f"{prefix}[{index}]")
        ]
    if hasattr(value, "detach"):
        import torch

        tensor = value.detach()
        return [prefix] if tensor.is_floating_point() and not torch.isfinite(tensor).all() else []
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return _find_nonfinite_values(value.tolist(), prefix)
    if isinstance(value, (int, float)) and not math.isfinite(float(value)):
        return [prefix]
    return []


def _trace_policy_chunks(policy) -> None:
    """Record the exact model state/images used for each predicted action chunk."""
    trace_console = os.environ.get("TRACE_POLICY_INPUT", "0").lower() in {"1", "true", "yes", "on"}
    if not trace_console and _action_trace is None:
        return

    # SmolVLA's normal rollout path calls select_action(), bypassing the chunk
    # method wrapped below. Record that exact state and the selected action too.
    original_select = getattr(policy, "select_action", None)
    if callable(original_select):
        def traced_select(batch, *args, **kwargs):
            state = batch.get("observation.state")
            state_values = (
                state.detach().float().reshape(-1).cpu().tolist()
                if hasattr(state, "detach")
                else _jsonable(state)
            )
            if _action_trace is not None:
                _action_trace.write("policy_select_input", state=state_values)
            action = original_select(batch, *args, **kwargs)
            action_values = (
                action.detach().float().cpu().tolist()
                if hasattr(action, "detach")
                else _jsonable(action)
            )
            if _action_trace is not None:
                _action_trace.write("policy_select_output", action=action_values)
            return action

        policy.select_action = traced_select

    original_predict = getattr(policy, "predict_action_chunk", None)
    if not callable(original_predict):
        return

    def traced_predict(batch, *args, **kwargs):
        global _policy_state_index, _previous_policy_state_sha256
        state = batch.get("observation.state")
        state_values = None
        if state is not None and hasattr(state, "detach"):
            state_values = state.detach().float().reshape(-1).cpu().tolist()

        inference_index = _policy_state_index
        input_time_utc = datetime.now(timezone.utc).isoformat()
        input_monotonic_s = time.monotonic()
        state_sha256 = None
        same_as_previous = None
        if _policy_state_trace is not None and state_values is not None:
            state_sha256 = hashlib.sha256(
                json.dumps(state_values, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            same_as_previous = (
                None
                if inference_index == 0
                else state_sha256 == _previous_policy_state_sha256
            )
            _policy_state_index += 1
            _previous_policy_state_sha256 = state_sha256

        image_hashes = {}
        for name, value in batch.items():
            if name.startswith("observation.images.") and hasattr(value, "detach"):
                payload = value.detach().contiguous().cpu().numpy().tobytes()
                image_hashes[name] = hashlib.sha256(payload).hexdigest()[:16]

        if trace_console:
            logger.info(
                "POLICY_CHUNK_INPUT t=%.6f state=%s image_sha256=%s",
                time.monotonic(),
                state_values,
                image_hashes,
            )
        if _action_trace is not None:
            _action_trace.write(
                "policy_input",
                state=state_values,
                image_sha256=image_hashes,
                task=batch.get("task"),
            )
        prediction_error = None
        try:
            actions = original_predict(batch, *args, **kwargs)
        except Exception as exc:
            prediction_error = f"{type(exc).__name__}: {exc}"
            if _policy_state_trace is not None and state_values is not None:
                _policy_state_trace.write(
                    "model_state_input",
                    inference_index=inference_index,
                    input_time_utc=input_time_utc,
                    input_monotonic_s=input_monotonic_s,
                    state=state_values,
                    state_sha256=state_sha256,
                    identical_to_previous=same_as_previous,
                    initial_action=None,
                    prediction_error=prediction_error,
                    initial_action_space="model_normalized",
                )
            raise

        initial_action = None
        if hasattr(actions, "detach") and actions.ndim >= 2:
            initial_action = actions.detach().float().reshape(-1, actions.shape[-1])[0].cpu().tolist()
            if trace_console:
                logger.info("POLICY_CHUNK_OUTPUT t=%.6f first_action=%s", time.monotonic(), initial_action)
            if _action_trace is not None:
                _action_trace.write("policy_chunk_output", first_action=initial_action)
        if _policy_state_trace is not None and state_values is not None:
            _policy_state_trace.write(
                "model_state_input",
                inference_index=inference_index,
                input_time_utc=input_time_utc,
                input_monotonic_s=input_monotonic_s,
                state=state_values,
                state_sha256=state_sha256,
                identical_to_previous=same_as_previous,
                initial_action=initial_action,
                initial_action_space="model_normalized",
            )
        return actions

    # Instance wrapper: receives the exact preprocessed batch used by the model.
    policy.predict_action_chunk = traced_predict



def _policy_type_from_argv(argv: list[str]) -> str | None:
    """Read the checkpoint policy type before LeRobot parses rollout options."""
    policy_path = None
    for index, arg in enumerate(argv[1:], start=1):
        if arg.startswith("--policy.path="):
            policy_path = arg.split("=", 1)[1]
        elif arg == "--policy.path" and index + 1 < len(argv):
            policy_path = argv[index + 1]
    if policy_path is None:
        return None
    config_path = Path(policy_path).expanduser() / "config.json"
    if not config_path.is_file():
        return None
    with config_path.open(encoding="utf-8") as stream:
        return json.load(stream).get("type")


def main() -> None:
    argv = list(sys.argv)
    policy_type = _policy_type_from_argv(argv)
    if policy_type == "smolvla":
        # SmolVLA uses LeRobot's native async RTC engine and model-side RTC processor.
        forced = {
            "--inference.type": "rtc",
            "--inference.rtc.enabled": "true",
        }
        for name, value in forced.items():
            existing = next((arg for arg in argv if arg.startswith(name + "=")), None)
            if existing is not None:
                argv.remove(existing)
            argv.append(f"{name}={value}")
    sys.argv = argv

    trace_path_value = os.environ.get("ACTION_TRACE_PATH")
    trace_path = Path(trace_path_value) if trace_path_value else Path(__file__).resolve().parent / "action_trace.jsonl"
    if not trace_path.is_absolute():
        trace_path = Path(__file__).resolve().parent / trace_path
    global _action_trace, _policy_state_trace, _policy_state_index, _previous_policy_state_sha256
    _action_trace = _ActionTrace(trace_path)
    _policy_state_trace = _ActionTrace(
        trace_path.with_name("policy_state_trace.jsonl"),
        session_id=_action_trace.session_id,
    )
    _policy_state_index = 0
    _previous_policy_state_sha256 = None
    _action_trace.write("rollout_start", argv=argv[1:], policy_type=policy_type, trace_path=str(trace_path))

    original_loader = rollout_context._load_pretrained_policy
    original_create_engine = rollout_context.create_inference_engine

    def load_policy(policy_config):
        policy = original_loader(policy_config)
        _trace_policy_chunks(policy)
        return policy

    def create_engine_with_state_clamp(*args, **kwargs):
        policy = kwargs.get("policy")
        preprocessor = kwargs.get("preprocessor")
        policy_config = getattr(policy, "config", None)
        if (
            policy_config is not None
            and getattr(policy_config, "type", None) in {"act", "smolvla"}
            and preprocessor is not None
        ):
            _enable_normalized_state_clamp(
                preprocessor,
                model_path=str(getattr(policy_config, "pretrained_path", "<unknown>")),
                limit=3.0,
            )
        engine = original_create_engine(*args, **kwargs)
        robot_wrapper = kwargs.get("robot_wrapper")
        if robot_wrapper is not None and _action_trace is not None:
            original_send_action = robot_wrapper.send_action

            def traced_send_action(action):
                invalid = _find_nonfinite_values(action)
                if invalid:
                    _action_trace.write("rejected_nonfinite_robot_command", action=action, invalid_fields=invalid)
                    if robot_wrapper.supports_hold:
                        robot_wrapper.hold()
                    raise ValueError(
                        "Refusing to send non-finite policy action to the robot; "
                        f"invalid fields: {', '.join(invalid)}."
                    )
                _action_trace.write("robot_command", action=action)
                return original_send_action(action)

            robot_wrapper.send_action = traced_send_action
            _action_trace.write(
                "inference_engine",
                engine_type=type(engine).__name__,
                policy_type=getattr(getattr(engine, "_policy", None), "name", None),
                inference_mode="rtc" if policy_type == "smolvla" else "sync",
                model_rtc_enabled=policy_type == "smolvla",
                fps=float(kwargs["fps"]),
            )
        return engine

    rollout_context._load_pretrained_policy = load_policy
    rollout_context.create_inference_engine = create_engine_with_state_clamp
    try:
        run_with_cleanup(app, factories=rollout_context)
    finally:
        rollout_context._load_pretrained_policy = original_loader
        rollout_context.create_inference_engine = original_create_engine
        if _action_trace is not None:
            _action_trace.write("rollout_end")
        if _policy_state_trace is not None:
            _policy_state_trace.close()
            _policy_state_trace = None
        if _action_trace is not None:
            _action_trace.close()
            _action_trace = None

if __name__ == "__main__":
    main()
