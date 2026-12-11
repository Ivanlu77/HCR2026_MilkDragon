"""Align and blend local asynchronous position chunks at the control cursor."""

from copy import deepcopy
from dataclasses import replace
import time


def configure_chunk_blending(engine, robot, *, steps=6, weight=0.5, chunk_steps=20):
    """Blend overlapping position targets (ACT defaults to 20-step chunks).

    LeRobot's local RTC worker makes its request on a background thread. Its
    default chunk mode appends predictions. Capture the queue cursor on the
    control thread with each observation so the worker can replace the future
    at that exact cursor and blend only actions still waiting to execute.
    """
    runtime = engine._runtime
    features = tuple(robot.action_features)
    if (not features or any(not name.endswith('.pos') for name in features)
            or len(features) != engine._canonical_action_dim
            or engine._policy_spec.execution_steps != chunk_steps):
        raise ValueError(f'Chunk blending requires {chunk_steps} position actions per chunk')
    if not 0 < steps <= chunk_steps or not 0 < weight <= 1:
        raise ValueError('Invalid position blend window or weight')

    runtime.chunk_merge = 'aligned'
    runtime.blend_steps = steps
    runtime.blend_weight = weight
    runtime.blend_indices = tuple(range(len(features)))
    original_begin = runtime.begin

    def begin_at_capture(observation):
        # Called under engine._obs_lock by the LeRobot inference thread.
        anchor = engine._obs_holder.get('act_anchor')
        if (anchor is None
                or observation.capture_time != engine._obs_holder.get('capture_time')):
            return None
        return original_begin(replace(
            observation, action_cursor=anchor[0],
            execution_generation=anchor[1]))

    def notify_observation(obs):
        captured_at = getattr(robot, 'observation_time', None)
        if captured_at is None:
            captured_at = time.monotonic()
        owned = deepcopy(obs)
        with engine._obs_lock:
            with runtime.lock:
                anchor = (runtime.queue.snapshot().cursor, runtime.generation)
            engine._obs_holder['obs'] = owned
            engine._obs_holder['capture_time'] = captured_at
            engine._obs_holder['act_anchor'] = anchor

    runtime.begin = begin_at_capture
    engine.notify_observation = notify_observation
