"""End an ACT Multi run once its task is done, from a 5 Hz background check.

The decision is the act-infer branch's own (``act_multi_completion.py``
and ``act_multi_end_states.py``, commit b389ffd, copied unchanged): the
checkpoint's task-complete head must say done ``count`` times in a row
at ``threshold`` or more, then every measured joint must stay inside the
task's end-state range (from the training episodes' last frames, plus a
margin) for ``end_seconds``. Then the run ends as when its time is up:
the arms go back to the pose of the load. The run's duration stays the
upper limit.

There it runs on the control loop of a synchronous rollout. On the
Jetson one check takes about 63 ms, two ticks at 30 Hz, so here it runs
in its own thread at a fixed ``hz`` on the newest frame the control loop
used, and never holds up the arm commands. Actions still come
synchronously, a whole chunk (100 steps) per prediction.

The end-state ranges are looked up by task sentence, not index: the
bundled file was made from the 1205 checkpoint's dataset, and the 1206
checkpoint numbers the same four tasks differently.
"""

from __future__ import annotations

import logging
import math
import threading
import time

from commands.act_multi_completion import CompletionConfig, CompletionEndController
from commands.act_multi_end_states import DEFAULT_END_RANGES_PATH, EndStateRanges

logger = logging.getLogger(__name__)

FRAME_STALE_S = 0.5     # older than this: the control loop is not running


def end_target(ranges, task, names):
    """The end-state range of the task whose saved sentence is ``task``."""
    for index, target in ranges.targets.items():
        if target.task_name == task:
            return ranges.for_task(index, names, task)
    raise ValueError(f'No end-state range for the task {task!r}')


class DoneWatch:
    """
    Watch one ACT Multi engine's runs for a finished task.

    ``begin(task)`` at the start of a run, ``end()`` when it is over.
    ``stop_run()`` is called once, from this thread, when the task is
    done; ``report(**fields)`` gets every check (5 a second).
    """

    def __init__(self, policy, engine, action_keys, state_names, stop_run,
                 report=lambda **fields: None, config=None, ranges_path=None,
                 clock=time.monotonic, thread=True):
        if not getattr(policy.config, 'use_task_complete_head', False):
            raise ValueError('This ACT Multi checkpoint has no task-complete head')
        self.policy, self.engine = policy, engine
        self.keys = list(action_keys)
        names = list(state_names)
        if len(names) != len(self.keys) or set(names) != set(self.keys):
            raise ValueError('The done check needs one measured position per action joint')
        self.order = [names.index(key) for key in self.keys]
        self.config = config or CompletionConfig()
        self.config.validate()
        self.ranges = EndStateRanges(ranges_path or DEFAULT_END_RANGES_PATH)
        self.stop_run, self.report, self.clock = stop_run, report, clock
        self.lock = threading.Lock()
        self.frame, self.frame_at = None, 0.0
        self.controller = None           # a run's, between begin() and end()
        self.done = False
        self.problem = ''
        self.closed = threading.Event()
        # The control loop hands every observation frame to get_action.
        original = engine.get_action

        def get_action(frame):
            if frame is not None:
                with self.lock:
                    self.frame, self.frame_at = frame, self.clock()
            return original(frame)

        engine.get_action = get_action
        self.thread = None
        if thread:                       # tests drive check() themselves
            self.thread = threading.Thread(target=self._loop, name='act_multi_done', daemon=True)
            self.thread.start()

    # ---- a run --------------------------------------------------------

    def begin(self, task):
        """Watch a run of ``task`` (a saved sentence). Never raises."""
        with self.lock:
            self.frame, self.done, self.problem = None, False, ''
            try:
                target = end_target(self.ranges, task, self.keys)
                self.controller = CompletionEndController(self.config, self.keys, target, self._log)
            except ValueError as exc:
                # Without a range the run just lasts its duration.
                self.controller, self.problem = None, str(exc)
                logger.warning('No done check for this run: %s', exc)
                self.report(enabled=False, problem=self.problem)

    def end(self):
        with self.lock:
            self.controller = None

    def close(self):
        """Stop the thread, after the check it is in (a GPU call)."""
        self.end()
        self.closed.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    # ---- the check ----------------------------------------------------

    def _log(self, event, **fields):
        if event not in ('completion_prediction', 'completion_status'):
            logger.info('%s %s', event, fields)

    def _probability(self, frame):
        import torch
        from lerobot.policies import prepare_observation_for_inference

        images = {key: frame[key] for key in self.policy.config.image_features}
        observation = prepare_observation_for_inference(dict(images), self.engine._device)
        with torch.inference_mode():
            result = self.policy.predict_task_completion(observation)
        if result.shape != (1,) or not torch.isfinite(result).all():
            raise ValueError('Invalid task-completion head output')
        return float(result[0])

    def check(self):
        """One check on the newest frame; True when the task is done."""
        with self.lock:
            controller, frame, frame_at = self.controller, self.frame, self.frame_at
        if controller is None or self.done or frame is None:
            return self.done
        if self.clock() - frame_at > FRAME_STALE_S:
            return False
        state = [float(v) for v in frame['observation.state'].reshape(-1)]
        measured = [state[i] for i in self.order]
        # This loop is the pace: every wake predicts (the controller's own
        # pacing would skip a wake that comes a few microseconds early).
        controller.next_prediction = -math.inf
        finished = controller.step(measured, lambda: self._probability(frame), now=self.clock())
        lower, upper = controller.lower, controller.upper
        outside = [key.removesuffix('.pos') for key, value, lo, hi
                   in zip(self.keys, measured, lower, upper) if not lo - 1e-6 <= value <= hi + 1e-6]
        held = 0.0 if controller.near_since is None else self.clock() - controller.near_since
        self.report(enabled=True, probability=controller.last_probability,
                    hits=controller.consecutive, need=self.config.count,
                    confirmed=controller.confirmed, outside=outside,
                    held_s=round(min(held, self.config.end_seconds), 2),
                    need_s=self.config.end_seconds, done=finished)
        if finished:
            with self.lock:
                if self.controller is not controller:
                    return False        # the run ended meanwhile
                self.done = True
            logger.info('Task done: ending the run')
            self.stop_run()
        return finished

    def _loop(self):
        period = 1.0 / self.config.hz
        next_at = self.clock()
        while not self.closed.is_set():
            next_at += period
            try:
                self.check()
            except Exception as exc:    # noqa: BLE001 - the run goes on, by its duration
                logger.exception('Done check failed: the run lasts its duration')
                with self.lock:
                    self.controller, self.problem = None, f'{type(exc).__name__}: {exc}'
                self.report(enabled=False, problem=self.problem)
            delay = next_at - self.clock()
            if delay < 0:                   # fell behind: no burst to catch up
                next_at, delay = self.clock(), 0.0
            self.closed.wait(delay)

