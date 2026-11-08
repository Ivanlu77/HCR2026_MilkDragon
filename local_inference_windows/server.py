"""ROS 2 subscriber/publisher. Start with ``python -m local_inference_windows.server``.

Real-time chunking (default) across two machines without clock sync:

* The Jetson bridge stamps every observation with its own ROS time and also
  publishes ``/so101/policy_cursor`` (``TimeReference``): ``header.stamp`` is the
  observation stamp, ``time_ref`` the stamp of the chunk it was playing then.
* Each chunk published here is stamped with a Jetson observation time T, so
  point i is due at T + i/control_hz on the Jetson clock.
* For the next inference, the actions the arm executes while the model runs are
  the active chunk's points from the observation time onward. Their model-space
  values are hard-inpainted as the trained-RTC prefix, so the new chunk starts
  exactly where the old one is when it arrives.
"""

import argparse
import io
import logging
import math
import threading
import time
from collections import OrderedDict

import numpy as np
from PIL import Image
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState, TimeReference
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .policy import Pi05Policy
from .protocol import (
    JOINT_NAMES, LEGACY_FRAME_ID, MAX_TRAJECTORY_POINTS, NS_PER_S, estimate_delay,
    ordered_positions, prefix_offset, rtc_frame_id, split_stamp, timed_action_chunk,
)

POLL_S = 0.005
HISTORY = 8


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * NS_PER_S + stamp.nanosec


def time_ns(stamp):
    return stamp.sec * NS_PER_S + stamp.nanosec


def decode_rgb(message):
    with Image.open(io.BytesIO(message.data)) as image:
        return np.asarray(image.convert("RGB")).copy()


class RtcPlanner:
    """Choose the prefix of the next chunk from the chunk the robot is playing.

    Pure bookkeeping (no ROS/model) so it can be unit tested.
    """

    def __init__(self, control_hz, max_delay, transport_margin_s, confirm_timeout_s):
        self.control_hz = control_hz
        self.max_delay = max_delay
        self.transport_margin = transport_margin_s
        self.confirm_timeout = confirm_timeout_s
        self.history = OrderedDict()   # chunk stamp ns -> model-space actions [T, A]
        self.last_sent = 0
        self.last_sent_at = None
        self.turnaround = None         # EWMA seconds, state receipt -> publish

    def waiting_for_confirmation(self, active_ns, now):
        """True while our last chunk may still be in flight to the robot."""
        return (self.last_sent and active_ns != self.last_sent and self.last_sent_at is not None
                and now - self.last_sent_at < self.confirm_timeout)

    def latency(self):
        return None if self.turnaround is None else self.turnaround + self.transport_margin

    def plan(self, observation_ns, active_ns):
        """Return (anchor_ns, delay, source_ns, prefix) for the next inference."""
        previous = self.history.get(active_ns) if active_ns else None
        if previous is None:
            return observation_ns, 0, 0, None
        offset = prefix_offset(observation_ns, active_ns, self.control_hz)
        if offset < 0 or offset >= len(previous):
            return observation_ns, 0, 0, None
        leftover = previous[offset:]
        delay = estimate_delay(self.latency(), self.control_hz, self.max_delay, len(leftover))
        if len(leftover) < delay:  # zero would decode to the dataset mean, not a hold
            leftover = torch.cat([leftover, leftover[-1:].expand(delay - len(leftover), -1)])
        # Align the new chunk to the old chunk's 30 Hz grid so the prefix
        # replays exactly the same targets at the same Jetson times.
        anchor = active_ns + round(offset * NS_PER_S / self.control_hz)
        return anchor, delay, active_ns, leftover

    def record(self, anchor_ns, model_actions, turnaround_s, now):
        self.history[anchor_ns] = model_actions
        while len(self.history) > HISTORY:
            self.history.popitem(last=False)
        self.last_sent, self.last_sent_at = anchor_ns, now
        self.turnaround = turnaround_s if self.turnaround is None else 0.7 * self.turnaround + 0.3 * turnaround_s


class InferenceServer(Node):
    def __init__(self, policy, task: str, infer_hz: float, control_hz: float,
                 chunk_steps: int, max_age_ms: float, max_result_age_ms: float, max_skew_ms: float,
                 rtc: bool = True, transport_margin_ms: float = 60.0, confirm_timeout_ms: float = 250.0,
                 initial_turnaround_s: float | None = None):
        super().__init__("so101_windows_inference")
        self.policy = policy
        self.task = task
        self.period = 1.0 / infer_hz
        self.control_hz = control_hz
        self.chunk_steps = chunk_steps
        self.max_age = max_age_ms / 1000.0
        self.max_result_age = max_result_age_ms / 1000.0
        self.max_skew_ns = int(max_skew_ms * 1_000_000)
        self.rtc = rtc
        self.planner = RtcPlanner(control_hz, getattr(policy, "max_delay", 0),
                                  transport_margin_ms / 1000.0, confirm_timeout_ms / 1000.0)
        self.planner.turnaround = initial_turnaround_s
        self.lock = threading.Lock()
        self.latest = {}
        self.cursors = OrderedDict()
        self.last_cursor_at = None
        self.last_good = 0.0
        self.last_state_stamp = 0
        self.stopped = threading.Event()
        self.create_subscription(CompressedImage, "/so101/head/image/compressed", lambda m: self.save("head", m), qos_profile_sensor_data)
        self.create_subscription(CompressedImage, "/so101/wrist/image/compressed", lambda m: self.save("wrist", m), qos_profile_sensor_data)
        self.create_subscription(JointState, "/so101/joint_states", lambda m: self.save("state", m), qos_profile_sensor_data)
        if rtc:
            self.create_subscription(TimeReference, "/so101/policy_cursor", self.save_cursor, qos_profile_sensor_data)
        self.publisher = self.create_publisher(JointTrajectory, "/so101/policy_trajectory", 1)
        self.worker = threading.Thread(target=self.run_loop, daemon=True)
        self.worker.start()

    def save(self, key, message):
        with self.lock:
            self.latest[key] = (message, time.monotonic())

    def save_cursor(self, message):
        with self.lock:
            self.cursors[stamp_ns(message)] = time_ns(message.time_ref)
            self.last_cursor_at = time.monotonic()
            while len(self.cursors) > 30:
                self.cursors.popitem(last=False)

    def snapshot(self):
        with self.lock:
            sample = dict(self.latest)
            cursors = dict(self.cursors)
        if set(sample) != {"head", "wrist", "state"}:
            return None
        if any(time.monotonic() - received > self.max_age for _, received in sample.values()):
            return None
        messages = {key: item[0] for key, item in sample.items()}
        stamps = [stamp_ns(message) for message in messages.values()]
        if min(stamps) <= 0 or max(stamps) - min(stamps) > self.max_skew_ns:
            return None
        active = None
        if self.rtc:
            active = cursors.get(stamp_ns(messages["state"]))
            if active is None:  # cursor for this exact observation not here yet
                if self.last_cursor_at is None or time.monotonic() - self.last_cursor_at > 2.0:
                    self.get_logger().warning(
                        "Observations arrive but /so101/policy_cursor does not; update the Jetson "
                        "so101_bridge for RTC or run with --no-rtc", throttle_duration_sec=5.0)
                return None
        return messages, min(received for _, received in sample.values()), sample["state"][1], active

    def run_loop(self):
        next_start = time.monotonic()
        while not self.stopped.is_set() and rclpy.ok():
            if time.monotonic() < next_start:
                self.stopped.wait(next_start - time.monotonic())
                continue
            snapshot = self.snapshot()
            now = time.monotonic()
            if snapshot is None:
                if self.last_good and now - self.last_good > self.max_age:
                    self.policy.reset()
                    self.last_good = 0.0
                self.stopped.wait(POLL_S)
                continue
            sample, oldest_received, state_received, active = snapshot
            state_stamp = stamp_ns(sample["state"])
            if state_stamp == self.last_state_stamp or (
                    self.rtc and self.planner.waiting_for_confirmation(active, now)):
                self.stopped.wait(POLL_S)
                continue
            start = now
            try:
                self.infer_and_publish(sample, oldest_received, state_received, state_stamp, active)
            except Exception:
                self.get_logger().error("Inference failed; no action published")
                logging.exception("Inference traceback")
            # Also mark a failed observation as used so it is not retried.
            self.last_state_stamp = state_stamp
            next_start = start + self.period

    def infer_and_publish(self, sample, oldest_received, state_received, state_stamp, active):
        positions = ordered_positions(sample["state"].name, sample["state"].position)
        head, wrist = decode_rgb(sample["head"]), decode_rgb(sample["wrist"])
        if self.rtc:
            anchor, delay, source, prefix = self.planner.plan(state_stamp, active)
            model_actions, actions = self.policy.predict_rtc_chunk(
                head, wrist, positions, self.task, self.chunk_steps, prefix=prefix, delay=delay)
            frame_id = rtc_frame_id(delay, source)
        else:
            anchor, delay = 0, 0
            actions = self.policy.predict_chunk(head, wrist, positions, self.task, self.chunk_steps)
            frame_id = LEGACY_FRAME_ID
        finished = time.monotonic()
        if finished - oldest_received > self.max_result_age:
            self.get_logger().warning(
                f"Discarded inference from stale observations ({finished - oldest_received:.3f}s old)")
            return
        trajectory = JointTrajectory()
        trajectory.header.frame_id = frame_id
        # Legacy: zero stamp, playback begins on reception at the robot.
        # RTC: Jetson observation time the points are aligned to.
        trajectory.header.stamp.sec, trajectory.header.stamp.nanosec = split_stamp(anchor)
        trajectory.joint_names = list(JOINT_NAMES)
        for action, offset_ns in timed_action_chunk(actions, self.control_hz):
            point = JointTrajectoryPoint()
            point.positions = action
            point.time_from_start.sec = offset_ns // NS_PER_S
            point.time_from_start.nanosec = offset_ns % NS_PER_S
            trajectory.points.append(point)
        self.publisher.publish(trajectory)
        published = time.monotonic()
        self.last_good = published
        if self.rtc:
            self.planner.record(anchor, model_actions, published - state_received, published)
            self.get_logger().info(
                f"RTC chunk: delay={delay} source={'fresh' if not source else 'continued'} "
                f"turnaround={published - state_received:.3f}s", throttle_duration_sec=2.0)

    def destroy_node(self):
        self.stopped.set()
        self.worker.join(timeout=2)
        return super().destroy_node()


def warm_up(policy, task, chunk_steps, rtc, runs=3):
    """Compile CUDA kernels and measure steady-state inference time."""
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    state = [0.0] * len(JOINT_NAMES)
    durations, previous = [], None
    for index in range(runs):
        start = time.perf_counter()
        if rtc:
            delay = 0 if previous is None else policy.max_delay
            previous, _ = policy.predict_rtc_chunk(
                image, image, state, task, chunk_steps, prefix=previous, delay=delay)
        else:
            policy.predict_chunk(image, image, state, task, chunk_steps)
        durations.append(time.perf_counter() - start)
    policy.reset()
    steady = min(durations[1:]) if len(durations) > 1 else durations[0]
    logging.info("Warm-up inference times: %s s", ", ".join(f"{d:.3f}" for d in durations))
    return steady


def main():
    parser = argparse.ArgumentParser(description="SO-101 ROS 2 inference on Windows")
    parser.add_argument("--checkpoint", required=True, help="local fine-tuned pi05 checkpoint directory")
    parser.add_argument("--dataset-root", default=None,
                        help="optional fine-tuning dataset directory with meta/info.json for an extra feature check")
    parser.add_argument("--task", required=True, help="same task description used for fine-tuning")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--no-rtc", dest="rtc", action="store_false",
                        help="legacy unconditioned chunks played from reception (no /so101/policy_cursor)")
    parser.add_argument("--infer-hz", type=float, default=3.0,
                        help="maximum chunk rate; with RTC each chunk then executes ~10 steps before the next")
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--chunk-steps", type=int, default=None,
                        help="points published per chunk (default: 15 legacy, checkpoint chunk_size with RTC)")
    parser.add_argument("--max-age-ms", type=float, default=250.0)
    parser.add_argument("--max-result-age-ms", type=float, default=500.0)
    parser.add_argument("--max-skew-ms", type=float, default=100.0)
    parser.add_argument("--transport-margin-ms", type=float, default=60.0,
                        help="added to the measured turnaround to cover Jetson<->Windows transport when sizing the RTC prefix")
    parser.add_argument("--confirm-timeout-ms", type=float, default=250.0,
                        help="wait this long for the robot to report our last chunk before treating it as rejected")
    args = parser.parse_args()
    if min(args.infer_hz, args.control_hz, args.max_age_ms, args.max_result_age_ms,
           args.max_skew_ms, args.confirm_timeout_ms) <= 0 or args.transport_margin_ms < 0:
        parser.error("rates and time limits must be positive")
    if args.chunk_steps is not None and args.chunk_steps <= 1:
        parser.error("chunk steps must be at least 2")
    if not args.task.strip():
        parser.error("task description must not be empty")
    logging.basicConfig(level=logging.INFO)
    policy = Pi05Policy(args.checkpoint, args.dataset_root, args.device, rtc=args.rtc)
    chunk_size = policy.chunk_size
    if args.chunk_steps is None:
        args.chunk_steps = min(chunk_size, MAX_TRAJECTORY_POINTS) if args.rtc else 15
    if args.chunk_steps > chunk_size or args.chunk_steps > MAX_TRAJECTORY_POINTS:
        parser.error(f"chunk-steps exceeds checkpoint chunk_size={chunk_size} or {MAX_TRAJECTORY_POINTS}")
    if args.rtc and args.chunk_steps <= policy.max_delay:
        parser.error(f"RTC chunk-steps must exceed rtc_training_max_delay={policy.max_delay}")
    inference_s = warm_up(policy, args.task, args.chunk_steps, args.rtc)
    if args.rtc and math.ceil((inference_s + args.transport_margin_ms / 1000) * args.control_hz) > policy.max_delay:
        logging.warning("Inference %.3fs is longer than the trained RTC delay of %d steps; chunks will be rejected",
                        inference_s, policy.max_delay)
    rclpy.init()
    node = InferenceServer(policy, args.task, args.infer_hz, args.control_hz,
                           args.chunk_steps, args.max_age_ms, args.max_result_age_ms, args.max_skew_ms,
                           rtc=args.rtc, transport_margin_ms=args.transport_margin_ms,
                           confirm_timeout_ms=args.confirm_timeout_ms, initial_turnaround_s=inference_s)
    node.get_logger().info(
        f"Ready: {'trained RTC, max delay %d' % policy.max_delay if args.rtc else 'legacy chunks'}, "
        f"{args.chunk_steps} points at {args.control_hz} Hz")
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
