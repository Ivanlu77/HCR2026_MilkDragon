"""ROS 2 subscriber/publisher. Start with ``python -m local_inference_windows.server``."""

import argparse
import io
import logging
import threading
import time

import numpy as np
from PIL import Image
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .policy import Pi05Policy
from .protocol import JOINT_NAMES, ordered_positions, timed_action_chunk


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def decode_rgb(message):
    with Image.open(io.BytesIO(message.data)) as image:
        return np.asarray(image.convert("RGB")).copy()


class InferenceServer(Node):
    def __init__(self, policy, task: str, infer_hz: float, control_hz: float,
                 chunk_steps: int, max_age_ms: float, max_result_age_ms: float, max_skew_ms: float):
        super().__init__("so101_windows_inference")
        self.policy = policy
        self.task = task
        self.period = 1.0 / infer_hz
        self.control_hz = control_hz
        self.chunk_steps = chunk_steps
        self.max_age = max_age_ms / 1000.0
        self.max_result_age = max_result_age_ms / 1000.0
        self.max_skew_ns = int(max_skew_ms * 1_000_000)
        self.lock = threading.Lock()
        self.latest = {}
        self.last_good = 0.0
        self.last_state_stamp = 0
        self.stopped = threading.Event()
        self.create_subscription(CompressedImage, "/so101/head/image/compressed", lambda m: self.save("head", m), qos_profile_sensor_data)
        self.create_subscription(CompressedImage, "/so101/wrist/image/compressed", lambda m: self.save("wrist", m), qos_profile_sensor_data)
        self.create_subscription(JointState, "/so101/joint_states", lambda m: self.save("state", m), qos_profile_sensor_data)
        self.publisher = self.create_publisher(JointTrajectory, "/so101/policy_trajectory", 1)
        self.worker = threading.Thread(target=self.run_loop, daemon=True)
        self.worker.start()

    def save(self, key, message):
        with self.lock:
            self.latest[key] = (message, time.monotonic())

    def snapshot(self):
        with self.lock:
            sample = dict(self.latest)
        if set(sample) != {"head", "wrist", "state"}:
            return None
        if any(time.monotonic() - received > self.max_age for _, received in sample.values()):
            return None
        messages = {key: item[0] for key, item in sample.items()}
        stamps = [stamp_ns(message) for message in messages.values()]
        if min(stamps) <= 0 or max(stamps) - min(stamps) > self.max_skew_ns:
            return None
        return messages, min(received for _, received in sample.values())

    def run_loop(self):
        while not self.stopped.is_set() and rclpy.ok():
            start = time.monotonic()
            snapshot = self.snapshot()
            if snapshot is None:
                if self.last_good and start - self.last_good > self.max_age:
                    self.policy.reset()
                    self.last_good = 0.0
            else:
                try:
                    sample, oldest_received = snapshot
                    state_stamp = stamp_ns(sample["state"])
                    if state_stamp == self.last_state_stamp:
                        self.stopped.wait(max(0.0, self.period - (time.monotonic() - start)))
                        continue
                    positions = ordered_positions(sample["state"].name, sample["state"].position)
                    actions = self.policy.predict_chunk(
                        decode_rgb(sample["head"]), decode_rgb(sample["wrist"]),
                        positions, self.task, self.chunk_steps,
                    )
                    if time.monotonic() - oldest_received <= self.max_result_age:
                        trajectory = JointTrajectory()
                        trajectory.header.frame_id = "policy_action"
                        trajectory.joint_names = list(JOINT_NAMES)
                        for action, offset_ns in timed_action_chunk(actions, self.control_hz):
                            point = JointTrajectoryPoint()
                            point.positions = action
                            point.time_from_start.sec = offset_ns // 1_000_000_000
                            point.time_from_start.nanosec = offset_ns % 1_000_000_000
                            trajectory.points.append(point)
                        # A zero stamp means playback begins on reception at the robot.
                        self.publisher.publish(trajectory)
                        self.last_good = time.monotonic()
                        self.last_state_stamp = state_stamp
                    else:
                        self.get_logger().warning("Discarded inference from stale observations")
                except Exception:
                    self.get_logger().error("Inference failed; no action published")
                    logging.exception("Inference traceback")
            self.stopped.wait(max(0.0, self.period - (time.monotonic() - start)))

    def destroy_node(self):
        self.stopped.set()
        self.worker.join(timeout=2)
        return super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description="SO-101 ROS 2 inference on Windows")
    parser.add_argument("--checkpoint", required=True, help="local fine-tuned pi05 checkpoint directory")
    parser.add_argument("--dataset-root", required=True, help="local fine-tuning dataset directory containing meta/info.json")
    parser.add_argument("--task", required=True, help="same task description used for fine-tuning")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--infer-hz", type=float, default=3.0)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--chunk-steps", type=int, default=15)
    parser.add_argument("--max-age-ms", type=float, default=250.0)
    parser.add_argument("--max-result-age-ms", type=float, default=500.0)
    parser.add_argument("--max-skew-ms", type=float, default=100.0)
    args = parser.parse_args()
    if min(args.infer_hz, args.control_hz, args.chunk_steps,
           args.max_age_ms, args.max_result_age_ms, args.max_skew_ms) <= 0:
        parser.error("rates, chunk steps, and time limits must be positive")
    if not args.task.strip():
        parser.error("task description must not be empty")
    logging.basicConfig(level=logging.INFO)
    policy = Pi05Policy(args.checkpoint, args.dataset_root, args.device)
    if args.chunk_steps > policy.model.config.chunk_size:
        parser.error(f"chunk-steps exceeds checkpoint chunk_size={policy.model.config.chunk_size}")
    rclpy.init()
    node = InferenceServer(policy, args.task, args.infer_hz, args.control_hz,
                           args.chunk_steps, args.max_age_ms, args.max_result_age_ms, args.max_skew_ms)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
