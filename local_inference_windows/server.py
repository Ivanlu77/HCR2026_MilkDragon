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

from .policy import LeRobotPolicy
from .protocol import JOINT_NAMES, ordered_positions


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def decode_rgb(message):
    with Image.open(io.BytesIO(message.data)) as image:
        return np.asarray(image.convert("RGB")).copy()


class InferenceServer(Node):
    def __init__(self, policy, hz: float, max_age_ms: float, max_skew_ms: float):
        super().__init__("so101_windows_inference")
        self.policy = policy
        self.period = 1.0 / hz
        self.max_age = max_age_ms / 1000.0
        self.max_skew_ns = int(max_skew_ms * 1_000_000)
        self.lock = threading.Lock()
        self.latest = {}
        self.last_good = 0.0
        self.last_state_stamp = 0
        self.stopped = threading.Event()
        self.create_subscription(CompressedImage, "/so101/head/image/compressed", lambda m: self.save("head", m), qos_profile_sensor_data)
        self.create_subscription(CompressedImage, "/so101/wrist/image/compressed", lambda m: self.save("wrist", m), qos_profile_sensor_data)
        self.create_subscription(JointState, "/so101/joint_states", lambda m: self.save("state", m), qos_profile_sensor_data)
        self.publisher = self.create_publisher(JointState, "/so101/policy_action", 1)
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
        return messages

    def run_loop(self):
        while not self.stopped.is_set() and rclpy.ok():
            start = time.monotonic()
            sample = self.snapshot()
            if sample is None:
                if self.last_good and start - self.last_good > self.max_age:
                    self.policy.reset()
                    self.last_good = 0.0
            else:
                try:
                    state_stamp = stamp_ns(sample["state"])
                    if state_stamp == self.last_state_stamp:
                        self.stopped.wait(max(0.0, self.period - (time.monotonic() - start)))
                        continue
                    positions = ordered_positions(sample["state"].name, sample["state"].position)
                    action = self.policy.predict(
                        decode_rgb(sample["head"]), decode_rgb(sample["wrist"]), positions
                    )
                    if time.monotonic() - start <= self.max_age:
                        command = JointState()
                        command.header.stamp = self.get_clock().now().to_msg()
                        command.header.frame_id = "policy_action"
                        command.name = list(JOINT_NAMES)
                        command.position = action
                        self.publisher.publish(command)
                        self.last_good = time.monotonic()
                        self.last_state_stamp = state_stamp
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
    parser.add_argument("--checkpoint", required=True, help="local pretrained_model directory or Hub ID")
    parser.add_argument("--dataset", required=True, help="training dataset ID, with metadata available locally or on Hub")
    parser.add_argument("--dataset-root", help="local training dataset directory containing meta/")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--max-age-ms", type=float, default=250.0)
    parser.add_argument("--max-skew-ms", type=float, default=100.0)
    args = parser.parse_args()
    if min(args.hz, args.max_age_ms, args.max_skew_ms) <= 0:
        parser.error("hz and time limits must be positive")
    logging.basicConfig(level=logging.INFO)
    policy = LeRobotPolicy(args.checkpoint, args.dataset, args.device, args.dataset_root)
    rclpy.init()
    node = InferenceServer(policy, args.hz, args.max_age_ms, args.max_skew_ms)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
