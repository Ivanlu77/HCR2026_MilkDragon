#!/usr/bin/env python3
"""Publish or receive a small ROS 2 message to check DDS connectivity."""

import argparse
from datetime import datetime, timezone
import socket

import rclpy
from rclpy.node import Node

from std_msgs.msg import String


class LinkTest(Node):
    """Send numbered strings or display strings received on one topic."""

    def __init__(self, mode, topic, label, interval, count):
        """Set up the requested end of the link test."""
        super().__init__('arm_link_test')
        self.done = False
        self.sequence = 0
        self.count = count
        self.label = label
        if mode == 'publish':
            self.publisher = self.create_publisher(String, topic, 10)
            self.timer = self.create_timer(interval, self.publish_once)
            self.get_logger().info(f'Publishing on {topic}')
        else:
            self.subscription = self.create_subscription(
                String, topic, self.receive, 10)
            self.get_logger().info(
                f'Listening on {topic}; press Ctrl+C to stop')

    def publish_once(self):
        """Send one message with a host label, sequence, and UTC time."""
        self.sequence += 1
        stamp = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
        message = String()
        message.data = (
            f'arm-link-test host={self.label} seq={self.sequence} '
            f'sent_utc={stamp}'
        )
        self.publisher.publish(message)
        self.get_logger().info(f'sent: {message.data}')
        if self.count and self.sequence >= self.count:
            self.timer.cancel()
            self.done = True

    def receive(self, message):
        """Display each received test message."""
        self.get_logger().info(f'received: {message.data}')


def main():
    """Run the publisher or listener until complete or interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('publish', 'listen'))
    parser.add_argument('--topic', default='/arm_station/link_test')
    parser.add_argument('--label', default=socket.gethostname())
    parser.add_argument('--interval', type=float, default=1.0,
                        help='seconds between messages in publish mode')
    parser.add_argument('--count', type=int, default=0,
                        help='messages to send; 0 means publish continuously')
    args = parser.parse_args()
    if not args.topic.startswith('/'):
        parser.error('--topic must be an absolute ROS 2 topic')
    if args.interval <= 0 or args.count < 0:
        parser.error('--interval must be positive and --count nonnegative')

    rclpy.init()
    node = LinkTest(args.mode, args.topic, args.label,
                    args.interval, args.count)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
