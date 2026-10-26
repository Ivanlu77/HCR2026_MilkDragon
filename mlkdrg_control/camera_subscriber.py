
#!/usr/bin/env python3

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class CameraSubscriber(Node):
    def __init__(self):
        super().__init__('camera_subscriber')

        self.declare_parameter(
            'input_topic', '/oak/rgb/image_raw'
        )
        self.declare_parameter(
            'output_topic', '/mlkdrg_control/camera/image'
        )

        input_topic = self.get_parameter(
            'input_topic'
        ).value
        output_topic = self.get_parameter(
            'output_topic'
        ).value

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            input_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        self.publisher = self.create_publisher(
            Image,
            output_topic,
            10
        )

        self.get_logger().info(
            f'Subscribing to {input_topic}'
        )
        self.get_logger().info(
            f'Publishing to {output_topic}'
        )

    def image_callback(self, msg):
        try:
            # Convert ROS image to OpenCV
            frame = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='bgr8'
            )

            # Your image processing goes here
            cv2.putText(
                frame,
                'mlkdrg_control',
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Convert back to ROS image
            output_msg = self.bridge.cv2_to_imgmsg(
                frame, encoding='bgr8'
            )

            # Preserve original timestamp and frame
            output_msg.header = msg.header

            # Publish processed image for RViz
            self.publisher.publish(output_msg)

        except Exception as e:
            self.get_logger().error(str(e))


def main(args=None):
    rclpy.init(args=args)
    node = CameraSubscriber()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
