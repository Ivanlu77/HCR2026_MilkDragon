import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosidl_runtime_py.utilities import get_message

TOPIC = "/so101/link_test"


def main():
    rclpy.init()
    node = Node("link_test_subscriber")

    try:
        print(f"等待 topic: {TOPIC}")
        message_type = None

        while rclpy.ok() and message_type is None:
            for name, types in node.get_topic_names_and_types():
                if name == TOPIC and types:
                    message_type = get_message(types[0])
                    print(f"发现消息类型: {types[0]}")
                    break
            if message_type is None:
                rclpy.spin_once(node, timeout_sec=0.5)

        if message_type is not None:
            subscription = node.create_subscription(
                message_type,
                TOPIC,
                lambda msg: print(f"\n收到消息:\n{msg}", flush=True),
                qos_profile_sensor_data,
            )
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()