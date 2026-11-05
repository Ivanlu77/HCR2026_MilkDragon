source ~/HCR2026_MilkDragon/lerobot/.venv/bin/activate

lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00 \
  --robot.id=follower_arm_right \
  --robot.max_gripper_torque=300 \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00 \
  --teleop.id=leader_arm_right
