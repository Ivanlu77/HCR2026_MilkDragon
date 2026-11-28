#!/usr/bin/env bash
# Source this file in each ROS terminal: source ./set_ros_domain_10.bash
# ROS_DOMAIN_ID 10, Fast DDS on this machine and the Ethernet cable to the
# other one only (scripts/ros_env.sh). ros2 commands in a terminal without
# it neither see the robot's topics nor are seen by them.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/scripts/ros_env.sh"
