cmake_minimum_required(VERSION 3.8)
project(xlerobot_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(action_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/RobotState.msg"
  "msg/TaskStatus.msg"
  "msg/ArmStationStatus.msg"
  "srv/SubmitTask.srv"
  "srv/TaskControl.srv"
  "srv/Wake.srv"
  "srv/GazeDecision.srv"
  "srv/ArmCommand.srv"
  "action/MoveTo.action"
  "action/ArmTask.action"
  "action/ApproachObject.action"
  DEPENDENCIES std_msgs action_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
