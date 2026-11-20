"""
The whole robot from one launch file.

    ros2 launch mlkdrg_control robot.launch.py mode:=task enable_hardware:=true

``mode`` picks what runs:

* ``task`` (default): localisation on the saved map, Nav2, the Task
  Manager, the console and voice. The normal way to run the robot.
* ``mapping``: the same, but RTAB-Map builds a new map instead of
  localising. Use it once per room, then go back to ``task``.
* ``turn``: no map and no Nav2: base, Task Manager, console and voice,
  enough for "wake word -> turn to the speaker -> listen".

``arm`` picks the arm:

* ``none`` (default): no arm. A task that needs it fails at that step.
* ``real``: ``so101_bridge`` and ``arm_task_server`` on the right arm,
  and the Task Manager checks ``/robot/state`` before every step. Teach
  the stow pose first (``ros2 run mlkdrg_control arm_teach stow``), or
  the base will not move.
* ``sim``: the simulated arm (``sim_robot``), for trying the task flows.

``align_waypoints`` lists the waypoints at which the base is positioned
on the object seen there as soon as Nav2 has arrived. ``auto`` (default):
every slot of ``config/align_slots.yaml`` whose class the model has;
``"['']"``: never. See docs/ROBOT_STACK.md.

``safety_stop`` always runs: ``/stop`` and ``/estop`` stop the robot
whatever else is going on. Nothing here opens a window, so it also runs
from systemd (``scripts/mlkdrg-robot.service``).

The LLM is DeepSeek when ``DEEPSEEK_API_KEY`` is set, else Gemini when
``GEMINI_API_KEY`` is set; with neither, keyword rules are used.
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    EqualsSubstitution, LaunchConfiguration, PythonExpression,
)
from launch_ros.actions import Node


def default_llm():
    """Return the provider whose key is in the environment."""
    return 'deepseek' if os.environ.get('DEEPSEEK_API_KEY') else 'gemini'


def generate_launch_description():
    """Start the robot in one of its modes."""
    launch_dir = Path(get_package_share_directory('mlkdrg_control')) / 'launch'
    mode = LaunchConfiguration('mode')
    arm = LaunchConfiguration('arm')
    align = LaunchConfiguration('align_waypoints')
    turn_only = EqualsSubstitution(mode, 'turn')
    arm_real = EqualsSubstitution(arm, 'real')

    def include(name, condition=None, **arguments):
        # In a group of its own: an included file's arguments (port, arm,
        # ...) would otherwise replace the ones of the same name here.
        return GroupAction(condition=condition, actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(launch_dir / name)),
                launch_arguments=arguments.items(),
            ),
        ])

    navigation = include(
        'navigation.launch.py',
        condition=UnlessCondition(turn_only),
        mapping=PythonExpression(["'", mode, "' == 'mapping'"]),
        enable_hardware=LaunchConfiguration('enable_hardware'),
        wheel_ids=LaunchConfiguration('wheel_ids'),
        map=LaunchConfiguration('map'),
        odom=LaunchConfiguration('odom'),
        # The board's node, for the turns below.
        use_bno=PythonExpression([
            "'true' if '", LaunchConfiguration('turn_heading'),
            "' == 'bno' else 'auto'",
        ]),
        rtabmap_viz='false',
        nav_rviz='false',
    )
    # With Nav2 running, the wheels belong to navigation.launch.py and
    # turns go through twist_mux; alone, the task launch drives them.
    tasks = include(
        'task_manager.launch.py',
        base=PythonExpression(["'", mode, "' == 'turn'"]),
        cmd_vel_topic=PythonExpression([
            "'/cmd_vel' if '", mode, "' == 'turn' else '/cmd_vel_turn'"
        ]),
        enable_hardware=LaunchConfiguration('enable_hardware'),
        wheel_ids=LaunchConfiguration('wheel_ids'),
        turn_heading=LaunchConfiguration('turn_heading'),
        # Before `arm`: arguments are set in order, and the one below
        # replaces `arm` for everything after it.
        require_robot_state=PythonExpression(["'", arm, "' == 'real'"]),
        use_arm=PythonExpression(["'", arm, "' != 'none'"]),
        arm=PythonExpression(["'sim' if '", arm, "' == 'sim' else 'real'"]),
        nav=LaunchConfiguration('nav'),
        wait_for_start=LaunchConfiguration('wait_for_start'),
        voice=LaunchConfiguration('voice'),
        speaker=LaunchConfiguration('speaker'),
        llm=LaunchConfiguration('llm'),
        console_host=LaunchConfiguration('console_host'),
        map=LaunchConfiguration('map'),
        # Not in turn mode: nothing drives to a waypoint there, and no
        # camera runs.
        align_waypoints=PythonExpression([
            '"""', align, '""" if "', mode, '" != "turn" else "[\'\']"'
        ]),
    )
    bridge = include(
        'so101_bridge.launch.py',
        condition=IfCondition(arm_real),
        enable_hardware=LaunchConfiguration('enable_hardware'),
        port=LaunchConfiguration('arm_port'),
        venv_python=LaunchConfiguration('arm_python'),
        robot_id=LaunchConfiguration('arm_robot_id'),
        prefer_oak='false',
        wrist_camera=LaunchConfiguration('wrist_camera'),
        # The OAK-D belongs to navigation, so the bridge's "head" view is
        # the other arm's camera.
        head_camera_fallback=LaunchConfiguration('second_camera'),
        observation_hz='10.0',
        max_step='8.0',
        max_speed='60.0',
        max_gripper_torque=LaunchConfiguration('max_gripper_torque'),
    )
    arm_tasks = Node(
        package='mlkdrg_control',
        executable='arm_task_server',
        condition=IfCondition(arm_real),
        output='screen',
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            'mode', default_value='task',
            choices=['task', 'mapping', 'turn'],
        ),
        DeclareLaunchArgument(
            'arm', default_value='none', choices=['none', 'real', 'sim']
        ),
        # sim: MoveTo goals succeed without driving, for dry runs.
        DeclareLaunchArgument(
            'nav', default_value='real', choices=['real', 'sim']
        ),
        DeclareLaunchArgument('enable_hardware', default_value='false'),
        DeclareLaunchArgument('wheel_ids', default_value='[7, 8, 9]'),
        DeclareLaunchArgument('voice', default_value='true'),
        # Odometry sources: mice, mouse_compass, mouse_bno, mouse_wheel,
        # wheel, wheel_gyro, wheel_bno or fused (see base.launch.py).
        # auto: wheel in task mode, mouse_compass in mapping mode.
        DeclareLaunchArgument('odom', default_value='auto'),
        # What corrects the wheel heading in turns: wheel, phone or bno
        # (the BNO08x board). The console can change it while idle.
        DeclareLaunchArgument(
            'turn_heading', default_value='phone',
            choices=['wheel', 'phone', 'bno'],
        ),
        # false: a wake word is taken without pressing Start in the console.
        DeclareLaunchArgument('wait_for_start', default_value='true'),
        DeclareLaunchArgument('speaker', default_value='default'),
        DeclareLaunchArgument('llm', default_value=default_llm()),
        DeclareLaunchArgument('console_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('map', default_value=''),
        # Fine positioning on the object after Nav2; "['']": never.
        DeclareLaunchArgument('align_waypoints', default_value='auto'),
        # The right arm's servo board.
        DeclareLaunchArgument(
            'arm_port',
            default_value=(
                '/dev/serial/by-id/'
                'usb-1a86_USB_Single_Serial_58CD176748-if00'
            ),
        ),
        DeclareLaunchArgument(
            'arm_python', default_value=str(
                Path.home() / 'smolVLA' / 'lerobot' / '.venv' / 'bin' / 'python'
            ),
        ),
        DeclareLaunchArgument('arm_robot_id', default_value='follower_arm1_right'),
        DeclareLaunchArgument('wrist_camera', default_value='/dev/video0'),
        DeclareLaunchArgument('second_camera', default_value='/dev/video2'),
        # Out of 1000. Low on purpose: enough to hold a pill bottle.
        DeclareLaunchArgument('max_gripper_torque', default_value='150'),
        navigation,
        tasks,
        bridge,
        arm_tasks,
    ])
