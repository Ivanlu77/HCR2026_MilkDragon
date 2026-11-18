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
on the detected object as soon as Nav2 has arrived (``box`` and ``table``
by default; ``"['']"`` switches it off). With any, ``object_depth`` and
``object_approach`` are started too, looking for ``align_target``. That
needs the YOLO venv and a saved reference depth: see docs/ROBOT_STACK.md.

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
        # Before `arm`: arguments are set in order, and the one below
        # replaces `arm` for everything after it.
        require_robot_state=PythonExpression(["'", arm, "' == 'real'"]),
        arm=PythonExpression(["'sim' if '", arm, "' == 'sim' else 'real'"]),
        nav=LaunchConfiguration('nav'),
        wait_for_start=LaunchConfiguration('wait_for_start'),
        voice=LaunchConfiguration('voice'),
        speaker=LaunchConfiguration('speaker'),
        llm=LaunchConfiguration('llm'),
        console_host=LaunchConfiguration('console_host'),
        map=LaunchConfiguration('map'),
        align_waypoints=PythonExpression([
            '"""', align, '""" if "', mode, '" != "turn" else "[\'\']"'
        ]),
    )
    # The detector and the controller the fine positioning uses. Not in
    # turn mode: nothing drives to a waypoint there, and no camera runs.
    detection = include(
        'object_depth.launch.py',
        condition=IfCondition(PythonExpression([
            '"', mode, '" != "turn" and """', align,
            '""".strip() not in ("", "[]", "[\'\']")'
        ])),
        target=LaunchConfiguration('align_target'),
    )
    bridge = include(
        'so101_bridge.launch.py',
        condition=IfCondition(arm_real),
        enable_hardware=LaunchConfiguration('enable_hardware'),
        port=LaunchConfiguration('arm_port'),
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
    stop = Node(
        package='mlkdrg_control',
        executable='safety_stop',
        output='screen',
        remappings=[(
            '/cmd_vel_stop',
            PythonExpression([
                "'/cmd_vel' if '", mode, "' == 'turn' else '/cmd_vel_stop'"
            ]),
        )],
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
        # Odometry sources while navigating or mapping: mice,
        # mouse_compass, mouse_wheel, wheel, wheel_gyro or fused. See
        # base.launch.py.
        DeclareLaunchArgument('odom', default_value='mice'),
        # false: a wake word is taken without pressing Start in the console.
        DeclareLaunchArgument('wait_for_start', default_value='true'),
        DeclareLaunchArgument('speaker', default_value='default'),
        DeclareLaunchArgument('llm', default_value=default_llm()),
        DeclareLaunchArgument('console_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('map', default_value=''),
        # Fine positioning on the object after Nav2; "['']": never.
        DeclareLaunchArgument(
            'align_waypoints', default_value="['box', 'table']"
        ),
        # The YOLO class the detector and the controller look for.
        DeclareLaunchArgument('align_target', default_value='bottle'),
        # The right arm's servo board.
        DeclareLaunchArgument(
            'arm_port',
            default_value=(
                '/dev/serial/by-id/'
                'usb-1a86_USB_Single_Serial_58CD176748-if00'
            ),
        ),
        DeclareLaunchArgument('wrist_camera', default_value='/dev/video0'),
        DeclareLaunchArgument('second_camera', default_value='/dev/video2'),
        # Out of 1000. Low on purpose: enough to hold a pill bottle.
        DeclareLaunchArgument('max_gripper_torque', default_value='150'),
        stop,
        navigation,
        tasks,
        detection,
        bridge,
        arm_tasks,
    ])
