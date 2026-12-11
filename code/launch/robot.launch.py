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

* ``none``: no arm. A task that needs it fails at that step.
* ``remote``: the arm Jetson at ``arm_host`` (code/arm_station/README.md). The
  two arms and their wrist cameras are on it, and it serves
  ``/manipulation/execute`` over the Ethernet link. Here, from
  task_manager.launch.py: ``arm_head_camera`` sends it the head camera,
  ``robot_state`` publishes ``/robot/state`` (the arms' part from
  ``/arm_station/status``), and the Task Manager checks ``/robot/state``
  before every step, so the base does not drive while the arm Jetson is
  silent or an arm is out.
* ``local`` (default): the arms, their wrist cameras and the policy on this
  Jetson: ``arm_station`` runs here with ``config/arm_local.yaml``
  (code/arm_station/README.md, "Local inference"), with the same checks as
  ``remote``.
* ``sim``: the simulated arm (``sim_robot``), for trying the task flows.

``align_waypoints`` lists the waypoints at which the base is positioned
on the object seen there as soon as Nav2 has arrived. ``auto`` (default):
every slot of ``config/align_slots.yaml`` whose class the model has;
``"['']"``: never. See code/README.md#interfaces.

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
from launch.conditions import UnlessCondition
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
        require_robot_state=PythonExpression(
            ["'", arm, "' in ('remote', 'local')"]),
        # none: no arm steps at all (the task manager skips them).
        use_arm=PythonExpression(["'", arm, "' != 'none'"]),
        # none: nothing serves the arm (task_manager.launch.py's real).
        arm=PythonExpression([
            "'real' if '", arm, "' == 'none' else '", arm, "'"
        ]),
        arm_host=LaunchConfiguration('arm_host'),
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
            'arm', default_value='local',
            choices=['none', 'remote', 'local', 'sim']
        ),
        # sim: MoveTo goals succeed without driving, for dry runs.
        DeclareLaunchArgument(
            'nav', default_value='real', choices=['real', 'sim']
        ),
        DeclareLaunchArgument('enable_hardware', default_value='false'),
        # The arm Jetson's address on the Ethernet link (console's ping).
        DeclareLaunchArgument(
            'arm_host',
            default_value=PythonExpression([
                "'127.0.0.1' if '", arm, "' == 'local' else '192.168.50.2'"]),
        ),
        DeclareLaunchArgument('wheel_ids', default_value='[7, 8, 9]'),
        DeclareLaunchArgument('voice', default_value='true'),
        # Odometry sources: mice, mouse_compass, mouse_bno, mouse_wheel,
        # wheel, wheel_gyro, wheel_bno or fused (see base.launch.py).
        # auto: mouse_bno (mouse position, BNO08x IMU heading).
        DeclareLaunchArgument('odom', default_value='auto'),
        # What corrects the wheel heading in turns: wheel, phone or bno
        # (the BNO08x board). The console can change it while idle.
        DeclareLaunchArgument(
            'turn_heading', default_value='bno',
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
        stop,
        navigation,
        tasks,
    ])
