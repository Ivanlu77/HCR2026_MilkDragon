"""
Start the Task Manager with the modules it drives.

Default: the base (dry run), the MoveTo server and the Task Manager.
That is enough for the turn towards the user after a wake word, which
needs no map. See README.md#setup-and-run for the full procedure.

    ros2 launch mlkdrg_control task_manager.launch.py
    ros2 launch mlkdrg_control task_manager.launch.py \
        enable_hardware:=true 'wheel_ids:=[7,8,9]'

Options:

``nav:=sim``
    Waypoint goals succeed without moving, so task flows can be run
    before the map and waypoints exist. Turns are still real.
``arm:=remote``
    The arm is on the arm Jetson (code/arm_station/README.md), which serves
    ``/manipulation/execute`` over the Ethernet link. Adds
    ``arm_head_camera`` (the head camera for its policy) and
    ``robot_state`` (``/robot/state``), and makes the Task Manager check
    ``/robot/state`` before every step. ``arm_host`` is its address, for
    the console's link check.
``arm:=local`` (default)
    The arms, their wrist cameras and the policy on this Jetson: starts
    ``arm_station`` here with ``arm_config`` (default
    ``config/arm_local.yaml``), plus ``arm_head_camera`` and
    ``robot_state`` as with ``remote``. Needs LeRobot installed here
    (code/arm_station/README.md, "Local inference").
``arm:=sim``
    Add the simulated arm and robot state, for running task flows
    without the arm.
``arm:=real``
    Start nothing for the arm: whatever serves ``/manipulation/execute``
    is started elsewhere (none: arm steps fail).
``pause_after:="['go_to_source', 'pick']"``
    Breakpoints: stop in PAUSED after these steps until CONTINUE is sent
    on /task/control. ``"['all']"`` pauses after every step.
``start_at:=pick``
    Start tasks at this step, skipping the earlier ones.
``wait_for_start:=false``
    Let any wake word start the interaction. By default (with the
    console) a wake word is only taken after Start is pressed there.

``align_waypoints:=auto``
    Waypoints at which, as soon as Nav2 has arrived, the base is
    positioned on the object seen there. ``auto`` (default): every slot
    of ``config/align_slots.yaml`` whose class the model has.
    ``"['box']"``: only these. ``"['']"``: never. With any,
    ``object_depth`` and ``object_approach`` are started too.

``console:=false``
    Do not start the browser debug console (http://127.0.0.1:8090).
    ``console_host:=0.0.0.0`` opens it to other machines on the network.
``voice:=true``
    Add the voice node (wake word, sound direction, speech to task).
``base:=false``
    Do not start the base here, because ``navigation.launch.py`` is
    already running it. Then also pass ``cmd_vel_topic:=/cmd_vel_turn``
    so turns go through twist_mux instead of straight to the wheels.

``turn_heading:=bno``
    What corrects the wheel heading in turns: ``wheel`` (nothing),
    ``phone`` (the phone compass) or ``bno`` (the BNO08x IMU, default;
    the base then starts its node). The console can change it while
    the robot is idle.

``gaze:=true`` (default: with ``voice:=true``)
    Add the gaze node: ``gaze/gaze.py`` on its own OAK-D (the one
    plugged in directly, ``oak_devices.GAZE_OAK``) sees which table the
    user looks at. Its camera stays closed until the wake word "Hey
    Nailong" asks for a look; "Milk Dragon" leaves it closed.
``gaze_always:=true``
    Keep the gaze camera open all the time (start.sh ``--gaze``): a live
    picture on the console, at about one CPU core. See code/gaze/README.md#ros-integration.
    ``gaze_python`` is the Python with
    DepthAI and MediaPipe (default: the workspace venv); the gaze page
    is at http://127.0.0.1:8091.
``map:=<name>``
    The map set whose waypoints the tasks drive to (see
    ``config/map_sets.yaml``). Give ``navigation.launch.py`` the same.

Motor writes are off unless ``enable_hardware:=true``.
"""

import os
from pathlib import Path
from typing import List

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    SetLaunchConfiguration,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    EqualsSubstitution, LaunchConfiguration, PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from mlkdrg_control import align_slots, map_sets


def generate_launch_description():
    """Start the base, the MoveTo server and the Task Manager."""
    share = Path(get_package_share_directory('mlkdrg_control'))
    prefix = Path(get_package_prefix('mlkdrg_control'))
    venv_python = prefix.parent.parent / 'venv' / 'bin' / 'python'

    slots_file = share / 'config' / 'align_slots.yaml'

    def resolve_align(context):
        """Set align_list: the waypoints to fine-position at, as a list."""
        wanted = LaunchConfiguration('align_waypoints').perform(context)
        actions = []
        if wanted.strip() == 'auto':
            slots = align_slots.load_slots(slots_file)
            folders = align_slots.model_folders(share, prefix.parent.parent)
            ready = align_slots.ready_slots(slots, folders)
            actions.append(LogInfo(msg=align_slots.describe(slots, folders)))
            wanted = str(list(ready) or [''])
        elif wanted.strip() in ('', '[]'):
            wanted = "['']"
        return actions + [SetLaunchConfiguration('align_list', wanted)]

    def flag(name):
        return ParameterValue(LaunchConfiguration(name), value_type=bool)

    def chosen(name, value):
        return EqualsSubstitution(LaunchConfiguration(name), value)

    base = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(share / 'launch' / 'base.launch.py')
        ),
        condition=IfCondition(LaunchConfiguration('base')),
        launch_arguments=({
            name: LaunchConfiguration(name) for name in (
                'enable_hardware', 'port', 'wheel_ids', 'wheel_signs',
                'encoder_signs', 'use_mouse', 'use_compass', 'phone_ip',
            )
        } | {'use_bno': PythonExpression([
            "'true' if '", LaunchConfiguration('turn_heading'),
            "' == 'bno' else 'auto'",
        ])}).items(),
    )

    move_to = Node(
        package='mlkdrg_control',
        executable='move_to_server',
        output='screen',
        parameters=[{
            'cmd_vel_topic': LaunchConfiguration('cmd_vel_topic'),
            'waypoint_file': LaunchConfiguration('waypoint_file'),
            'use_compass': flag('use_compass'),
            'turn_heading': LaunchConfiguration('turn_heading'),
            'simulate_navigation': ParameterValue(
                chosen('nav', 'sim'), value_type=bool
            ),
        }],
    )

    manager = Node(
        package='mlkdrg_control',
        executable='task_manager',
        output='screen',
        parameters=[{
            'require_robot_state': flag('require_robot_state'),
            'use_arm': flag('use_arm'),
            'prepare_arm': flag('prepare_arm'),
            'quiet_during_arm': flag('quiet_during_arm'),
            'wake_needs_start': flag('wait_for_start'),
            'keep_running': flag('keep_running'),
            'realign_min_deg': ParameterValue(
                LaunchConfiguration('realign_min_deg'), value_type=float
            ),
            'align_waypoints': ParameterValue(
                LaunchConfiguration('align_list'), value_type=List[str]
            ),
            'debug_pause_after': ParameterValue(
                LaunchConfiguration('pause_after'), value_type=List[str]
            ),
            'debug_start_at': ParameterValue(
                LaunchConfiguration('start_at'), value_type=str
            ),
        }],
    )

    # The detector and the controller the fine positioning uses.
    detection = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(share / 'launch' / 'object_depth.launch.py')
        ),
        condition=IfCondition(PythonExpression([
            '"""', LaunchConfiguration('align_list'), '""" != "[\'\']"'
        ])),
        launch_arguments={
            'slots_file': str(slots_file),
            # Detection only while positioning on arrival.
            'start_awake': 'false',
        }.items(),
    )

    sim = Node(
        package='mlkdrg_control',
        executable='sim_robot',
        condition=IfCondition(chosen('arm', 'sim')),
        output='screen',
    )

    # The main Jetson's side of the link to arm_station: on the arm Jetson
    # (remote) or here (local).
    arm_station_used = PythonExpression([
        "'", LaunchConfiguration('arm'), "' in ('remote', 'local')"])
    head_camera = Node(
        package='mlkdrg_control',
        executable='arm_head_camera',
        condition=IfCondition(arm_station_used),
        output='screen',
        parameters=[{
            # Off until arm_station wakes (/arm/head/enable): the same
            # arm_station runs on the arm Jetson. head_always_on:=true for
            # an arm Jetson whose arm_station never says so.
            'always_on': flag('head_always_on'),
            # crop (default), pad or stretch: how the 640x400 navigation
            # picture becomes the policy's 640x480 (code/arm_station/README.md).
            'fit': LaunchConfiguration('head_fit'),
        }],
    )
    robot_state = Node(
        package='mlkdrg_control',
        executable='robot_state',
        condition=IfCondition(arm_station_used),
        output='screen',
        parameters=[{
            'load_counts_stowed': flag('load_while_driving'),
            'moving_counts_stowed': flag('stow_while_driving'),
        }],
    )
    # arm:=local: the arm station itself, on this Jetson.
    arm_station = Node(
        package='arm_station',
        executable='arm_station',
        condition=IfCondition(chosen('arm', 'local')),
        output='screen',
        parameters=[{'config_file': LaunchConfiguration('arm_config')}],
    )

    console = Node(
        package='mlkdrg_control',
        executable='debug_console',
        condition=IfCondition(LaunchConfiguration('console')),
        output='screen',
        parameters=[{
            'host': LaunchConfiguration('console_host'),
            'port': ParameterValue(
                LaunchConfiguration('console_port'), value_type=int
            ),
            'wheel_port': LaunchConfiguration('port'),
            'waypoint_file': LaunchConfiguration('waypoint_file'),
            'arm_mode': LaunchConfiguration('arm'),
            'arm_host': LaunchConfiguration('arm_host'),
            'quiet_during_arm': flag('quiet_during_arm'),
        }],
    )

    # Read-only robot state for the 奶娃 phone app (docs: phone_bridge.py).
    phone = Node(
        package='mlkdrg_control',
        executable='phone_bridge',
        # Piper (the voice it speaks with) is in the workspace venv.
        prefix=LaunchConfiguration('venv_python'),
        condition=IfCondition(LaunchConfiguration('phone_app')),
        output='screen',
        parameters=[{
            'port': ParameterValue(
                LaunchConfiguration('phone_app_port'), value_type=int
            ),
        }],
    )

    voice = Node(
        package='mlkdrg_control',
        executable='voice_node',
        # The speech models are installed in the workspace venv.
        prefix=LaunchConfiguration('venv_python'),
        condition=IfCondition(LaunchConfiguration('voice')),
        output='screen',
        emulate_tty=True,
        parameters=[{
            'speaker': LaunchConfiguration('speaker'),
            'cmd_vel_topic': LaunchConfiguration('cmd_vel_topic'),
            'llm': LaunchConfiguration('llm'),
            'fixed_turn_deg': ParameterValue(
                LaunchConfiguration('fixed_turn_deg'), value_type=float
            ),
            'mic_service': LaunchConfiguration('mic_service'),
            'use_gaze': flag('gaze'),
            'wake_clip': ParameterValue(
                LaunchConfiguration('wake_clip'), value_type=bool),
            'wake_clip_threshold': ParameterValue(
                LaunchConfiguration('wake_clip_threshold'), value_type=float),
        }],
    )
    gaze = Node(
        package='mlkdrg_control',
        executable='gaze_node',
        condition=IfCondition(LaunchConfiguration('gaze')),
        output='screen',
        emulate_tty=True,
        parameters=[{
            'gaze_python': LaunchConfiguration('gaze_python'),
            'waypoint_file': LaunchConfiguration('waypoint_file'),
            'keep_open': flag('gaze_always'),
        }],
    )

    stop = Node(
        package='mlkdrg_control',
        executable='safety_stop',
        output='screen',
        remappings=[('/cmd_vel_stop', PythonExpression([
            "'/cmd_vel' if '", LaunchConfiguration('base'),
            "' == 'true' else '/cmd_vel_stop'",
        ]))],
    )

    return LaunchDescription([
        DeclareLaunchArgument('venv_python', default_value=str(venv_python)),
        DeclareLaunchArgument('base', default_value='true'),
        DeclareLaunchArgument('enable_hardware', default_value='false'),
        DeclareLaunchArgument(
            'port',
            default_value=(
                '/dev/serial/by-id/'
                'usb-1a86_USB_Single_Serial_58CD176774-if00'
            ),
        ),
        DeclareLaunchArgument('wheel_ids', default_value='[0, 0, 0]'),
        DeclareLaunchArgument('wheel_signs', default_value='[1, 1, 1]'),
        DeclareLaunchArgument('encoder_signs', default_value='[0, 0, 0]'),
        DeclareLaunchArgument('use_mouse', default_value='true'),
        # Phone compass: corrects the wheel heading during turns.
        DeclareLaunchArgument('use_compass', default_value='true'),
        DeclareLaunchArgument('phone_ip', default_value=''),
        # What corrects the wheel heading in turns.
        DeclareLaunchArgument(
            'turn_heading', default_value='bno',
            choices=['wheel', 'phone', 'bno'],
        ),
        DeclareLaunchArgument('cmd_vel_topic', default_value='/cmd_vel'),
        DeclareLaunchArgument(
            'nav', default_value='real', choices=['real', 'sim']
        ),
        DeclareLaunchArgument(
            'arm', default_value='local',
            choices=['real', 'remote', 'local', 'sim']
        ),
        # The arm Jetson's address (console's ping); itself with arm:=local.
        DeclareLaunchArgument(
            'arm_host',
            default_value=PythonExpression([
                "'127.0.0.1' if '", LaunchConfiguration('arm'),
                "' == 'local' else '192.168.50.2'"]),
        ),
        # arm:=local: arm_station's settings (ports, cameras, policies).
        DeclareLaunchArgument(
            'arm_config', default_value=str(share / 'config' / 'arm_local.yaml')
        ),
        # An empty list cannot be passed as a parameter; '' means none.
        DeclareLaunchArgument('pause_after', default_value="['']"),
        DeclareLaunchArgument('align_waypoints', default_value='auto'),
        OpaqueFunction(function=resolve_align),
        DeclareLaunchArgument('start_at', default_value=''),
        DeclareLaunchArgument('console', default_value='true'),
        # true: a wake word starts nothing until Start is pressed in the
        # console. Follows ``console``: without the page nobody could
        # press Start.
        DeclareLaunchArgument(
            'wait_for_start', default_value=LaunchConfiguration('console')
        ),
        DeclareLaunchArgument('console_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('console_port', default_value='8090'),
        DeclareLaunchArgument('phone_app', default_value='true'),
        DeclareLaunchArgument('phone_app_port', default_value='8766'),
        # On by default with arm_station: the base must not drive with
        # an arm out, nor the arm move with the base driving.
        DeclareLaunchArgument(
            'require_robot_state',
            default_value=PythonExpression([
                "'", LaunchConfiguration('arm'), "' in ('remote', 'local')"]),
        ),
        DeclareLaunchArgument('use_arm', default_value='true'),
        # Wake the arm, stow it and load its policy on the way to where it
        # works (arm_station PREPARE); unload and sleep after the task.
        DeclareLaunchArgument('prepare_arm', default_value='true'),
        # Pause Nav2, RTAB-Map and move_to_server while the arm works, to
        # give the policy this computer's CPU: only when it runs here.
        DeclareLaunchArgument(
            'quiet_during_arm',
            default_value=PythonExpression([
                "'true' if '", LaunchConfiguration('arm'),
                "' == 'local' else 'false'"]),
        ),
        DeclareLaunchArgument('head_always_on', default_value='false'),
        DeclareLaunchArgument('head_fit', default_value='crop',
                              choices=['crop', 'pad', 'stretch']),
        # The base may drive while the policy loads from the stow pose
        # (the arms do not move) ...
        DeclareLaunchArgument('load_while_driving', default_value='true'),
        # ... and while the arms move to the stow pose (they DO move:
        # false keeps the base still until they are there).
        DeclareLaunchArgument('stow_while_driving', default_value='true'),
        # A second wake word from further off straight ahead than this
        # (degrees) turns the robot again. 0 switches that off.
        DeclareLaunchArgument('realign_min_deg', default_value='20.0'),
        # One Start keeps the robot taking commands: after each completed
        # task (back home) it waits for the next wake word.
        DeclareLaunchArgument('keep_running', default_value='true'),
        # Every wake word turns the robot this many degrees, whatever the
        # microphone heard (0: turn to the voice).
        DeclareLaunchArgument('fixed_turn_deg', default_value='0.0'),
        DeclareLaunchArgument('voice', default_value='false'),
        DeclareLaunchArgument('speaker', default_value=''),
        # The provider whose API key is set (.env): DeepSeek, else Gemini.
        DeclareLaunchArgument(
            'llm', default_value='deepseek' if os.environ.get(
                'DEEPSEEK_API_KEY') else 'gemini'),
        DeclareLaunchArgument('mic_service', default_value='inprocess'),
        # The gaze node runs with the voice node: "Hey Nailong" needs it.
        DeclareLaunchArgument('gaze', default_value=LaunchConfiguration('voice')),
        DeclareLaunchArgument('gaze_always', default_value='false'),
        DeclareLaunchArgument(
            'gaze_python', default_value=LaunchConfiguration('venv_python')
        ),
        # The 奶龙 / Milk Dragon clip classifier (voice/wake_clip.py). Off:
        # on real command recordings it still takes much ordinary speech
        # for a wake word. 0: the threshold saved with its weights.
        DeclareLaunchArgument('wake_clip', default_value='false'),
        DeclareLaunchArgument('wake_clip_threshold', default_value='0.0'),
        # Which map set's waypoints to use; empty: the active one.
        DeclareLaunchArgument('map', default_value=''),
        OpaqueFunction(function=map_sets.launch_actions),
        base,
        move_to,
        manager,
        stop,
        detection,
        sim,
        head_camera,
        robot_state,
        arm_station,
        console,
        phone,
        voice,
        gaze,
    ])
