"""
The odometry modes: which sources the EKF fuses into /odometry/filtered.

One list for the launch files (``odom:=<mode>``), the ``odom_select`` node
that runs the filter, and the console that offers the choice. No ROS
imports.
"""

# mode -> EKF file in config/, whether its filter needs the phone compass
# or the BNO08x board, and what the console calls it (English, Chinese).
MODES = {
    'mice': {
        'file': 'ekf_mice.yaml', 'compass': False,
        'label': ('Two floor mice', '两只地面鼠标'),
    },
    'mouse_compass': {
        'file': 'ekf_mouse_compass.yaml', 'compass': True,
        'label': ('Centre mouse + phone compass', '中心鼠标 + 手机指南针'),
    },
    'mouse_bno': {
        'file': 'ekf_mouse_bno.yaml', 'compass': False, 'bno': True,
        'label': ('Centre mouse + BNO08x board', '中心鼠标 + BNO08x 板'),
    },
    'mouse_wheel': {
        'file': 'ekf_mouse_wheelyaw.yaml', 'compass': False,
        'label': ('Centre mouse + wheel turning', '中心鼠标 + 轮子测转向'),
    },
    'wheel': {
        'file': 'ekf_wheel.yaml', 'compass': False,
        'label': ('Wheel encoders', '轮子编码器'),
    },
    'wheel_gyro': {
        'file': 'ekf_wheel_gyro.yaml', 'compass': False,
        'label': ('Wheels + camera gyro', '轮子 + 相机陀螺仪'),
    },
    'wheel_bno': {
        'file': 'ekf_wheel_bno.yaml', 'compass': False, 'bno': True,
        'label': ('Wheels + BNO08x board', '轮子 + BNO08x 板'),
    },
    'fused': {
        'file': 'ekf.yaml', 'compass': True,
        'label': ('Everything fused', '全部融合'),
    },
}
FILES = {mode: entry['file'] for mode, entry in MODES.items()}
COMPASS_MODES = tuple(mode for mode, entry in MODES.items() if entry['compass'])
BNO_MODES = tuple(mode for mode, entry in MODES.items() if entry.get('bno'))
# What ``auto`` means where nothing more specific is known (the base on
# its own): navigation.launch.py picks by whether a map is being built.
AUTO_DEFAULT = 'wheel'


def resolve(mode):
    """
    Return the mode to run for a requested one (``auto`` included).

    :raises ValueError: for a name that is not a mode.
    """
    mode = str(mode).strip()
    if mode == 'auto':
        return AUTO_DEFAULT
    if mode not in MODES:
        raise ValueError(
            f"odom mode '{mode}' is not one of auto, {', '.join(MODES)}")
    return mode


def choices():
    """Return the modes as the console lists them."""
    return [
        {'id': mode, 'label': list(entry['label']), 'compass': entry['compass']}
        for mode, entry in MODES.items()
    ]
