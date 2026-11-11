# Local patches to third-party checkouts

`lerobot_so_follower_max_gripper_torque.patch` adds the `max_gripper_torque`
option to LeRobot's SO-100/SO-101 follower. `so101_bridge` passes this option,
so a machine that runs the arm bridge needs the patch. Apply it to the LeRobot
checkout pinned in the README (`dd5313e305ff7aaa5b6c7b4769d1b26650ce250b`):

    cd ~/HCR_ws/lerobot
    git apply ../src/HCR2026_MilkDragon/docs/patches/lerobot_so_follower_max_gripper_torque.patch

Machines that only run the task manager in simulation do not need it.
