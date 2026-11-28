# What the arm Jetson reports about itself (/arm_station/status, 2 Hz).
# Published by arm_station on the arm Jetson; read by robot_state and the
# console on the main Jetson. header.stamp is the arm Jetson's clock, so
# the receiver can see how far apart the two clocks are.
std_msgs/Header header

string state                    # IDLE / LOADING / READY / CHECKING / RUNNING / STOWING /
                                # UNLOADING / HOLDING / MOVING (to the stow pose) / FAULT
string detail                   # what it is doing, or what is wrong
string operation                # the operation running now ('' when idle)

# Devices, seen on the arm Jetson. *_connected: the device node exists.
# *_responding: the servos answered the last check (check_age_s ago).
bool left_arm_connected
bool right_arm_connected
bool left_arm_responding
bool right_arm_responding
bool left_wrist_camera_connected
bool right_wrist_camera_connected
float32 check_age_s             # -1: never checked

# The head camera from the main Jetson, as received here.
float32 head_image_hz
float32 head_image_age_s        # -1: none received yet

# What it can do: operations with a model and an instruction configured.
string[] operations_ready
string[] policy_types           # act / smolvla, one per operations_ready entry
# The models (checkpoints) by name, as config/arm_station.yaml lists them
# (table, light, ...): LOAD takes one of these names. model_types: its
# policy type, '' when its checkpoint is missing. operation_models: the
# model each OPERATIONS entry of a task uses, in model_operations order.
string[] models
string[] model_types
string[] model_operations
string[] operation_models
bool stow_pose_set

# Measured at the last check: both arms within tolerance of the stow pose.
bool arms_stowed
bool arms_stowed_valid

# The emergency hold (/estop) is latched until released on the main Jetson.
bool estop_latched

# The main Jetson as seen from here: /robot/state arriving.
bool main_link_ok

# Finished operations since the station started; the receiver uses a
# change of finished_count to learn the outcome of the last one.
uint32 finished_count
string last_operation
bool last_success
string last_error

# The policy kept in memory between runs (commands/policy_worker.py).
# model_state: UNLOADED / LOADING / READY / RUNNING / RETURNING /
# UNLOADING / FAILED. While a model is loaded its process owns both arms
# (torque on, holding) and the servo boards cannot be read otherwise.
string model_state
string loaded_model             # its name in models
string loaded_operation         # the first operation that uses it ('' : none)
string loaded_policy_type
float32 load_s                  # how long the last load took, -1: none
float32 gpu_mem_mb              # PyTorch memory allocated by the policy
float32 worker_rss_mb           # the policy process's memory
float32 worker_cpu_percent      # of one core
float32 inference_ms            # the last policy call (one action chunk)
float32 inference_hz            # policy calls per second while running
float32 control_hz              # actions sent to the arms per second
float32 run_elapsed_s           # this run, -1: not running
float32 run_duration_s
string instruction              # the sentence of this (or the last) run
# Why LOAD / START would be refused now ('' : they would not be). The
# load one leaves out what depends on the operation (its checkpoint).
string load_blocker
string start_blocker

# preload_models: every model the worker holds on the GPU (loaded_model is
# the one that runs or ran last), and the ones it left out, with why.
string[] loaded_models
string[] skipped_models
string[] skipped_reasons
