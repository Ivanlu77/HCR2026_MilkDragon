# Global task state published by the Task Manager (/task/status).
std_msgs/Header header
string task_id
string task_type
# IDLE / WAIT_WAKE / TURNING_TO_USER / LISTENING / NAVIGATING / ALIGNING / MANIPULATING / WAIT_LOAD /
# WAIT_TAKE / RETURNING / PAUSED / COMPLETED / FAILED / CANCELED
string state
string step                # name of the step running; in PAUSED, the step just finished
string active_command_id
string error
