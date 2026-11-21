# Motion, tray and safety observations for the Task Manager (/robot/state).
# A value is only meaningful while its *_valid flag is true.
std_msgs/Header header

string tray_state               # EMPTY / LOADED / UNKNOWN
float32 empty_stable_seconds

bool base_stopped
bool base_stopped_valid

bool arms_stowed
bool arms_stowed_valid

bool hands_clear
bool hands_clear_valid

bool departure_area_clear
bool departure_area_clear_valid

bool safety_ok
bool safety_ok_valid
