# Objects found in one camera frame (published continuously).

# Frame time; frame_id names the camera frame of each object's position.
std_msgs/Header header
# Objects found in this frame, nearest first. Empty when none are in view.
DetectedObject[] objects
