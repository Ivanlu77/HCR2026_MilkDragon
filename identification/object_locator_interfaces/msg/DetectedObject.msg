# One object found by the object_locator node.

# Class name from the detection model, e.g. "bottle", "cup", "person".
string label
# Detection confidence, 0 to 1.
float32 confidence

# Object centre relative to the camera, in metres, using the ROS body
# convention: +x forward (out of the lens), +y left, +z up.
geometry_msgs/Point position

# The same point in the camera optical convention: +x right, +y down,
# +z forward (out of the lens).
geometry_msgs/Point position_optical

# Straight-line distance from the camera to the object centre, metres.
float32 distance

# Bounding box in pixels of the published annotated image.
int32 x_min
int32 y_min
int32 x_max
int32 y_max
