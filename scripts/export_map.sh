#!/usr/bin/env bash
# Export the map built by mapping.launch.py into ~/HCR_ws/maps/<name>.*
#
#   <name>.pgm + .yaml   2D occupancy grid (Nav2 map_server format)
#   <name>.png           the same grid as an image
#   <name>.db            full RTAB-Map database (reopen, re-export, localize)
#   <name>_cloud.ply     coloured 3D point cloud of the environment
#   <name>_poses.txt     optimized robot trajectory
#
# Run while mapping.launch.py is still running: it snapshots the database
# and saves the 2D grid. After Ctrl+C use --offline: RTAB-Map has written
# the database on exit, and everything except the 2D grid is exported.
#
#   scripts/export_map.sh lab                 # while mapping is running
#   scripts/export_map.sh lab --offline       # after Ctrl+C
set -eu

name="${1:-map_$(date +%Y%m%d_%H%M)}"
mode="${2:-live}"
out="$HOME/HCR_ws/maps"
db_live="$HOME/.ros/mlkdrg_oakd_map.db"
mkdir -p "$out"
# ROS setup scripts reference unset variables.
set +u
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
set -u

if [ "$mode" != "--offline" ]; then
  echo "== Saving RTAB-Map database"
  # Writes a consistent snapshot to <db>.back, then reloads its memory.
  ros2 service call /rtabmap/backup std_srvs/srv/Empty '{}' >/dev/null
  db_src="$db_live.back"
  sleep 3  # /map is unavailable while RTAB-Map reloads
  echo "== Saving 2D occupancy grid"
  (cd "$out" && timeout 40 ros2 run nav2_map_server map_saver_cli \
      -t /map -f "$name" --ros-args \
      -p map_subscribe_transient_local:=true -p save_map_timeout:=10.0 \
      | grep -E 'Received|saved|Failed' || true)
else
  db_src="$db_live"
fi

echo "== Copying database"
cp "$db_src" "$out/$name.db"

echo "== Exporting 3D cloud and trajectory (offline, optimized graph)"
# (--noise_radius crashes rtabmap-export 0.23 on these databases.)
(cd "$out" && rtabmap-export --cloud --poses --voxel 0.02 --max_range 4 \
    --output "${name}" "$out/$name.db" >/dev/null 2>&1) \
  || echo "   rtabmap-export failed; open the .db in rtabmap-databaseViewer"

if [ -f "$out/$name.pgm" ]; then
  python3 - "$out/$name.pgm" "$out/$name.png" <<'EOF' || true
import sys
from PIL import Image
Image.open(sys.argv[1]).save(sys.argv[2])
EOF
fi

echo "== Done:"
ls -la "$out" | grep -F "$name" || true
