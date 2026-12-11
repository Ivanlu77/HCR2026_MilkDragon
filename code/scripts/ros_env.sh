# ROS network settings shared by the laptop and the arm Jetson. Source it
# (start.sh, start_arm.sh and set_ros_domain_10.bash do):
#
#   source scripts/ros_env.sh
#
# - ROS_DOMAIN_ID 10 and Fast DDS, the same on both machines.
# - DDS only on this machine (shared memory, 127.0.0.1) and on the Ethernet
#   cable between the two (192.168.50.0/24), never on Wi-Fi: other robots on
#   the same Wi-Fi and domain stay out, and the head pictures do not go over
#   Wi-Fi a second time. The Fast DDS profile is written to
#   ~/.ros/fastdds_link.xml with this machine's address on the cable.
#
# Plug the cable in before starting ROS: Fast DDS takes the addresses it
# sees at start. Without the cable everything here still talks to everything
# here, but not to the other machine.
#
# MLKDRG_DDS_ANY=1 before sourcing: no profile, DDS on every network (the
# ROS default; for example to watch topics from another computer on Wi-Fi).

export ROS_DOMAIN_ID=10
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
MLKDRG_LINK_PREFIX="${MLKDRG_LINK_PREFIX:-192.168.50.}"

# This machine's address on the cable, or nothing.
mlkdrg_link_address() {
    ip -4 -o addr show 2>/dev/null | awk '{sub(/\/.*/, "", $4); print $4}' |
        grep -m1 -F "$MLKDRG_LINK_PREFIX"
}

if [[ "${MLKDRG_DDS_ANY:-0}" == 1 ]]; then
    unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
    unset MLKDRG_LINK_ADDRESS
else
    MLKDRG_LINK_ADDRESS="$(mlkdrg_link_address)"
    export MLKDRG_LINK_ADDRESS
    mkdir -p "$HOME/.ros"
    _mlkdrg_profile="$HOME/.ros/fastdds_link.xml"
    _mlkdrg_allow="<address>127.0.0.1</address>"
    [[ -n "$MLKDRG_LINK_ADDRESS" ]] &&
        _mlkdrg_allow+="<address>$MLKDRG_LINK_ADDRESS</address>"
    cat > "$_mlkdrg_profile.tmp" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!-- Written by scripts/ros_env.sh: DDS on shared memory, 127.0.0.1 and the
     cable (${MLKDRG_LINK_ADDRESS:-not connected}) only. -->
<dds xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <profiles>
    <transport_descriptors>
      <transport_descriptor>
        <transport_id>mlkdrg_shm</transport_id>
        <type>SHM</type>
      </transport_descriptor>
      <transport_descriptor>
        <transport_id>mlkdrg_udp</transport_id>
        <type>UDPv4</type>
        <interfaceWhiteList>$_mlkdrg_allow</interfaceWhiteList>
      </transport_descriptor>
    </transport_descriptors>
    <participant profile_name="mlkdrg_link" is_default_profile="true">
      <rtps>
        <userTransports>
          <transport_id>mlkdrg_shm</transport_id>
          <transport_id>mlkdrg_udp</transport_id>
        </userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
      </rtps>
    </participant>
  </profiles>
</dds>
EOF
    mv -f "$_mlkdrg_profile.tmp" "$_mlkdrg_profile"
    export FASTRTPS_DEFAULT_PROFILES_FILE="$_mlkdrg_profile"
    export FASTDDS_DEFAULT_PROFILES_FILE="$_mlkdrg_profile"
    unset _mlkdrg_profile _mlkdrg_allow
fi
