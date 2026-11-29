#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${BENCHMARK_ROS1_BRIDGE_CONTAINER:-benchmark-ros1-bridge}"
IMAGE_NAME="${BENCHMARK_ROS1_BRIDGE_IMAGE:-crossfly-ros-bridge:jazzy-noetic}"
ROS_DOMAIN_ID_VALUE="${ROS_DOMAIN_ID:-${VISUALFM_ROS2_DOMAIN_ID:-38}}"
HOST_FASTDDS_XML="${BENCHMARK_FASTDDS_XML:-$HOME/.ros/fastdds.xml}"

[ -f "$HOST_FASTDDS_XML" ] || { echo "Fast DDS config not found: $HOST_FASTDDS_XML" >&2; exit 2; }
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

cleanup() {
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

docker run --rm \
    --name "$CONTAINER_NAME" \
    --user root \
    --gpus all \
    --network=host \
    --ipc=host \
    --privileged \
    -v "$HOST_FASTDDS_XML:/root/.ros/fastdds.xml:ro" \
    -e FASTRTPS_DEFAULT_PROFILES_FILE=/root/.ros/fastdds.xml \
    -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID_VALUE" \
    -e ROS_MASTER_URI="${ROS_MASTER_URI:-http://127.0.0.1:11311}" \
    -e ROS_IP=127.0.0.1 \
    "$IMAGE_NAME" \
    bash -lc 'source /opt/ros/noetic/setup.bash && source /opt/ros/jazzy/setup.bash && source /ros-jazzy-ros1-bridge/install/local_setup.bash && exec ros2 run ros1_bridge dynamic_bridge'
