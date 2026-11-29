#!/usr/bin/env bash
set -e
source "${ROS_SETUP_FILE:-/opt/ros/noetic/setup.bash}"
if [ -n "${CROSSFLY_ROS_WS_SETUP:-}" ]; then source "$CROSSFLY_ROS_WS_SETUP"; fi
