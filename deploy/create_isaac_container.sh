#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
NAME=${CROSSFLY_ISAACSIM_CONTAINER:-isaac-sim-crossfly}
IMAGE=${CROSSFLY_ISAACSIM_IMAGE:-nvcr.io/nvidia/isaac-sim:5.1.0}
if docker container inspect "$NAME" >/dev/null 2>&1; then
  echo "Container already exists: $NAME; choose a new name or start it with docker start." >&2
  exit 2
fi
mkdir -p "$ROOT/cache/kit" "$ROOT/cache/compute" "$ROOT/cache/logs"
docker run -d --name "$NAME" --entrypoint bash --user root --gpus all \
  --network host --ipc host \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ALLOW_ROOT=1 -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-49}" -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/root/.ros/fastdds.xml \
  -v "$ROOT:/workspace/CrossFly:rw" \
  -v "$ROOT/deploy/fastdds.xml:/root/.ros/fastdds.xml:ro" \
  -v "$ROOT/cache/kit:/isaac-sim/.cache:rw" \
  -v "$ROOT/cache/compute:/root/.nv/ComputeCache:rw" \
  -v "$ROOT/cache/logs:/root/.nvidia-omniverse/logs:rw" \
  "$IMAGE" -lc 'exec sleep infinity'
echo "Created $NAME. The evaluator starts and stops Kit for scene sessions."
