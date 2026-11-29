#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SOURCE=${CROSSFLY_BRIDGE_SOURCE:-$ROOT/deps/ros-jazzy-ros1-bridge-builder}
if [ ! -f "$SOURCE/Dockerfile" ]; then
  git clone https://github.com/TommyChangUMD/ros-jazzy-ros1-bridge-builder.git "$SOURCE"
  git -C "$SOURCE" checkout "${CROSSFLY_BRIDGE_REVISION:-e05ca56afe72219e3564964461c106ce50ac7761}"
  git -C "$SOURCE" submodule update --init --recursive
fi
JOBS=${CROSSFLY_BRIDGE_JOBS:-4}
CORE=${CROSSFLY_BRIDGE_CORE_SOURCE:-}
if [ -n "$CORE" ] && [ ! -d "$SOURCE/.crossfly_bridge_core" ]; then
  cp -r "$CORE" "$SOURCE/.crossfly_bridge_core"
fi
python3 - "$SOURCE/Dockerfile" "$SOURCE/Dockerfile.crossfly" "$JOBS" "$CORE" <<'PYCODE'
from pathlib import Path
import sys
source,target,jobs,core=sys.argv[1:]
if not jobs.isdigit() or int(jobs)<1:raise SystemExit('CROSSFLY_BRIDGE_JOBS must be positive')
s=Path(source).read_text().replace('NPROC=$(nproc)', 'NPROC='+jobs)
if core:
    clone='git clone -b action_bridge_humble https://github.com/smith-doug/ros1_bridge.git;'
    if clone not in s:raise SystemExit('Unexpected upstream bridge clone command')
    s=s.replace(clone,'cp -a /crossfly_bridge_core ros1_bridge;')
    start=s.rfind('\nRUN ',0,s.index('cp -a /crossfly_bridge_core'))
    s=s[:start]+'\nCOPY .crossfly_bridge_core /crossfly_bridge_core\n'+s[start:]
Path(target).write_text(s)
PYCODE
docker build -f "$SOURCE/Dockerfile.crossfly" --network host \
  -t "${BENCHMARK_ROS1_BRIDGE_IMAGE:-crossfly-ros-bridge:jazzy-noetic}" "$SOURCE"
