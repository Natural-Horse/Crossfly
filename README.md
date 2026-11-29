# CrossFly

CrossFly navigation and aerial manipulation evaluation with **SO100+X500**. One repository contains the simulator client and the plain starVLA inference server. They run in **separate Python environments**, usually on different machines.

| Directory | Runs on | Purpose |
|---|---|---|
| `client/` | Linux workstation with an RTX GPU | Isaac Sim, ROS transport, teleport navigation, SO100 manipulation, recording and metrics |
| `server/` | CUDA inference server | QwenPI / QwenOFT / QwenFAST / vanilla QwenGR00T and grounding/correction services |
| `deploy/` | Client host | Isaac container creation, ROS bridge build and Fast DDS configuration |

Only evaluation and ordinary baseline inference are included. This release excludes data collection, annotation/generation tools, training, DAgger, AeroExec extensions and FlyGripper robot models/controllers. Scene/robot/evaluation assets and weights are installed separately; the source checkout does not contain a downloadable asset pack yet.

## 1. Client: simulator and host environment

### 1.1 Tested versions and GPU requirements

The tested client uses Ubuntu 20.04 x86_64, ROS 1 Noetic, Python 3.10 and Isaac Sim **5.1.0** in Docker. Isaac publishes ROS 2 Jazzy messages; the separate bridge converts standard image/odometry messages to ROS 1. The host does **not** need a second ROS 2 installation, Isaac Lab, PX4, Gazebo or a flight PD policy. Prepared scene USDs are supplied as assets; no 3DGS training or scene-reconstruction pipeline is needed for evaluation. Navigation uses teleport.

An RTX-capable NVIDIA GPU is required for rendering; the simulator test host has an RTX 3080 with 20 GiB. A6000 inference servers run the model separately. Check the [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) and its compatibility checker for your GPU/driver combination.

For explicit fresh-host commands, see [Docker/GPU runtime setup](docs/system_setup.md). Install Docker Engine and NVIDIA Container Toolkit using the [official container installation guide](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html). Verify GPU access before configuring CrossFly:

```bash
nvidia-smi
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
docker pull nvcr.io/nvidia/isaac-sim:5.1.0
```

Allow your user to run Docker, then log in again after changing group membership. The setup below runs headless and does not require X11 or a desktop viewer. By creating the container with `ACCEPT_EULA=Y`, you accept NVIDIA's image license.

### 1.2 ROS Noetic and client Python

On Ubuntu 20.04, install ROS Noetic following the [ROS installation instructions](https://wiki.ros.org/noetic/Installation/Ubuntu). Configure the ROS repository and install the required packages:

```bash
sudo apt-get update
sudo apt-get install -y curl gnupg lsb-release
curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | \
  sudo gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" | \
  sudo tee /etc/apt/sources.list.d/ros1.list
sudo apt-get update
sudo apt-get install -y ros-noetic-ros-base ros-noetic-sensor-msgs \
  ros-noetic-nav-msgs ros-noetic-geometry-msgs ros-noetic-tf2-msgs \
  ffmpeg build-essential python3-dev
source /opt/ros/noetic/setup.bash
```

Use Python 3.10+ for CrossFly, even though Ubuntu 20.04's system Python is 3.8. For example, create a Python 3.10 Conda environment or use an installed Python 3.10 interpreter:

```bash
# Run from the repository root; use the same root in later commands.
python3.10 -m venv .venv-client
source .venv-client/bin/activate
python -m pip install -e ./client usd-core
source client/backend/ros1_env.sh
python -c 'import rospy; from sensor_msgs.msg import Image; import benchmark_eval'
python -m unittest discover -s client/tests -v
```

An optional `CROSSFLY_ROS_WS_SETUP` selects an additional message workspace; the released relative-navigation path uses standard ROS messages and needs no private collection workspace. For package mirrors, pass your index explicitly, e.g. `pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple -e ./client usd-core`.

### 1.3 Build the ROS 2 ↔ ROS 1 bridge

The runtime expects the public [Jazzy/Noetic bridge builder](https://github.com/TommyChangUMD/ros-jazzy-ros1-bridge-builder), including `/opt/ros/noetic`, `/opt/ros/jazzy` and `/ros-jazzy-ros1-bridge/install`. Build it once:

```bash
CROSSFLY_BRIDGE_JOBS=4 bash deploy/build_ros_bridge.sh
# Check the bridge image without starting a ROS master:
docker run --rm crossfly-ros-bridge:jazzy-noetic bash -lc \
  'source /opt/ros/noetic/setup.bash && source /opt/ros/jazzy/setup.bash && source /ros-jazzy-ros1-bridge/install/local_setup.bash && ros2 run ros1_bridge dynamic_bridge --print-pairs'
```

For an offline source cache, set `CROSSFLY_BRIDGE_SOURCE` to a complete upstream checkout including its `custom_msgs` submodule. The build accepts this directory without another clone. For the bridge core repository itself, `CROSSFLY_BRIDGE_CORE_SOURCE` can point to a cached `smith-doug/ros1_bridge` checkout on `action_bridge_humble`; it is copied into the build context instead of fetched during the Docker build. GPU images and source/package caches can be transferred from a connected machine.

`deploy/fastdds.xml` selects UDP transport for discovery across the two containers. The evaluator starts its own ROS master and bridge; do not start a second copy for the same episode. Keep `ROS_DOMAIN_ID`, `ROS_MASTER_URI` and the DDS profile consistent. The example uses domain 49 and ROS master port 11341.

### 1.4 Create a clean Isaac Sim container

```bash
export CROSSFLY_ISAACSIM_CONTAINER=isaac-sim-crossfly
bash deploy/create_isaac_container.sh
docker exec "$CROSSFLY_ISAACSIM_CONTAINER" /isaac-sim/python.sh \
  -c 'import torch, numpy; print(torch.__version__, numpy.__version__)'
```

The first Kit launch can take several minutes while shaders are compiled; subsequent runs reuse the mounted cache. The script creates a persistent container with GPU access, host networking, shared IPC, the repository mounted at `/workspace/CrossFly`, an explicit DDS profile and separate shader/log caches under `cache/`. It does not mount another source repository or start Kit. The evaluator enables `isaacsim.code_editor.vscode` and configures its localhost execution port explicitly at launch. `isaacsim.ros2.bridge` supplies Isaac's bundled Jazzy runtime.

The host Python environment and Isaac's bundled Python are different environments. Install client packages on the host; do not install the inference package into Kit's Python. The clean container should be running before starting an episode:

```bash
docker start "$CROSSFLY_ISAACSIM_CONTAINER"  # for an existing stopped container
```

### 1.5 Assets and local client configuration

Install the external evaluation asset pack in `client/assets/`:

```text
client/assets/
  x500_so100/{usd,urdf,...}
  sensors/Intel/RealSense/rsd455.usd  # plus its referenced files
  Materials/                       # sensor USD/MDL material dependencies
  scenes/SCENE/{prepared_scene.usda,3dgs.ply,...}
  evaluation/SCENE/TRAJECTORY/trajectory.json
```

Only the SO100+X500 body is supported. Prepared scenes must not embed a legacy drone or its camera/control graphs. The runtime creates the body and camera graphs. See [asset layout](client/assets/README.md) and [trajectory schema](client/docs/data_format.md).

Copy `client/.env.example` to `client/.env`. Set host paths to the **client subdirectory** and container paths to `/workspace/CrossFly/client`:

```bash
export CROSSFLY_ROOT=/absolute/path/to/CrossFly/client
export CROSSFLY_CONTAINER_ROOT=/workspace/CrossFly/client
export CROSSFLY_ISAACSIM_CONTAINER=isaac-sim-crossfly
export CROSSFLY_SCENE_USD=${CROSSFLY_ROOT}/assets/scenes/SCENE/prepared_scene.usda
export CROSSFLY_SCENE_PLY=${CROSSFLY_ROOT}/assets/scenes/SCENE/3dgs.ply
export CROSSFLY_CAMERA_USD=/workspace/CrossFly/client/assets/sensors/Intel/RealSense/rsd455.usd
export BENCHMARK_FASTDDS_XML=${CROSSFLY_ROOT}/../deploy/fastdds.xml
export BENCHMARK_ROS1_BRIDGE_IMAGE=crossfly-ros-bridge:jazzy-noetic
```

Every reference inside `prepared_scene.usda` must resolve in the container. Host-only absolute symlinks are not mounts. Copy complete asset directories, including textures and material references. The RealSense USD references `../../../Materials/`; retain that directory under `client/assets/Materials/` rather than copying only `rsd455.usd`. Output/request files must stay beneath `CROSSFLY_ROOT` so host and simulator share the same files.

## 2. Server: plain starVLA inference

Use Python 3.11 on the inference machine, clone the **same repository**, and install only the server component:

```bash
python3.11 -m venv .venv-server
source .venv-server/bin/activate
python -m pip install -e ./server
python -m pip check
```

The package pins PyTorch 2.6, torchvision 0.21, Transformers 4.57, Accelerate 1.5.2 and Diffusers 0.39. It does not require Isaac Sim or ROS. Model weights are external: [CrossFly weights](https://www.modelscope.cn/datasets/mikegoblin/crossweight).

For the tested QwenOFT example, use `qwen25_oft_easy20x20_padding_step3000`, `checkpoints/steps_3000_pytorch_model.pt`, `norm_stats_ego_subtask.json` and Qwen2.5-VL-3B-Instruct. Export its inference config and edit a local server YAML:

```bash
python server/scripts/export_inference_config.py \
  --source /path/to/weights/config.yaml --output server/configs/oft.model.local.yaml
cp server/configs/qwenoft.server.example.yaml server/configs/oft.server.local.yaml
# Edit model_config, checkpoint, norm_stats and base_vlm in oft.server.local.yaml.
CUDA_VISIBLE_DEVICES=0 python -m crossfly_policies.serve_crossfly_qwenoft \
  --server_yaml server/configs/oft.server.local.yaml --host 0.0.0.0 --port 8111
```

The checkpoint must use `route_subtask` and `direct_l1`. The older `oft_continuous_subtask_input_only_step5000_20260925` is not compatible with this server example. See [server instructions](server/README.md) for QwenPI, QwenFAST, vanilla QwenGR00T and manipulation services.

The client connects to `ws://SERVER_IP:8111`. Alternatively, keep the server bound to localhost and use SSH forwarding from the client:

```bash
ssh -N -L 8111:127.0.0.1:8111 USER@SERVER
```

## 3. Verify navigation first

On the client, with the model server ready:

```bash
source .venv-client/bin/activate
source client/.env
source client/backend/ros1_env.sh
cd client
python scripts/launch_relative_episode.py \
  --source-manifest configs/source_manifest.example.json \
  --trajectory assets/evaluation/SCENE/TRAJECTORY/trajectory.json \
  --calibration configs/so100_x500_calibration.json \
  --task nav --history-mode segment_history \
  --vla ws://127.0.0.1:8111 --max-steps 20 \
  --output "$CROSSFLY_ROOT/results/nav_001"
```

Expected artifacts include `runtime/stage_status.json`, `client/server_metadata.json`, `client/action_*.npy`, RGB recordings and `relative_metrics.json`. An unsuccessful model trajectory still produces failure metrics. A normally scored episode returns exit code 0 even when the model task fails, so a campaign continues; startup, missing/incomplete results, recording and cleanup errors return nonzero. Infrastructure readiness alone is not task success.

## 4. Enable aerial manipulation

Keep the same simulator/client environment and SO100+X500 body. Start the separate GroundingPI and depth-residual correction services using [grounding/correction setup](docs/grounding_setup.md). GroundingPI uses its own upstream Transformers environment; do not mix it into the VLA environment. Native GroundingPI uses port 8136 and a 256-token generation budget, its adapter uses 8137, and correction uses 8138. Forward these endpoints to the client if needed.

Install the independent **cuRobo v2** planner environment inside the simulator container, as detailed in [cuRobo setup](docs/curobo_setup.md). Set `X500_CUROBO_PYTHON` to its container-visible interpreter. The evaluator starts the ROS/mailbox service and executes the public worker itself. No HTTP planner is assumed unless `X500_CUROBO_URL` is explicitly set.

From `client/`, change `--task nav` to `--task aerialmanip` and add:

```bash
--manipulation-approach calibrated_teleport \
--grounding http://127.0.0.1:8137/predict \
--correction http://127.0.0.1:8138/predict \
--placement-threshold 0.75
```

The protocol is MANIP → grounding bbox → same-pose mesh depth → correction for pick / raw backprojection for place → cuRobo → evaluator grasp/release checks. See [protocol](client/docs/protocol.md) and [metrics](client/docs/metrics.md).

## 5. Campaigns, metrics and deployment checks

[Client instructions](client/README.md#multiple-episodes-without-restarting-each-trajectory) describe scene-grouped campaigns that reuse one simulator session per scene. Four manipulation stage SRs use the scheduled test-set size as denominator. Pick IRR is reported separately.

```bash
# From repository root:
python scripts/check_release.py
# From client/:
python scripts/score.py --episode results/episode_001 --trajectory PATH/trajectory.json
python scripts/summarize.py --episodes results/episode_001 results/episode_002 --total 47 --output results/summary.json
```

See [fresh-deployment results](docs/deployment_validation.md) for exactly what has been executed. Troubleshooting:

- **Execution socket unavailable:** verify Kit logs at `/tmp/benchmark_collect_isaacsim.log` in the selected container; the launcher explicitly configures port 8228. Avoid two Kit apps sharing that port.
- **No RGB/depth:** verify matching DDS domain/profile, ROS bridge logs, and camera asset references. RGB is `/x500_camera/image/rgb/raw`; aligned depth and CameraInfo share its render-product timestamp.
- **Missing asset:** check the path with `docker exec CONTAINER test -f CONTAINER_PATH`; a host path alone is insufficient.
- **cuRobo import/API error:** use the v2 API and the independent environment described below, not a v1 `MotionGen` installation.

## Installation references

[BEHAVIOR/OmniGibson installation](https://behavior.stanford.edu/getting_started/installation) documents simulator/GPU requirements and a setup workflow. [EmbodiedBench](https://github.com/EmbodiedBench/EmbodiedBench#%EF%B8%8F-installation) separates simulator environments and headless verification. CrossFly follows the same principle: specify dependencies, container mounts, assets, transport and an executable smoke test, rather than assume an already configured simulator.

See [third-party notices](THIRD_PARTY_NOTICES.md). Each component retains its upstream licenses.
