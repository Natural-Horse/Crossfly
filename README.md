# CrossFly

**Benchmarking Interaction-Oriented Aerial Mobility across Heterogeneous Environments**

[Paper](https://arxiv.org/abs/2610.18381) | [PDF](https://arxiv.org/pdf/2610.18381)

CrossFly benchmarks long-horizon, interaction-oriented aerial mobility across indoor, outdoor, and indoor–outdoor environments. It contains 15K trajectories across more than 20 reconstructed scenes and introduces **Interaction Readiness Rate (IRR)** to evaluate whether an agent reaches a state suitable for downstream interaction.

This repository provides simulation, evaluation and CrossFly-Agent policy serving. The MANIP token marks stage completion; no downstream robot operation is executed.

## Installation

Clone this repository on both machines and run commands from its root unless stated otherwise:

```bash
git clone https://github.com/Natural-Horse/Crossfly.git CrossFly
cd CrossFly
```

Client and server use separate Python environments and may run on different machines:

| Machine | Install and run | Required files |
| --- | --- | --- |
| Client | Isaac Sim, ROS, bridge and benchmark evaluator | Scene, robot, RGB camera and evaluation trajectories |
| Server | Policy model and WebSocket server | Checkpoint, inference config, normalization statistics and base VLM |

Install only `./client` on the client and only `./server` on the server. The server does not need Isaac Sim or ROS. Communication uses a WebSocket connection; the machines do not need a shared filesystem.

### Client

#### 1. Install Docker and Isaac Sim

On Ubuntu 20.04, install [Docker and NVIDIA Container Toolkit](docs/system_setup.md), then pull Isaac Sim 5.1.0:

```bash
nvidia-smi
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
docker pull nvcr.io/nvidia/isaac-sim:5.1.0
```

#### 2. Install ROS and the client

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

Install [uv](https://docs.astral.sh/uv/) if it is not already available, then create the client environment. uv downloads Python 3.10, which is not included in a standard Ubuntu 20.04 installation:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.10 --seed .venv-client
source .venv-client/bin/activate
python -m pip install -e ./client usd-core
source client/backend/ros1_env.sh
python -c 'import rospy; from sensor_msgs.msg import Image; import benchmark_eval'
python -m unittest discover -s client/tests -v
```

#### 3. Build the ROS bridge

```bash
CROSSFLY_BRIDGE_JOBS=4 bash deploy/build_ros_bridge.sh
# Check the bridge image without starting a ROS master:
docker run --rm crossfly-ros-bridge:jazzy-noetic bash -lc \
  'source /opt/ros/noetic/setup.bash && source /opt/ros/jazzy/setup.bash && source /ros-jazzy-ros1-bridge/install/local_setup.bash && ros2 run ros1_bridge dynamic_bridge --print-pairs'
```

The evaluator starts ROS and the bridge automatically. The default configuration uses ROS domain 49 and master port 11341.

#### 4. Create the Isaac Sim container

```bash
export CROSSFLY_ISAACSIM_CONTAINER=isaac-sim-crossfly
bash deploy/create_isaac_container.sh
docker exec "$CROSSFLY_ISAACSIM_CONTAINER" /isaac-sim/python.sh \
  -c 'import torch, numpy; print(torch.__version__, numpy.__version__)'
```

The repository is mounted at `/workspace/CrossFly`. The first launch takes longer while shaders compile; subsequent runs use the saved cache. To restart an existing container:

```bash
docker start "$CROSSFLY_ISAACSIM_CONTAINER"
```

#### 5. Configure assets

Download the two released scenes, `yingzhouyuan_delete_float` and `yinluyuan_delete_float`, from [CrossFly scenes on ModelScope](https://modelscope.cn/datasets/NaturalHorse/Crossfly_scenes). Run from the repository root:

```bash
curl -fL --retry 3 -o crossfly_scenes.tar.gz \
  https://modelscope.cn/datasets/NaturalHorse/Crossfly_scenes/resolve/master/crossfly_scenes.tar.gz
curl -fL --retry 3 -o crossfly_scenes.tar.gz.sha256 \
  https://modelscope.cn/datasets/NaturalHorse/Crossfly_scenes/resolve/master/crossfly_scenes.tar.gz.sha256
sha256sum -c crossfly_scenes.tar.gz.sha256
mkdir -p client/assets
tar -xzf crossfly_scenes.tar.gz -C client/assets
```

The archive extracts to `client/assets/scenes/`. It does not include the robot, RGB camera/materials or evaluation trajectories. **Download links for those three asset groups are not yet provided in this repository; obtain them before running an episode.** Place them in `client/assets/` as shown below.

```text
client/assets/
  x500_so100/usd/                  # robot USD, configuration layers and meshes
  sensors/Intel/RealSense/rsd455.usd  # plus its referenced files
  Materials/                       # sensor USD/MDL material dependencies
  scenes/SCENE/{prepared_scene.usda,3dgs.ply,...}
  evaluation/SCENE/TRAJECTORY/trajectory.json
```

See [asset layout](client/assets/README.md) and [trajectory format](client/docs/data_format.md) for details.

Copy the environment template and edit `CROSSFLY_SCENE` and `CROSSFLY_VLA_URL` in `client/.env`:

```bash
cp client/.env.example client/.env
# Choose yingzhouyuan_delete_float or yinluyuan_delete_float.
# For a direct connection, set CROSSFLY_VLA_URL=ws://SERVER_IP:8111.
source client/.env
```

`CROSSFLY_ROOT` is resolved automatically to the client directory. Container paths use `/workspace/CrossFly/client`. The defaults match `deploy/create_isaac_container.sh`; update the container name if you chose another one.

Check that the host files and their container paths exist:

```bash
test -f "$CROSSFLY_SCENE_USD"
test -f "$CROSSFLY_SCENE_PLY"
test -f "$CROSSFLY_ROOT/assets/x500_so100/usd/official_x500_so100_aerial_manipulator.usd"
docker exec "$CROSSFLY_ISAACSIM_CONTAINER" test -f "$CROSSFLY_CAMERA_USD"
docker exec "$CROSSFLY_ISAACSIM_CONTAINER" test -f \
  "$CROSSFLY_CONTAINER_ROOT/assets/scenes/$CROSSFLY_SCENE/prepared_scene.usda"
```

Keep referenced textures and materials with their USD files. In particular, `rsd455.usd` requires `client/assets/Materials/`. Scene references must resolve inside the container, and results must be saved under `CROSSFLY_ROOT`.

The released scenes contain the environment and task objects; the evaluator adds the X500 robot. Keep each complete scene directory together. The client selects the scene's canonical Gaussian rotation automatically, including the 180° rotation for `yinluyuan_delete_float`; leave `SCENE_GAUSS_ROTATE` unset unless supplying the same canonical value. Use evaluation trajectories matching the selected scene.

The larger `yinluyuan_delete_float` scene uses substantial system RAM. On a 32 GiB host, close other Isaac Sim sessions before loading it; concurrent simulator instances exhausted system RAM during our loading check.

### Server

On the inference machine, install uv and create a separate Python 3.11 environment:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.11 --seed .venv-server
source .venv-server/bin/activate
python -m pip install -e ./server
python -m pip check
```

Download the checkpoint from [CrossFly weights](https://www.modelscope.cn/datasets/mikegoblin/crossweight) and its matching base VLM.

The QwenOFT example below uses `qwen25_oft_easy20x20_padding_step3000/checkpoints/steps_3000_pytorch_model.pt`, `norm_stats_ego_subtask.json` and Qwen2.5-VL-3B-Instruct. Export the model config and set the paths in the server YAML:

```bash
python server/scripts/export_inference_config.py \
  --source /path/to/weights/config.yaml --output server/configs/oft.model.local.yaml
cp server/configs/qwenoft.server.example.yaml server/configs/oft.server.local.yaml
# Set absolute model_config, checkpoint, norm_stats and base_vlm paths in oft.server.local.yaml.
python -m crossfly_policies.serve_crossfly_qwenoft \
  --server_yaml server/configs/oft.server.local.yaml --preflight
CUDA_VISIBLE_DEVICES=0 python -m crossfly_policies.serve_crossfly_qwenoft \
  --server_yaml server/configs/oft.server.local.yaml --host 0.0.0.0 --port 8111
```

This QwenOFT example requires `route_subtask` and `direct_l1`. See [server setup](server/README.md) for QwenPI, QwenFAST and QwenGR00T.

Set `CROSSFLY_VLA_URL=ws://SERVER_IP:8111` in the client's `.env` for a direct connection. Alternatively, start the server with `--host 127.0.0.1`, keep the client's URL at `ws://127.0.0.1:8111`, and run SSH forwarding in a separate client terminal:

```bash
ssh -N -L 8111:127.0.0.1:8111 USER@SERVER
```

## Evaluation

### Run an episode

On the client, with the model server ready:

```bash
source .venv-client/bin/activate
source client/.env
source client/backend/ros1_env.sh
cd client
export TRAJECTORY="assets/evaluation/$CROSSFLY_SCENE/TRAJECTORY_ID/trajectory.json"
# Set TRAJECTORY to a real annotation file matching CROSSFLY_SCENE.
test -f "$TRAJECTORY"
python scripts/launch_relative_episode.py \
  --source-manifest configs/source_manifest.example.json \
  --trajectory "$TRAJECTORY" \
  --calibration configs/so100_x500_calibration.json \
  --task nav --history-mode segment_history \
  --vla "$CROSSFLY_VLA_URL" --max-steps 100 \
  --output "$CROSSFLY_ROOT/results/episode_001"
```

Results, action predictions and RGB recordings are saved to the output directory. The model's MANIP token records the stage-end pose and advances to the next stage. See [evaluation workflow](docs/evaluation.md) for output files and scoring.

### Batch evaluation

Create a campaign manifest using `client/configs/campaign.example.json`, then run from `client/`:

```bash
python scripts/run_campaign.py --manifest configs/campaign.local.json \
  --output results/campaign_001
```

Trajectories in the same scene share one simulator session. See [evaluation workflow](docs/evaluation.md) for split selection and manifest configuration.

### Metrics

From `client/`:

```bash
python scripts/score.py --episode results/episode_001 --trajectory "$TRAJECTORY"
python scripts/summarize.py --episodes results/episode_001 results/episode_002 \
  --total 47 --output results/summary.json
```

Replace the episode paths and `--total` with the evaluated run and scheduled split size. Stage SRs use the scheduled split size as their denominator. See [metric definitions](client/docs/metrics.md) for the two stages and IRR_pick.

## Fine-tuning

Follow [fine-tuning with starVLA](docs/finetuning.md) to train a baseline in the upstream framework and evaluate its checkpoint in CrossFly.

## Troubleshooting

- **Cannot connect to Isaac Sim:** check `/tmp/benchmark_collect_isaacsim.log` inside the container. The execution service uses port 8228.
- **No camera images:** check the ROS bridge logs, DDS configuration and camera asset references.
- **Missing assets:** check the path inside the container with `docker exec CONTAINER test -f PATH`.

## Citation

If you use CrossFly in your research, please cite:

```bibtex
@article{duan2026crossfly,
  title={Benchmarking Interaction-Oriented Aerial Mobility across Heterogeneous Environments},
  author={Duan, Zhibo and Kong, Hanlin and Ma, Tianran and Wu, Yuze and Xu, Yuxuan and Hoi, Kenghou and Xie, Changheng and Zhou, Xin and Gao, Jianzhe and Gao, Fei and Wang, Wenguan},
  journal={arXiv preprint arXiv:2610.18381},
  year={2026}
}
```

## Acknowledgements

CrossFly uses [Isaac Sim](https://developer.nvidia.com/isaac/sim), [starVLA](https://github.com/starVLA/starVLA) and the [ROS bridge builder](https://github.com/TommyChangUMD/ros-jazzy-ros1-bridge-builder). See [third-party notices](THIRD_PARTY_NOTICES.md) for licenses.
