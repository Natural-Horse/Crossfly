# CrossFly

**Benchmarking Interaction-Oriented Aerial Mobility across Heterogeneous Environments**

[Paper](https://arxiv.org/abs/2610.18381) | [PDF](https://arxiv.org/pdf/2610.18381)

CrossFly benchmarks long-horizon, interaction-oriented aerial mobility across indoor, outdoor, and indoor–outdoor environments. It contains 15K trajectories across more than 20 reconstructed scenes and introduces **Interaction Readiness Rate (IRR)** to evaluate whether navigation brings an agent to a state suitable for downstream interaction.

This repository provides the simulation and evaluation code, CrossFly-Agent policy serving, and a downstream aerial manipulation evaluation pipeline.

## Installation

Run the following commands from the repository root. Configure the simulator on the client machine and the model server on the inference machine.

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

Create the client environment with Python 3.10:

```bash
python3.10 -m venv .venv-client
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

The archive extracts to `client/assets/scenes/`. Robot, sensor/material and evaluation trajectory assets are supplied separately; place them in `client/assets/` as shown below.

```text
client/assets/
  x500_so100/{usd,urdf,...}
  sensors/Intel/RealSense/rsd455.usd  # plus its referenced files
  Materials/                       # sensor USD/MDL material dependencies
  scenes/SCENE/{prepared_scene.usda,3dgs.ply,...}
  evaluation/SCENE/TRAJECTORY/trajectory.json
```

See [asset layout](client/assets/README.md) and [trajectory format](client/docs/data_format.md) for details.

Copy `client/.env.example` to `client/.env`. Set host paths to the **client subdirectory** and container paths to `/workspace/CrossFly/client`:

```bash
cp client/.env.example client/.env
# Set the following paths in client/.env.
export CROSSFLY_ROOT=/absolute/path/to/CrossFly/client
export CROSSFLY_CONTAINER_ROOT=/workspace/CrossFly/client
export CROSSFLY_ISAACSIM_CONTAINER=isaac-sim-crossfly
export SCENE=yingzhouyuan_delete_float  # or yinluyuan_delete_float
export CROSSFLY_SCENE_USD=${CROSSFLY_ROOT}/assets/scenes/${SCENE}/prepared_scene.usda
export CROSSFLY_SCENE_PLY=${CROSSFLY_ROOT}/assets/scenes/${SCENE}/3dgs.ply
export CROSSFLY_CAMERA_USD=/workspace/CrossFly/client/assets/sensors/Intel/RealSense/rsd455.usd
export BENCHMARK_FASTDDS_XML=${CROSSFLY_ROOT}/../deploy/fastdds.xml
export BENCHMARK_ROS1_BRIDGE_IMAGE=crossfly-ros-bridge:jazzy-noetic
```

Keep referenced textures and materials with their USD files. In particular, `rsd455.usd` requires `client/assets/Materials/`. Scene references must resolve inside the container, and results must be saved under `CROSSFLY_ROOT`.

The released scenes contain the environment and task objects; the evaluator adds the X500 robot. Keep each complete scene directory together. The client selects the scene's canonical Gaussian rotation automatically, including the 180° rotation for `yinluyuan_delete_float`; leave `SCENE_GAUSS_ROTATE` unset unless supplying the same canonical value. Use evaluation trajectories matching the selected scene.

The larger `yinluyuan_delete_float` scene uses substantial system RAM. On a 32 GiB host, close other Isaac Sim sessions before loading it; concurrent simulator instances exhausted system RAM during our loading check.

### Server

On the inference machine, create a Python 3.11 environment:

```bash
python3.11 -m venv .venv-server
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
# Edit model_config, checkpoint, norm_stats and base_vlm in oft.server.local.yaml.
CUDA_VISIBLE_DEVICES=0 python -m crossfly_policies.serve_crossfly_qwenoft \
  --server_yaml server/configs/oft.server.local.yaml --host 0.0.0.0 --port 8111
```

This QwenOFT example requires `route_subtask` and `direct_l1`. See [server setup](server/README.md) for QwenPI, QwenFAST and QwenGR00T.

The client connects to `ws://SERVER_IP:8111`. Alternatively, keep the server bound to localhost and use SSH forwarding from the client:

```bash
ssh -N -L 8111:127.0.0.1:8111 USER@SERVER
```

## Evaluation

### Navigation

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

Results, action predictions and RGB recordings are saved to the output directory. See [evaluation workflow](docs/evaluation.md) for output files and scoring.

### Aerial manipulation

1. Start [GroundingPI and the correction server](docs/grounding_setup.md).
2. Install [cuRobo](docs/curobo_setup.md) in the simulator container and set `X500_CUROBO_PYTHON` in `client/.env`.

From `client/`, change `--task nav` to `--task aerialmanip` and add:

```bash
--manipulation-approach calibrated_teleport \
--grounding http://127.0.0.1:8137/predict \
--correction http://127.0.0.1:8138/predict \
--placement-threshold 0.75
```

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
python scripts/score.py --episode results/episode_001 \
  --trajectory assets/evaluation/SCENE/TRAJECTORY/trajectory.json \
  --placement-threshold 0.75
python scripts/summarize.py --episodes results/episode_001 results/episode_002 \
  --total 47 --output results/summary.json
```

Replace the episode paths and `--total` with the evaluated run and scheduled split size. Stage SRs and full-task SR use the full split as their denominator. See [metric definitions](client/docs/metrics.md) for navigation, grasp, placement and IRR_pick.

## Fine-tuning

Follow [fine-tuning with starVLA](docs/finetuning.md) to train a baseline in the upstream framework and evaluate its checkpoint in CrossFly.

## Troubleshooting

- **Cannot connect to Isaac Sim:** check `/tmp/benchmark_collect_isaacsim.log` inside the container. The execution service uses port 8228.
- **No camera images:** check the ROS bridge logs, DDS configuration and camera asset references.
- **Missing assets:** check the path inside the container with `docker exec CONTAINER test -f PATH`.
- **cuRobo import errors:** follow [cuRobo setup](docs/curobo_setup.md); the planner uses the v2 API.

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

CrossFly uses [Isaac Sim](https://developer.nvidia.com/isaac/sim), [starVLA](https://github.com/starVLA/starVLA), [GroundingPI](https://github.com/groundingpi/GroundingPI), [cuRobo](https://github.com/NVlabs/curobo) and the [ROS bridge builder](https://github.com/TommyChangUMD/ros-jazzy-ros1-bridge-builder). See [third-party notices](THIRD_PARTY_NOTICES.md) for licenses.
