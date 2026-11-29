# CrossFly client

This is the simulator/evaluator component of the single CrossFly repository. For complete client and server installation, start with the [root README](../README.md). Commands below run from `client/`.

Evaluation runtime for CrossFly visual navigation and aerial manipulation using **SO100+X500 only**. Policies run in a separate process and connect through the documented observation/action protocol. QwenPI, QwenOFT and QwenFAST connect through separate starVLA policy servers.

This repository contains the evaluator, simulator/controller runtime, scoring and public split identifiers. Task collection, annotation UI, dataset generation and model training are not part of this distribution.

## Installation

Use Linux and Python 3.10+ (the reference host uses Python 3.11). Install NVIDIA Isaac Sim 5.1, Docker with NVIDIA GPU support, FFmpeg, ROS 1 Noetic and a ROS 2 Jazzy/ROS 1 image bridge separately. Run the Isaac Sim container with host networking and mount the entire CrossFly root at `CROSSFLY_CONTAINER_ROOT`; the host and container must share the episode request/result files. The Isaac Sim Code Editor execution service must listen on port 8228. The existing bridge launcher expects a bridge image supplied by the deployment; configure `BENCHMARK_ROS1_BRIDGE_IMAGE` and `BENCHMARK_FASTDDS_XML` accordingly.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
# Host-side OpenUSD geometry tests and asset inspection:
python -m pip install usd-core
python -m unittest discover -s tests -v
python scripts/check_release.py
```

GPU model dependencies are installed in the `server/` component in its own Python environment. No private source checkout is required. `backend/ros1_env.sh` loads the public ROS installation; an optional message workspace can be selected with `CROSSFLY_ROS_WS_SETUP`.

## Assets and test annotations

Obtain the evaluation asset/data pack separately; see [asset layout](assets/README.md) and [trajectory schema](docs/data_format.md). This source release does not yet include a downloadable scene/robot/data asset pack. Put robot assets in `assets/x500_so100/` and scenes under `assets/scenes/`. Assets and textures must also be visible inside the Isaac Sim container, mounted at the same relative locations beneath `/workspace/CrossFly`.

The IDs in `splits/navigation/` identify the frozen mixed52 navigation split. `splits/aerialmanip/seen47.json` and `unseen47.json` identify the current manipulation subsets. Counts and task grouping are explicit in each file. These files contain evaluation selections, not training examples or a data-generation pipeline.

Asset symlinks must resolve **inside the container**, not just on the host. Prefer copying the asset pack into this repository. Absolute host-only symlinks are not container mounts. The prepared USD must reference container-visible assets.

## Run one episode

Start the compatible policy, grounding and correction services as described in [server setup](../server/README.md). For aerial manipulation, configure the independent cuRobo interpreter as described below. Copy `.env.example` to a local `.env`, fill the deployment paths, then:

```bash
source .venv/bin/activate
source .env
source backend/ros1_env.sh
python scripts/launch_relative_episode.py \
  --source-manifest configs/source_manifest.example.json \
  --trajectory assets/evaluation/SCENE/TRAJECTORY/trajectory.json \
  --calibration configs/so100_x500_calibration.json \
  --task aerialmanip --history-mode segment_history \
  --manipulation-approach calibrated_teleport \
  --vla ws://127.0.0.1:8111 \
  --grounding http://127.0.0.1:8137/predict \
  --correction http://127.0.0.1:8138/predict \
  --placement-threshold 0.75 \
  --output "$CROSSFLY_ROOT/results/episode_001"
```

To run navigation without grasp/place, use `--task nav`. The current relative-navigation entrypoint still uses SO100+X500 and the selected policy's observation/history protocol. Choose the matching QwenPI/QwenOFT/QwenFAST endpoint. See [protocol](docs/protocol.md).

The source manifest holds evaluator-only scene and runtime configuration. `${VARIABLE}` placeholders expand from the host environment. The trajectory supplies target identity and GT only to the evaluator. Policy requests contain images, instruction, semantic targets and holding state; client-side subtask progress is explicitly evaluator-assisted and documented.

## Multiple episodes without restarting each trajectory

Create an explicit manifest following `configs/campaign.example.json`. Paths resolve relative to the manifest. All episode outputs must be inside the mounted CrossFly root. Review commands with `--dry-run`, then run:

```bash
python scripts/run_campaign.py --manifest YOUR_CAMPAIGN.json --output results/campaign --dry-run
python scripts/run_campaign.py --manifest YOUR_CAMPAIGN.json --output results/campaign
```

Episodes are grouped by scene. A scene session owns one Isaac Sim process; per-trajectory reset updates the robot, target and controller state. The process stops at the last episode in each scene. Existing attempt directories are never overwritten. Completed task failures are recorded and the campaign continues. Infrastructure errors stop the campaign.

## Scoring

```bash
python scripts/score.py --episode results/episode_001 --trajectory PATH/trajectory.json --placement-threshold 0.75
python scripts/summarize.py --episodes results/episode_001 results/episode_002 --total 47 --output results/summary.json
```

Four stage SRs and full task SR use the scheduled test-set size as denominator. IRR_pick conditions on pick-navigation success. [Exact metric definitions](docs/metrics.md) distinguish the first-MANIP navigation snapshot from the later arm/base approach and distinguish mesh center from the USD root.

## Source layout

- `src/benchmark_eval/`: clients, runtime and evaluator metrics.
- `src/benchmark_eval/infrastructure/`: standalone scene/process management extracted for evaluation.
- `src/benchmark_common/`: shared schema and IO utilities.
- `backend/`: X500/SO100 runtime and cuRobo planner integration.
- `scripts/`: episode/campaign execution, scoring and validation.
- `configs/`, `splits/`, `tests/`: portable configuration, split IDs and protocol tests.

The compatibility namespace `benchmark_eval` and established environment keys are retained. No old repository Git history is included. See [validation scope](docs/validation.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

## cuRobo runtime for aerial manipulation

Install cuRobo and its CUDA dependencies in a separate Python environment **inside the Isaac Sim container**, and set `X500_CUROBO_PYTHON` to that container-visible interpreter before starting an episode. The evaluator starts its own ROS/mailbox planner bridge; do not launch a second bridge manually. It executes the public `backend/x500_eval_assisted_arm_plan.py` worker using that interpreter.

The tested planner API is `nvidia-curobo 0.0.0+archive.20260929.5c3a13e`, exposing `curobo.motion_planner.MotionPlanner`, `MotionPlannerCfg` and `curobo.types.GoalToolPose`. cuRobo releases exposing only `curobo.wrap.reacher.motion_gen.MotionGen` use a different API. Validate the installed environment:

```bash
docker exec "$CROSSFLY_ISAACSIM_CONTAINER" "$X500_CUROBO_PYTHON" -c \
  'import torch; from curobo.motion_planner import MotionPlanner, MotionPlannerCfg; from curobo.types import GoalToolPose; assert torch.cuda.is_available()'
```

Navigation-only episodes do not invoke cuRobo. An external HTTP planner is optional: setting `X500_CUROBO_URL` selects it instead of the local worker. Its robot-only request contract is implemented in `backend/x500_grasp_service.py`.

The released controller uses teleport navigation. The robot asset pack must contain only SO100+X500; prepared scenes must not embed another drone model. The shared runtime base contains state, camera and articulation utilities; the former state-based grasp policy and robot-specific legacy controllers are excluded.
