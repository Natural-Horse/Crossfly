# Validation scope

## Independent deployment (2026-11-28)

The exported evaluator was copied to a new directory on a second simulator host and installed into a fresh Python 3.10 virtual environment. The original evaluator/collection Python packages were not installed in that environment. Existing Isaac Sim 5.1, ROS Noetic, bridge image and asset files supplied the external runtime dependencies.

All 36 unit tests passed, including the OpenUSD tests and regression checks that the shipped calibration and mesh-selection rule load successfully.

A real SO100+X500 navigation episode ran against the exported QwenOFT policy server on a separate A6000 host. The policy loaded `qwen25_oft_easy20x20_padding_step3000` strictly, received actual three-frame RGB observations, returned action chunks, and drove teleport navigation. The evaluator recorded RGB video and first-MANIP snapshots and wrote `relative_metrics.json`. Pick navigation passed SR and IRR; place navigation reached the configured 20-inference limit without MANIP. This is a deployment deployment test, not a benchmark aggregate.

Deployment testing identified and fixed missing dynamically loaded planner/sensor modules, the mesh-selection JSON, missing calibration provenance fields, ROS Python dependencies and the Kit-side source import path. README examples now identify a compatible OFT archive, the native GroundingPI launch command/token budget, container asset visibility and the independent cuRobo interpreter requirement.

## Checks without a simulator

Syntax/publication checks cover the release source tree. Unit tests cover first-MANIP navigation/IRR metrics, grasp/place geometry scoring, history completion/phase reset and temporary mesh depth restoration. OpenUSD tests require `usd-core` on the host.

Scenes, robot models, camera assets, evaluation annotations and model weights are external. The source repository alone does not supply the asset pack. Each policy architecture must use its own matching checkpoint and normalization statistics.

## Aerial manipulation test episode

The same real trajectory also ran in aerial-manipulation mode. GroundingPI returned a valid bottle bbox, the temporary visible-mesh depth capture supplied its surface point, and the correction service returned the residual-adjusted camera-optical target. The public local cuRobo worker loaded and compiled on the simulator host's RTX 3080. The native trajectory solve returned failure for this target; the client terminated the episode and the evaluator wrote the failure metrics and recordings. This verifies invocation and failure handling, **not a successful grasp or release**. A successful complete pick-and-place episode and multi-episode scene reuse have not been verified in this independent deployment.

The example source manifest and launcher no longer force the historical HTTP planner port. A configured external planner URL is optional; without it the selected `X500_CUROBO_PYTHON` executes the local public worker.

## SO100+X500-only source revision

The former robot-specific state-based policy, grasp/return implementations and asset presets were removed. Shared state/camera/articulation functions were extracted into `backend/x500_runtime_base.py`. Only SO100+X500 teleport evaluation is exposed. Robot/camera ROS names use the X500 namespace.

After removal, the independent simulator deployment ran a real one-inference QwenOFT test episode and successfully acknowledged the retained teleport waypoints. The prepared scene used in this check had its embedded legacy drone removed, and no legacy robot asset directory was present. All 36 evaluator tests passed.
