# Fresh deployment validation (2026-11-29)

The merged repository was copied to new directories on a simulator workstation and an A6000 inference server. Both Python environments were newly created without system-site-packages. Server dependencies were installed through pip, not inherited from the existing research environment. Model weights and scene/robot assets were supplied as external assets.

The simulator container was created from the cached, unmodified official `nvcr.io/nvidia/isaac-sim:5.1.0` image, with a new writable layer and new caches. It mounted only the merged publication tree at `/workspace/CrossFly`, not the private research/data-collection source tree. Host ROS Noetic and the existing standard ROS bridge image were reused as OS/runtime dependencies for the initial test episode.

## Executed results

| Check | Result |
|---|---|
| Fresh client installation, ROS imports and all 36 tests | Passed |
| Fresh plain starVLA environment and `pip check` | Passed |
| Real QwenOFT checkpoint strict load and WebSocket inference | Passed |
| New Isaac container, SO100+X500 stage and RGB transport | Passed |
| Two inference iterations / 65 retained teleport waypoints | Passed |
| RGB video and final metrics output | Passed |
| Independent cuRobo environment from included source snapshot | Installed; v2 API, Torch CUDA and Warp CUDA checks passed |
| Public ROS bridge source image rebuilt with four compile workers | Passed: bridge and test targets built |
| Two same-scene episodes with newly built bridge image | Passed: both recorded/scored, one shared Kit process |
| Fresh GroundingPI environment / bundled Transformers 5.7 / `pip check` | Passed; native model loaded |
| Fresh correction server and real bbox/depth/correction requests | Passed |
| New aerial-manipulation test episode using the new planner environment | Reached native trajectory solve; native solve failure recorded as task failure |

The two-inference episode ended at its configured inference limit and was correctly scored as a model failure. It is a deployment deployment test, not a successful full navigation or manipulation task. The first cold stage initialization took approximately 116 seconds; total simulator/ROS startup took approximately 122 seconds.

## Installation issues fixed

The old simulator container had a manually changed Code Editor port. The launcher now configures its localhost port explicitly so a clean official container works. Client package installation used a package mirror after PyPI timed out. The official Warp CUDA12 wheel was installed from a local dependency cache after the GitHub release download timed out; the installer documents and supports this cache. No preinstalled cuRobo environment was copied.

The earlier cuRobo archive label did not resolve to a downloadable upstream commit. The exact Apache-2.0 runtime subset is now included with licenses and provenance, together with a reproducible installer. Sensor assets also require their referenced `Materials/` directory, now explicitly documented.

The 2026-11-28 operation deployment test reached real grounding, mesh depth, correction and native planning; its target solve failed and produced failure metrics. A newly successful full pick-and-place episode and new simulator episodes for every supported VLA architecture have not been established by the two-inference deployment test above.

The new manipulation test episode generated MANIP after four navigation requests, then completed real GroundingPI bbox prediction, same-pose mesh depth sampling and depth-residual correction. The fresh cuRobo worker compiled its kernels and returned a native trajectory-solve failure. The evaluator wrote the failure metrics and RGB recordings. No successful grasp/release is claimed.

Direct GitHub cloning timed out on the test hosts. Public pinned GroundingPI sources were obtained from a local Git archive at the same revision; the pinned `infer/serve_vlm.py` URL was independently confirmed accessible. Weights were copied as external model assets into the new dependency directory because the pinned native server rejects project-escaping symlinks. No preinstalled GroundingPI environment was inherited.

The ROS bridge image was rebuilt from public builder source revision `e05ca56afe72219e3564964461c106ce50ac7761`, obtained from a source cache after direct host cloning timed out. The source cache configured the Ubuntu package mirror; the bridge core was fetched inside the build. Compilation was capped at four workers and completed successfully, including `dynamic_bridge` and test build targets.

## Scene reuse and campaign failure handling

Two one-inference episodes ran with the freshly built bridge image. Both returned a successful navigation actuator acknowledgement, saved RGB video and wrote metrics. They used the same Kit PID (`2500`) and session owner. The first acquisition took approximately 52 seconds; the second reset took approximately 8 seconds and reported `reused: true`. The session stopped after the second episode.

This test exposed an exit-code bug: a completed, scored model failure had caused the campaign to stop. The launcher now returns success for a terminal scored evaluation outcome, including task failure, and continues the campaign. Missing/incomplete client results and startup/recording/cleanup exceptions remain infrastructure failures. Client wall-clock expiry is recorded as a failed trajectory, then cleaned up and scored. The two-episode test passed after this fix.
