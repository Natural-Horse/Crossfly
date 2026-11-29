# cuRobo planner environment

This is required for aerial manipulation, not navigation-only tests. Use the included `third_party/curobo` runtime snapshot. Its archive version is not a downloadable Git commit; the snapshot is included so a fresh installation does not depend on an unavailable checkout. It contains runtime code and generic configs under NVIDIA's licenses, with the existing runtime fixes already applied. Example robot assets and training/collection code are not included.

From the repository root on the simulator host:

```bash
export CROSSFLY_ISAACSIM_CONTAINER=isaac-sim-crossfly
bash deploy/setup_curobo.sh
export X500_CUROBO_PYTHON=/workspace/CrossFly/client/runtime/curobo/bin/python
```

The script creates a new environment using Isaac's Python 3.11, reuses its bundled Torch/CUDA libraries read-only, installs pinned planner dependencies and the CUDA 12 build of Warp 1.18, and installs the included cuRobo source. It does not modify Kit's Torch. The script creates a marker and can resume its own interrupted installation. It refuses an existing unmanaged environment. Change `CROSSFLY_CUROBO_ENV` to install elsewhere inside the mounted repository.

Verify the exact interpreter used by the evaluator:

```bash
docker exec "$CROSSFLY_ISAACSIM_CONTAINER" "$X500_CUROBO_PYTHON" -c \
  'import torch,warp; from curobo.motion_planner import MotionPlanner,MotionPlannerCfg; from curobo.types import GoalToolPose; assert torch.cuda.is_available(); warp.init(); assert warp.is_cuda_available()'
```

Add `X500_CUROBO_PYTHON` to `client/.env`. The evaluator starts the ROS/mailbox bridge and invokes `client/backend/x500_eval_assisted_arm_plan.py` with robot joint states and a base-frame target. Only an explicitly configured `X500_CUROBO_URL` selects an external HTTP planner instead.

The released benchmark disables robot/body collision restrictions for assisted manipulation. A successful import/CUDA check does not mean every requested pose has a feasible joint trajectory. Planner failure is an episode failure and must be recorded as such.

The installer defaults to the Tsinghua package mirror used by the reference client. Set `CROSSFLY_PIP_INDEX_URL=https://pypi.org/simple` to use PyPI instead.

If the GitHub release download is unavailable, download the official `warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl` on a connected machine and place it under `deps/wheels/` before running the installer. The script uses this local wheel when present. This is a dependency cache, not a preinstalled planner environment.
