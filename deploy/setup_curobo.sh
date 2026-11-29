#!/usr/bin/env bash
set -euo pipefail
NAME=${CROSSFLY_ISAACSIM_CONTAINER:-isaac-sim-crossfly}
ROOT=/workspace/CrossFly
ENVIRONMENT=${CROSSFLY_CUROBO_ENV:-/workspace/CrossFly/client/runtime/curobo}
docker exec -i -e CROSSFLY_PIP_INDEX_URL="${CROSSFLY_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}" "$NAME" /isaac-sim/kit/python/bin/python3 - "$ROOT" "$ENVIRONMENT" <<'PY'
import os,sys,subprocess
from pathlib import Path
root,env=map(Path,sys.argv[1:]);python=env/'bin/python'
marker=env/'.crossfly_planner_environment'
if python.exists() and not marker.exists():raise SystemExit('Unmanaged environment exists; choose a new CROSSFLY_CUROBO_ENV')
if not python.exists():
 subprocess.run([sys.executable,'-m','venv',str(env)],check=True)
 marker.touch()
site=next((env/'lib').glob('python*/site-packages'))
prebundle=Path('/isaac-sim/exts/omni.isaac.ml_archive/pip_prebundle')
(site/'isaac_torch_readonly.pth').write_text(str(prebundle)+'\n')
process_env=dict(os.environ,CUROBO_USE_PYBIND='0',SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO='0.0.0+archive.20260929.5c3a13e')
process_env.pop('PYTHONPATH',None)
pip=[str(python),'-m','pip']
subprocess.run(pip+['install','--index-url',os.environ['CROSSFLY_PIP_INDEX_URL'],'--timeout','60','--no-deps','-r',str(root/'deploy/curobo-requirements.txt')],env=process_env,check=True)
wheel=root/'deps/wheels/warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl'
warp_source=str(wheel) if wheel.exists() else 'https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl'
subprocess.run(pip+['install','--timeout','120','--no-deps',warp_source],env=process_env,check=True)
subprocess.run(pip+['install','--no-deps','--no-build-isolation','-e',str(root/'third_party/curobo')],env=process_env,check=True)
for name in ['cuda_nvrtc','cuda_runtime']:
 (site/'nvidia').mkdir(exist_ok=True)
 target=site/'nvidia'/name
 if not target.exists():target.symlink_to(prebundle/'nvidia'/name,target_is_directory=True)
subprocess.run([str(python),'-c','import torch,warp; from curobo.motion_planner import MotionPlanner,MotionPlannerCfg; from curobo.types import GoalToolPose; assert torch.cuda.is_available(); warp.init(); assert warp.is_cuda_available(); print("CuRobo CUDA and v2 API ready")'],env=process_env,check=True)
print('export X500_CUROBO_PYTHON='+str(python))
PY
