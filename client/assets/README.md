# Runtime asset pack

Install the robot asset pack under `assets/x500_so100/` with both `usd/` and `urdf/` directories and all referenced meshes. The runtime expects `usd/official_x500_so100_aerial_manipulator.usd`; the exact URDF basename is declared in `backend/x500_so100_robot.py`.

Download the [CrossFly scene archive](https://modelscope.cn/datasets/NaturalHorse/Crossfly_scenes/resolve/master/crossfly_scenes.tar.gz) and [SHA-256 checksum](https://modelscope.cn/datasets/NaturalHorse/Crossfly_scenes/resolve/master/crossfly_scenes.tar.gz.sha256) from ModelScope. Verify the checksum and extract the archive into this directory, following the root README. It provides `scenes/yingzhouyuan_delete_float/` and `scenes/yinluyuan_delete_float/`, each with `prepared_scene.usda`, Gaussian data, PLY, task objects and environment collision mesh. All scene references are relative; preserve the complete scene directory.

Evaluation trajectory annotations and the Intel RealSense camera asset are supplied separately. Set their paths in `.env`. This Git repository includes no scene/robot binary assets. Isaac Sim sensor assets retain NVIDIA's license.

Only SO100+X500 robot assets are distributed. Prepared scenes must contain the environment and task objects without any embedded legacy drone model or its camera/control graphs. The evaluator instantiates the SO100+X500 body at runtime.

The RealSense camera asset also references `../../../Materials/`. Preserve the corresponding NVIDIA `Materials/` directory at `assets/Materials/`, with its license and referenced textures/MDL modules.

Package the active prepared scene and its referenced environment/object assets. Omit editor backups and obsolete scene USDs that embed an old drone.
