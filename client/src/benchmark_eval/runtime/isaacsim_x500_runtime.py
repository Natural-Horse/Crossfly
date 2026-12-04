"""Install the navigation robot, RGB camera and native teleport controller."""
import math
from pathlib import Path
import runpy


def install(config):
    import omni.kit.commands
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import Gf, PhysxSchema, UsdPhysics
    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate('isaacsim.ros2.bridge', True)
    if not manager.is_extension_enabled('isaacsim.ros2.bridge'):
        raise RuntimeError('Navigation RGB streaming requires the Isaac ROS 2 bridge')
    omni.timeline.get_timeline_interface().stop()
    context = omni.usd.get_context()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError('Navigation scene is not open')
    helpers = runpy.run_path(str(Path(config['container_project_root'])/'src/benchmark_eval/infrastructure/stage_helpers.py'))
    backend = Path(config['backend_project_root'])
    helpers['activate_controller_library'](str(backend/'backend'))
    from hover_stage_setup_template import set_transform_isaacsim
    from navigation_controller import install_hover_controller
    from x500_frames import heading_to_body_yaw
    from benchmark_eval.runtime.navigation_scene import (
        _target_prim, configure_navigation_robot, disable_collisions, _hide_static_scene_mesh)
    from benchmark_eval.runtime.task_object_visibility import isolate_task_objects
    helpers['_remove_stale_render_products'](stage)
    target = _target_prim(stage, config['target_name'])
    isolation = isolate_task_objects(stage, str(target.GetPath()), config['object_roots'])
    isolation.update(target=config['target_name'], isolation_id=config['isolation_id'])
    robot_path = '/World/X500SO100'
    if stage.GetPrimAtPath(robot_path).IsValid():
        stage.RemovePrim(robot_path)
    asset = str(backend/'assets/x500_so100/usd/official_x500_so100_aerial_manipulator.usd')
    omni.kit.commands.execute('CreateReference', usd_context=context, path_to=robot_path,
                             asset_path=asset, instanceable=False)
    robot = stage.GetPrimAtPath(robot_path)
    if not robot.IsValid():
        raise RuntimeError('Navigation robot reference failed')
    initial = helpers['_parse_initial_pose'](config.get('initial_pose'))
    if initial is None:
        raise ValueError('Navigation requires the trajectory initial pose')
    pose = [*initial[:3], math.degrees(heading_to_body_yaw(initial[3]))]
    set_transform_isaacsim(robot, pose[:3], (0.,0.,pose[3]), (1.,1.,1.))
    configure_navigation_robot(robot)
    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if not scenes:
        scenes = [UsdPhysics.Scene.Define(stage,'/World/NavigationPhysicsScene').GetPrim()]
    if len(scenes) != 1:
        raise ValueError('Navigation requires exactly one physics scene')
    physics = UsdPhysics.Scene(scenes[0])
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    physics.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(scenes[0]).CreateTimeStepsPerSecondAttr(60)
    status = disable_collisions(stage, target)
    status.update(_hide_static_scene_mesh(stage))
    camera = dict(config, robot_path=robot_path, camera_mount_path=robot_path+'/base_link/base_link')
    helpers['_rebuild_ego_reference_graph'](stage,camera)
    status.update(helpers['_rebuild_camera_rig'](stage,camera))
    status.update(helpers['_configure_existing_graphs'](stage,camera))
    follower = dict(relative_navigation=config['relative_navigation'], model_state_file=config['model_state_file'])
    install_hover_controller(robot_path, asset, follower)
    return dict(status, robot_kind='x500_so100', robot_path=robot_path, robot_asset=asset,
                initial_pose_before_play=initial, target_path=str(target.GetPath()), task_object_isolation=isolation)
