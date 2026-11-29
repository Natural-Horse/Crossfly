import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parents[1]/"src"))
"""Kit-side episode reset, retaining the composed scene, robot and RGB/depth rig."""
import copy
import json
import math
import os
import runpy
from pathlib import Path


async def reset(config, status_path):
    import builtins
    import numpy as np
    import omni.timeline
    import omni.usd
    import omni.kit.app
    from pxr import Sdf, Usd, UsdGeom
    from hover_stage_setup_template import set_transform_isaacsim
    from x500_runtime_base import install_hover_controller
    from x500_frames import heading_to_body_yaw

    stage = omni.usd.get_context().get_stage()
    saved = builtins._aerial_scene_session
    progress_path = Path(status_path).with_name('reset_progress.json')
    def progress(step):
        progress_path.write_text(json.dumps(dict(step=step, wall_s=__import__('time').time())))
    progress('restoring_pending_mesh_visibility')
    if config['source_scene'] != saved['config']['source_scene']:
        raise ValueError('Warm reset may not change the scene')
    root_identifier = stage.GetRootLayer().identifier
    if root_identifier != saved['root_identifier']:
        raise RuntimeError('The persistent stage was replaced outside its owner')
    mesh = getattr(builtins, '_closedloop_mesh', None)
    if mesh:
        mesh['restore_pending']()
    old = builtins._CrossFly_VISUALFM_HOVER
    # A failed executor is still subscribed to physics. Unsubscribe/destroy
    # it while native handles are valid, before stopping the timeline.
    progress('destroying_previous_controller')
    old.destroy()
    del builtins._CrossFly_VISUALFM_HOVER
    progress('stopping_timeline')
    omni.timeline.get_timeline_interface().stop()
    for _ in range(2):
        await omni.kit.app.get_app().next_update_async()

    # Discard every old object's session opinions, including attachment/release
    # xforms, then restore its authored subtree from the immutable prepared USD.
    source = Sdf.Layer.FindOrOpen(config['source_scene'])
    progress('restoring_source_objects')
    if source is None:
        raise RuntimeError('Prepared source layer is missing')
    session = stage.GetSessionLayer()
    for path in saved['result']['task_object_isolation']['object_paths']:
        if session.GetPrimAtPath(path) is not None:
            edits = Sdf.BatchNamespaceEdit()
            edits.Add(path, Sdf.Path.emptyPath)
            if not session.Apply(edits):
                raise RuntimeError('Could not remove old object session state: '+path)
        if not Sdf.CopySpec(source, path, stage.GetRootLayer(), path):
            raise RuntimeError('Could not restore prepared object: '+path)

    runtime = runpy.run_path(str(Path(config['container_project_root']) /
        'src/benchmark_eval/runtime/isaacsim_x500_runtime.py'))
    target = runtime['_target_prim'](stage, config['target_name'])
    visibility = runpy.run_path(str(Path(config['container_project_root']) /
        'src/benchmark_eval/runtime/task_object_visibility.py'))
    isolation = visibility['isolate_task_objects'](stage, str(target.GetPath()), config['object_roots'])
    isolation.update(target=config['target_name'], isolation_id=config['isolation_id'])
    scene_status = runtime['_disable_assisted_collisions'](stage, target)
    scene_status.update(runtime['_hide_static_scene_mesh'](stage))
    initial = [float(x) for x in config['initial_pose'].split(',')]
    pose = [*initial[:3], math.degrees(heading_to_body_yaw(initial[3]))]
    robot = stage.GetPrimAtPath('/World/X500SO100')
    set_transform_isaacsim(robot, pose[:3], (0., 0., pose[3]), (1., 1., 1.))
    follower = copy.deepcopy(saved['follower'])
    for key in ('model_state_file', 'goal_event_file', 'scene_object_command_file',
                'scene_object_command_state_file', 'relative_navigation'):
        follower[key] = config[key]
    follower['initial_pose_world'] = pose
    follower['evaluation_manipulation'].update(
        target_path=str(target.GetPath()), request_file=config['manipulation_request_file'],
        response_file=config['manipulation_response_file'])

    if follower.get('demo_cameras_enabled'):
        raise RuntimeError('Persistent session requires the independent ROS recorder')
    new = install_hover_controller('/World/X500SO100', saved['asset'], follower)
    progress('fresh_controller_installed')
    # Timeline stop resets native articulation/joints to the authored state.
    # A new controller creates fresh navigation and manipulation mailboxes.
    result = copy.deepcopy(saved['result'])
    result.update(scene_status, task_object_isolation=isolation,
        target_path=str(target.GetPath()), initial_pose_before_play=initial,
        target_initialization=runtime['_apply_component_target_initial_offset'](stage, target, config))
    saved['follower'] = follower
    saved['config'] = config
    saved['result'] = result
    if hasattr(builtins, '_closedloop_mesh'):
        del builtins._closedloop_mesh
    # Snapshot distinct native-body and target geometry after the first ticks
    # is performed by verify_initial(), before policy and recorders are started.
    # Resume before yielding: the replacement controller requires live PhysX.
    # Updating the stopped scene here can stall after a real CuRobo execution.
    progress('resuming_timeline')
    omni.timeline.get_timeline_interface().play()
    progress('timeline_playing')
    Path(status_path).write_text(json.dumps(dict(status='success', scene=config['source_scene'],
        runtime_scene=root_identifier, runtime=result, same_scene_reused=True)))


def verify_initial(expected_position, expected_yaw):
    import builtins
    import numpy as np
    import omni.usd
    from pxr import UsdGeom
    c = builtins._CrossFly_VISUALFM_HOVER
    if not c._resolve_handles():
        raise RuntimeError('Native articulation is not ready')
    p, q, linear, angular = c._read_state()
    position_error = float(np.linalg.norm(np.asarray(p)-expected_position))
    yaw = math.atan2(2*(q[3]*q[2]+q[0]*q[1]), 1-2*(q[1]**2+q[2]**2))
    yaw_error = abs(math.atan2(math.sin(yaw-expected_yaw), math.cos(yaw-expected_yaw)))
    # The original cold-start controller pins its first settled PhysX sample
    # (observed 1.4 mm below the authored root), rather than the USD root.
    # Keep that initialization behavior and audit the actual native pose.
    if position_error > .005 or yaw_error > 1e-4:
        raise RuntimeError(f'Warm initial native pose differs: {position_error} m, {yaw_error} rad')
    executor = c._contact_executor
    if c._eval_manipulation_owner != 'navigation' or executor.attached:
        raise RuntimeError('Old manipulation ownership or attachment survived')
    stage = omni.usd.get_context().get_stage()
    target = stage.GetPrimAtPath(c._evaluation_manipulation_config['target_path'])
    if any('x500_assisted' in a.GetName() for a in target.GetAttributes()):
        raise RuntimeError('Old assisted target transform survived')
    from pxr import Usd
    source = Usd.Stage.Open(builtins._aerial_scene_session['config']['source_scene'])
    authored_target = source.GetPrimAtPath(target.GetPath())
    actual_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(target))
    authored_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(authored_target))
    target_error = float(np.max(np.abs(actual_matrix-authored_matrix)))
    if target_error > 1e-5:
        raise RuntimeError('Target differs from the immutable prepared scene: '+str(target_error))
    joints = {name: float(c._dc.get_dof_position(handle)) for name, handle in c._gripper_dofs.items()}
    return dict(verified=True, kit_pid=os.getpid(), root_identifier=stage.GetRootLayer().identifier,
        native_body_position_m=list(map(float,p)), native_body_orientation_xyzw=list(map(float,q)),
        native_position_error_m=position_error, native_yaw_error_rad=yaw_error,
        native_linear_velocity_m_s=list(map(float,linear)), target_path=str(target.GetPath()),
        robot_root_world_matrix=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(
            stage.GetPrimAtPath('/World/X500SO100'))).T.tolist(),
        navigation_owner=c._eval_manipulation_owner, attached=bool(executor.attached),
        joint_positions_rad=joints, target_world_matrix_max_abs_error=target_error)
