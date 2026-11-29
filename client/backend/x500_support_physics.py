"""Refine real contact integration without resetting measured physics state."""
import math
import copy
import numpy as np


async def refine_support_physics(executor):
    """Change only loaded solver counts and rate, before the fresh payload freeze.

    The first sustained-contact reference remains authoritative throughout the
    transition. Losing and reacquiring it cannot turn a failed transition into
    a newly accepted grasp.
    """
    import omni.kit.app
    import omni.timeline
    from pxr import UsdPhysics, PhysxSchema
    from isaacsim.core.simulation_manager import SimulationManager
    from x500_grasp_geometry import quaternion_rotation_xyzw
    from x500_postlift_solver import _properties

    controller, monitor = executor.controller, executor.monitor
    dc = controller._dc
    timeline = omni.timeline.get_timeline_interface()
    if (executor.phase != 'payload_model' or executor.closing_diagnostic is not None
            or executor.payload_body is not None or monitor._payload_reference_frozen
            or monitor._ever_verified_lift or not timeline.is_playing()
            or SimulationManager._warmup_needed):
        raise RuntimeError('Support refinement requires normal verified grip before payload freeze')
    capture = monitor._capture_relative
    capture_rotation = monitor._capture_relative_rotation
    if (capture is None or capture_rotation is None
            or np.shape(capture) != (3,) or np.shape(capture_rotation) != (3, 3)
            or not np.isfinite(capture).all() or not np.isfinite(capture_rotation).all()
            or monitor.maximum_relative_drift_m != .01
            or monitor.maximum_relative_rotation_rad != .03):
        raise RuntimeError('Support refinement requires the original finite contact reference and bounds')
    original_capture = np.array(capture, copy=True)
    original_rotation = np.array(capture_rotation, copy=True)
    target_handle = dc.get_rigid_body(executor.target_path)
    jaw_handle = dc.get_rigid_body(monitor.jaw_paths['fixed'])

    def check_grip():
        evidence = executor.evidence
        if (executor.phase != 'payload_model' or executor.error
                or not evidence['ready'] or not evidence['robot_collision_valid']
                or evidence.get('error') or not evidence['contact_verified']
                or not evidence['bilateral_contact']
                or monitor._hold < monitor.bilateral_hold_s
                or executor.payload_body is not None or monitor._payload_reference_frozen
                or monitor._ever_verified_lift
                or monitor._capture_relative is not capture
                or monitor._capture_relative_rotation is not capture_rotation
                or not np.array_equal(capture, original_capture)
                or not np.array_equal(capture_rotation, original_rotation)
                or monitor.maximum_relative_drift_m != .01
                or monitor.maximum_relative_rotation_rad != .03):
            raise RuntimeError('Original verified contact reference was lost during support refinement')
        target = monitor._body_state(target_handle)
        jaw = monitor._body_state(jaw_handle)
        jaw_rotation = quaternion_rotation_xyzw(jaw['quaternion_xyzw'])
        relative = jaw_rotation.T @ (np.asarray(target['com_world_m']) -
                                      np.asarray(jaw['position_world_m']))
        rotation = jaw_rotation.T @ quaternion_rotation_xyzw(target['quaternion_xyzw'])
        drift = float(np.linalg.norm(relative - original_capture))
        angle = math.acos(float(np.clip((np.trace(original_rotation.T @ rotation)-1)/2, -1, 1)))
        if (not np.isfinite(relative).all() or not np.isfinite(rotation).all()
                or not math.isfinite(drift) or not math.isfinite(angle)
                or drift > .01 or angle > .03):
            raise RuntimeError('Original contact COM or rotation bounds failed during support refinement')
        return {'relative_drift_m': drift, 'relative_rotation_rad': angle}

    check_grip()
    # The executor invokes this read-only guard on each actual payload-model
    # physics callback, including substeps between two Kit update awaits.
    # It remains installed until the synchronous freeze validates that same
    # original capture; no contact/reference state is changed by the guard.
    executor._support_capture_guard = check_grip
    # The gain change and task scheduling occur in the same physics callback.
    # Wait for a real subsequent step before snapshotting, without accepting a
    # replacement capture or an intermediate violation of its original bounds.
    while executor.evidence['physics_step'] <= executor._support_elbow_drive_step:
        await omni.kit.app.get_app().next_update_async()
        check_grip()
    scenes = [prim for prim in executor.stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise RuntimeError('Support refinement requires exactly one original physics scene')
    scene = PhysxSchema.PhysxSceneAPI(scenes[0])
    if scene.GetSolverTypeAttr().Get() != 'TGS' or scene.GetTimeStepsPerSecondAttr().Get() != 60:
        raise RuntimeError('Support refinement requires the original TGS60 configuration')
    robot = PhysxSchema.PhysxArticulationAPI(executor.stage.GetPrimAtPath(
        executor.robot_path+'/base_link/base_link'))
    target = PhysxSchema.PhysxRigidBodyAPI(executor.stage.GetPrimAtPath(executor.target_path))
    articulation_handle = controller._articulation

    def native_properties():
        return (dc.get_articulation_properties(articulation_handle),
                dc.get_rigid_body_properties(target_handle))

    properties = native_properties()
    before_props = [_properties(p, i == 0) for i, p in enumerate(properties)]
    if not all(np.isfinite(value).all() for prop in before_props for value in prop.values()):
        raise RuntimeError('Support refinement requires finite complete native properties')
    for api, value in zip((robot, target), before_props):
        if (value['solver_position_iteration_count'] != 32
                or value['solver_velocity_iteration_count'] != 8
                or api.GetSolverPositionIterationCountAttr().Get() != 32
                or api.GetSolverVelocityIterationCountAttr().Get() != 8):
            raise RuntimeError('Support refinement requires original native and USD32/8')
    dofs = controller._gripper_dofs.copy()
    for suffix in ('front_left', 'front_right', 'rear_left', 'rear_right'):
        name = 'base_to_rotor_'+suffix
        dofs[name] = dc.find_articulation_dof(articulation_handle, name)

    def snapshot():
        p, q, v, w = controller._read_state()
        joints = {name: [float(dc.get_dof_position(handle)), float(dc.get_dof_velocity(handle))]
                  for name, handle in dofs.items()}
        if not all(np.isfinite(value).all() for value in (p, q, v, w, list(joints.values()))):
            raise RuntimeError('Support refinement requires finite actual native state')
        drive_fields = ('stiffness', 'damping', 'max_effort', 'max_velocity',
                        'lower', 'upper', 'drive_mode', 'type', 'has_limits')
        drives = {}
        for name, handle in dofs.items():
            prop = dc.get_dof_properties(handle)
            drives[name] = {field: (str(getattr(prop, field)) if field in ('drive_mode', 'type')
                                   else bool(getattr(prop, field)) if field == 'has_limits'
                                   else float(getattr(prop, field))) for field in drive_fields}
        return {'timeline_time_s': timeline.get_current_time(),
                'physics_step': executor.evidence['physics_step'],
                'physics_time_s': executor.evidence['physics_time_s'],
                'base_position_world_m': p.tolist(), 'base_quaternion_xyzw': q.tolist(),
                'base_velocity_world_m_s': v.tolist(), 'base_angular_velocity_rad_s': w.tolist(),
                'target': monitor._body_state(target_handle), 'joints': joints,
                'native_drive_properties': drives,
                'position_targets': controller._gripper_position_targets.copy(),
                'velocity_targets': executor.joint_velocity_targets.copy(),
                'hold_position': executor.hold_position.tolist(),
                'hold_velocity': executor.hold_velocity.tolist(),
                'hold_acceleration': executor.hold_acceleration.tolist(), 'hold_yaw': executor.hold_yaw,
                'frozen_base_position': executor.frozen_base_position.tolist(),
                'frozen_base_quaternion': executor.frozen_base_quaternion.tolist(),
                'frozen_target': copy.deepcopy(executor.frozen_target),
                'capture_com': capture.tolist(), 'capture_rotation': capture_rotation.tolist(),
                'bilateral_hold_s': monitor._hold, 'ever_verified_lift': monitor._ever_verified_lift,
                'payload_reference_frozen': monitor._payload_reference_frozen,
                'attitude_integral': controller._rotor_actuator.attitude_integral.tolist(),
                'last_attitude_target': controller._rotor_actuator.last_attitude_target.tolist(),
                'attitude_handoff_pending': controller._rotor_actuator.attitude_handoff_pending,
                'last_attitude_gains': list(controller._rotor_actuator.last_attitude_gains),
                'executor_elapsed_s': executor.elapsed, 'phase_elapsed_s': executor.phase_elapsed,
                'warmup_needed': SimulationManager._warmup_needed,
                'runtime_pose_writes': dc.runtime_pose_writes,
                'runtime_joint_state_writes': dc.runtime_joint_position_writes}

    before = snapshot()
    expected = [dict(value, solver_velocity_iteration_count=0) for value in before_props]
    timeline.pause()
    try:
        await omni.kit.app.get_app().next_update_async()
        check_grip()
        if timeline.is_playing() or timeline.is_stopped() or snapshot() != before:
            raise RuntimeError('Support pause changed actual physics state or original references')
        for api in (robot, target):
            if not api.GetSolverVelocityIterationCountAttr().Set(0):
                raise RuntimeError('Support USD solver update failed')
        properties[0].solver_velocity_iteration_count = 0
        properties[1].solver_velocity_iteration_count = 0
        if (not dc.set_articulation_properties(articulation_handle, properties[0])
                or not dc.set_rigid_body_properties(target_handle, properties[1])):
            raise RuntimeError('Support native solver update failed')
        if not scene.GetTimeStepsPerSecondAttr().Set(240):
            raise RuntimeError('Support contact timestep update failed')
        after_props = [_properties(p, i == 0) for i, p in enumerate(native_properties())]
        if (after_props != expected or snapshot() != before
                or any(api.GetSolverPositionIterationCountAttr().Get() != 32
                       or api.GetSolverVelocityIterationCountAttr().Get() != 0 for api in (robot, target))
                or scene.GetSolverTypeAttr().Get() != 'TGS'
                or scene.GetTimeStepsPerSecondAttr().Get() != 240):
            raise RuntimeError('Support refinement changed another property, state or reference')
        population = []
        for prim in executor.stage.Traverse():
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            body = UsdPhysics.RigidBodyAPI(prim)
            if not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                continue
            body_properties = dc.get_rigid_body_properties(dc.get_rigid_body(str(prim.GetPath())))
            population.append({'path': str(prim.GetPath()),
                               'native_position_iterations': body_properties.solver_position_iteration_count,
                               'native_velocity_iterations': body_properties.solver_velocity_iteration_count})
        clamps = {name: scenes[0].GetAttribute('physxScene:'+name).Get() for name in (
            'minPositionIterationCount', 'maxPositionIterationCount',
            'minVelocityIterationCount', 'maxVelocityIterationCount')}
        executor._event('support_contact_timestep_refined', before=before, after=snapshot(),
                        native_before=before_props, native_after=after_props,
                        physics_scene=str(scenes[0].GetPath()), time_steps_per_second=240,
                        scene_clamps=clamps, dynamic_actor_population=population,
                        effective_iteration_count_not_assumed=True, state_reset=False, timeline_stop=False)
    finally:
        if not timeline.is_playing() and not timeline.is_stopped():
            timeline.play()
    # Check the original capture on every update, including the last update
    # that exits the freshness window. A later reacquisition is never accepted.
    while executor.evidence['physics_step'] <= before['physics_step']+monitor.freshness_steps:
        check_grip()
        await omni.kit.app.get_app().next_update_async()
        check_grip()
        executor._event('support_contact_timestep_resumed', actual_state=snapshot(),
                        actual_dt_s=monitor._dt, contact_evidence=executor.evidence)
    grip = check_grip()
    reports = executor.evidence['contact_pairs']
    if (not math.isclose(monitor._dt, 1/240, rel_tol=1e-6, abs_tol=1e-10)
            or not reports or any(not math.isclose(r['physics_dt_s'], 1/240,
                                                  rel_tol=1e-6, abs_tol=1e-10) for r in reports)
            or scene.GetSolverTypeAttr().Get() != 'TGS'
            or scene.GetTimeStepsPerSecondAttr().Get() != 240
            or any(api.GetSolverPositionIterationCountAttr().Get() != 32
                   or api.GetSolverVelocityIterationCountAttr().Get() != 0 for api in (robot, target))
            or [_properties(p, i == 0) for i, p in enumerate(native_properties())] != expected):
        raise RuntimeError('Support refinement lacks original-reference fresh240Hz verified grip')
    executor.support_solver_properties = copy.deepcopy(expected)
    frozen_com = original_capture.copy()
    frozen_rotation = original_rotation.copy()
    frozen_com.setflags(write=False)
    frozen_rotation.setflags(write=False)
    executor.support_solver_capture = {'com': frozen_com, 'rotation': frozen_rotation}
    executor._event('support_contact_timestep_verified', physics_step=executor.evidence['physics_step'],
                    actual_dt_s=monitor._dt, native_properties=expected,
                    original_reference_validation=grip, contact_evidence=executor.evidence)
