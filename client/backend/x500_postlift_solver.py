"""Verify or refine actual postlift solver properties; never substitutes velocities."""
import copy
import math
import numpy as np


def _properties(properties, articulation):
    fields = ('enable_self_collisions', 'solver_position_iteration_count',
              'solver_velocity_iteration_count') if articulation else (
        'cMassLocalPose', 'mass', 'max_contact_impulse', 'max_depeneration_velocity',
        'moment', 'solver_position_iteration_count', 'solver_velocity_iteration_count')
    result = {}
    for name in fields:
        value = getattr(properties, name)
        if name in ('cMassLocalPose', 'moment'):
            value = np.asarray(value, dtype=float).tolist()
        elif name == 'enable_self_collisions':
            value = bool(value)
        elif name.endswith('iteration_count'):
            value = int(value)
        else:
            value = float(value)
        result[name] = value
    return result


async def refine_postlift_solver(executor):
    import omni.kit.app
    import omni.timeline
    from pxr import UsdPhysics, PhysxSchema
    from isaacsim.core.simulation_manager import SimulationManager

    controller = executor.controller
    dc = controller._dc
    timeline = omni.timeline.get_timeline_interface()
    position, quaternion, velocity, angular = controller._read_state()
    evidence = executor.evidence
    if (executor.phase != 'support_departure' or executor.closing_diagnostic is not None
            or executor.phase_elapsed < 6 or executor.payload_body is None
            or not evidence['holding_verified'] or not evidence['contact_verified']
            or evidence['target_lift_m'] < .08 or evidence['other_target_support_contacts']
            or not executor.monitor._payload_reference_frozen
            or executor.monitor.maximum_relative_drift_m != .005
            or executor.monitor.maximum_relative_rotation_rad != .03
            or np.linalg.norm(velocity) > .03 or np.linalg.norm(angular) > .03
            or not timeline.is_playing() or SimulationManager._warmup_needed):
        raise RuntimeError('Solver refinement requires actual unsupported lift and settled normal grip')
    scenes = [p for p in executor.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise RuntimeError('Postlift refinement requires one original scene')
    scene = PhysxSchema.PhysxSceneAPI(scenes[0])
    if scene.GetSolverTypeAttr().Get() != 'TGS' or scene.GetTimeStepsPerSecondAttr().Get() != 240:
        raise RuntimeError('Postlift refinement requires the verified TGS240 configuration')
    robot = PhysxSchema.PhysxArticulationAPI(executor.stage.GetPrimAtPath(
        executor.robot_path+'/base_link/base_link'))
    target = PhysxSchema.PhysxRigidBodyAPI(executor.stage.GetPrimAtPath(executor.target_path))
    articulation_handle = controller._articulation
    target_handle = executor.payload_body
    if target_handle != dc.get_rigid_body(executor.target_path):
        raise RuntimeError('Postlift solver target differs from the actual transferred payload')

    def frozen_reference():
        return {'transfer': copy.deepcopy(executor.payload_transfer),
                'capture_com': executor.monitor._capture_relative.tolist(),
                'capture_rotation': executor.monitor._capture_relative_rotation.tolist(),
                'frozen': executor.monitor._payload_reference_frozen,
                'drift_limit': executor.monitor.maximum_relative_drift_m,
                'rotation_limit': executor.monitor.maximum_relative_rotation_rad}

    def snapshot():
        p,q,v,w = controller._read_state()
        return {'time': timeline.get_current_time(), 'physics_step': executor.evidence['physics_step'],
            'physics_time_s': executor.evidence['physics_time_s'],
            'base': [a.tolist() for a in (p,q,v,w)],
            'target': executor.monitor._body_state(target_handle),
            'joints': {n: [float(dc.get_dof_position(h)),float(dc.get_dof_velocity(h))]
                       for n,h in controller._gripper_dofs.items()},
            'position_targets': controller._gripper_position_targets.copy(),
            'velocity_targets': executor.joint_velocity_targets.copy(),
            'hold_position': executor.hold_position.tolist(),
            'hold_velocity': executor.hold_velocity.tolist(),
            'hold_acceleration': executor.hold_acceleration.tolist(), 'hold_yaw': executor.hold_yaw,
            'orientation_domain': copy.deepcopy(executor.departure_orientation_domain),
            'elapsed': executor.elapsed, 'phase_elapsed': executor.phase_elapsed,
            'reference': frozen_reference(), 'warmup_needed': SimulationManager._warmup_needed,
            'pose_writes': dc.runtime_pose_writes, 'joint_state_writes': dc.runtime_joint_position_writes}

    def native_properties():
        return (dc.get_articulation_properties(articulation_handle),
                dc.get_rigid_body_properties(target_handle))

    def population_and_clamps():
        # GPU effective iterations also depend on other actors and scene
        # clamps. Read them without changing any actor outside this group.
        population = []
        for prim in executor.stage.Traverse():
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            body = UsdPhysics.RigidBodyAPI(prim)
            if not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                continue
            handle = dc.get_rigid_body(str(prim.GetPath()))
            props = dc.get_rigid_body_properties(handle)
            population.append({'path': str(prim.GetPath()),
                               'native_position_iterations': props.solver_position_iteration_count,
                               'native_velocity_iterations': props.solver_velocity_iteration_count})
        clamps = {n: scenes[0].GetAttribute('physxScene:'+n).Get() for n in (
            'minPositionIterationCount','maxPositionIterationCount',
            'minVelocityIterationCount','maxVelocityIterationCount')}
        return population, clamps

    properties = native_properties()
    before_props = [_properties(p, i == 0) for i,p in enumerate(properties)]
    velocity_counts = [p['solver_velocity_iteration_count'] for p in before_props]
    if velocity_counts not in ([8, 8], [0, 0]):
        raise RuntimeError('Postlift solver requires matching native32/8 or native32/0')
    for api,p in zip((robot,target),before_props):
        if (p['solver_position_iteration_count'] != 32
                or api.GetSolverPositionIterationCountAttr().Get() != 32
                or api.GetSolverVelocityIterationCountAttr().Get() != p['solver_velocity_iteration_count']):
            raise RuntimeError('Postlift USD and full native solver properties disagree')
    reference = frozen_reference()
    before = snapshot()
    if velocity_counts == [0, 0]:
        # The loaded-contact transition already set both native actors to zero.
        # Preserve its complete property baseline, not only the two counts.
        baseline = getattr(executor, 'support_solver_properties', None)
        if baseline is None or before_props != baseline:
            raise RuntimeError('Postlift native32/0 differs from the frozen support solver properties')
        current = executor.evidence
        if (executor.error or not current['holding_verified'] or not current['contact_verified']
                or current['other_target_support_contacts']
                or not math.isclose(executor.monitor._dt,1/240,rel_tol=1e-6,abs_tol=1e-10)
                or not current['contact_pairs']
                or any(not math.isclose(r['physics_dt_s'],1/240,rel_tol=1e-6,abs_tol=1e-10)
                       for r in current['contact_pairs'])):
            raise RuntimeError('Postlift native32/0 verification lacks true240Hz physical holding')
        population, clamps = population_and_clamps()
        if (snapshot() != before or frozen_reference() != reference
                or [_properties(p,i == 0) for i,p in enumerate(native_properties())] != baseline):
            raise RuntimeError('Postlift read-only verification changed state, reference or solver properties')
        executor._event('postlift_solver_iterations_verified', physics_step=current['physics_step'],
            native_properties=before_props, contact_evidence=current, verify_only=True,
            before=before, after=snapshot(), scene_clamps=clamps,
            dynamic_actor_population=population, effective_iteration_count_not_assumed=True,
            state_reset=False, timeline_stop=False)
        return
    timeline.pause()
    try:
        await omni.kit.app.get_app().next_update_async()
        if timeline.is_playing() or timeline.is_stopped() or snapshot() != before:
            raise RuntimeError('Postlift pause changed actual state or frozen references')
        for api in (robot,target):
            if not api.GetSolverVelocityIterationCountAttr().Set(0):
                raise RuntimeError('Postlift USD solver update failed')
        properties[0].solver_velocity_iteration_count = 0
        properties[1].solver_velocity_iteration_count = 0
        if (not dc.set_articulation_properties(articulation_handle,properties[0]) or
                not dc.set_rigid_body_properties(target_handle,properties[1])):
            raise RuntimeError('Postlift native solver update failed')
        after_props = [_properties(p,i == 0) for i,p in enumerate(native_properties())]
        expected = [dict(p,solver_velocity_iteration_count=0) for p in before_props]
        if (after_props != expected or snapshot() != before or
                any(api.GetSolverPositionIterationCountAttr().Get() != 32 or
                    api.GetSolverVelocityIterationCountAttr().Get() != 0 for api in (robot,target))):
            raise RuntimeError('Postlift refinement changed another property, state or reference')
        population, clamps = population_and_clamps()
        executor._event('postlift_solver_iterations_refined', before=before,after=snapshot(),
            native_before=before_props,native_after=after_props,scene_clamps=clamps,
            dynamic_actor_population=population,effective_iteration_count_not_assumed=True,
            state_reset=False,timeline_stop=False)
    finally:
        if not timeline.is_playing() and not timeline.is_stopped():
            timeline.play()
    while executor.evidence['physics_step'] <= before['physics_step']+executor.monitor.freshness_steps:
        if executor.phase != 'support_departure' or executor.error:
            raise RuntimeError('Physical grasp failed during postlift solver refinement')
        await omni.kit.app.get_app().next_update_async()
    current = executor.evidence
    if (executor.phase != 'support_departure' or executor.error or frozen_reference() != reference
            or not current['holding_verified'] or current['other_target_support_contacts']
            or not math.isclose(executor.monitor._dt,1/240,rel_tol=1e-6,abs_tol=1e-10)
            or not current['contact_pairs'] or any(not math.isclose(r['physics_dt_s'],1/240,rel_tol=1e-6,abs_tol=1e-10)
                                                   for r in current['contact_pairs'])):
        raise RuntimeError('Postlift refinement lacks fresh unchanged-reference physical holding')
    if [_properties(p,i == 0) for i,p in enumerate(native_properties())] != expected:
        raise RuntimeError('Postlift native solver properties changed after resume')
    executor._event('postlift_solver_iterations_verified',physics_step=current['physics_step'],
                    native_properties=expected,contact_evidence=current)
