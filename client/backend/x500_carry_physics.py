"""Restore normal integration with a stronger carried wrist, without state resets."""
import copy
import math
import numpy as np


async def restore_carried_physics(executor):
    import omni.kit.app
    import omni.timeline
    from pxr import UsdPhysics, PhysxSchema
    from isaacsim.core.simulation_manager import SimulationManager
    from x500_so100_robot import ARM_JOINT_NAMES, joint_drive_gains
    from x500_postlift_solver import _properties
    from x500_carry_envelope import CARRIED_FLIGHT_DRIFT_M, CARRIED_FLIGHT_ROTATION_RAD

    controller=executor.controller;dc=controller._dc
    timeline=omni.timeline.get_timeline_interface()
    if (executor.phase!='verify_lift' or not executor.carry_plan
            or executor.closing_diagnostic is not None or executor.payload_body is None
            or not timeline.is_playing() or SimulationManager._warmup_needed
            or not hasattr(executor.monitor,'_actual_dt_history')):
        raise RuntimeError('Restore requires genuinely executed normal carried fold and actual-dt monitor')
    target_handle=dc.get_rigid_body(executor.target_path)
    if target_handle!=executor.payload_body:
        raise RuntimeError('Restore payload differs from the genuinely controlled target')
    scenes=[p for p in executor.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(scenes)!=1:raise RuntimeError('Restore requires one original physics scene')
    scene=PhysxSchema.PhysxSceneAPI(scenes[0])
    if scene.GetSolverTypeAttr().Get()!='TGS' or scene.GetTimeStepsPerSecondAttr().Get()!=240:
        raise RuntimeError('Restore requires the verified actual TGS240 scene')

    def native_properties():
        return [_properties(dc.get_articulation_properties(controller._articulation),True),
                _properties(dc.get_rigid_body_properties(target_handle),False)]
    expected=native_properties()
    if any(p['solver_position_iteration_count']!=32 or p['solver_velocity_iteration_count']!=0
           for p in expected):raise RuntimeError('Restore must retain actual native32/0')

    baseline=getattr(executor,'support_solver_properties',None)
    if baseline is None or expected!=baseline:
        raise RuntimeError('Carry restore native properties differ from the verified support baseline')
    capture_objects=(executor.monitor._capture_relative,executor.monitor._capture_relative_rotation)

    def qualify(*, require_settled=True):
        e=executor.evidence;p,q,v,w=controller._read_state()
        actual=np.asarray([dc.get_dof_position(controller._gripper_dofs[n]) for n in ARM_JOINT_NAMES])
        dq=np.asarray([dc.get_dof_velocity(controller._gripper_dofs[n]) for n in ARM_JOINT_NAMES])
        endpoint=np.asarray(executor.trajectories[-1]['position'][-1])
        return (executor.phase=='verify_lift' and not executor.error
            and e['ready'] and e['robot_collision_valid'] and e.get('grip_retained') is True
            and e.get('lift_milestone_verified') is True and not e['other_target_support_contacts']
            and executor.monitor._payload_reference_frozen
            and executor.monitor.maximum_relative_drift_m==CARRIED_FLIGHT_DRIFT_M
            and executor.monitor.maximum_relative_rotation_rad==CARRIED_FLIGHT_ROTATION_RAD
            and executor.payload_transfer.get('maximum_relative_drift_m')==CARRIED_FLIGHT_DRIFT_M
            and executor.payload_transfer.get('maximum_relative_rotation_rad')==CARRIED_FLIGHT_ROTATION_RAD
            and executor.payload_transfer.get('motion_stage')=='carried_manipulation'
            and np.isfinite(actual).all() and np.isfinite(dq).all()
            and all(np.isfinite(x).all() for x in (p,q,v,w))
            and (not require_settled or (np.max(np.abs(actual-endpoint))<=.02
                 and np.max(np.abs(dq))<.03 and np.linalg.norm(v)<=.03 and np.linalg.norm(w)<=.03)))
    reports=executor.evidence['contact_pairs']
    if (not qualify() or not reports
            or not math.isclose(executor.monitor._dt,1/240,rel_tol=1e-6,abs_tol=1e-10)
            or any(not math.isclose(r['physics_dt_s'],1/240,rel_tol=1e-6,abs_tol=1e-10)
                   for r in reports)):
        raise RuntimeError('Restore requires actual240Hz native endpoint and unsupported physical holding')

    def frozen_reference():
        return {'transfer':copy.deepcopy(executor.payload_transfer),
            'capture_com':executor.monitor._capture_relative.tolist(),
            'capture_rotation':executor.monitor._capture_relative_rotation.tolist(),
            'frozen':executor.monitor._payload_reference_frozen,
            'drift_limit':executor.monitor.maximum_relative_drift_m,
            'rotation_limit':executor.monitor.maximum_relative_rotation_rad}

    dofs=controller._gripper_dofs.copy()
    for suffix in ('front_left','front_right','rear_left','rear_right'):
        name='base_to_rotor_'+suffix
        dofs[name]=dc.find_articulation_dof(controller._articulation,name)

    wrist_name='so100_wrist_flex'
    wrist_handle=controller._gripper_dofs[wrist_name]
    wrist_properties=dc.get_dof_properties(wrist_handle)
    initial=joint_drive_gains(wrist_name)
    strengthened=joint_drive_gains(wrist_name,carrying=True)
    if not np.allclose([wrist_properties.stiffness,wrist_properties.damping,wrist_properties.max_effort],
                       initial,rtol=1e-6,atol=1e-8):
        raise RuntimeError('Carry restore requires the original wrist force drive')
    wrist_drive=UsdPhysics.DriveAPI(executor.stage.GetPrimAtPath(
        executor.robot_path+'/base_link/joints/'+wrist_name),'angular')
    if (wrist_drive.GetTypeAttr().Get()!='force'
            or not math.isclose(wrist_drive.GetStiffnessAttr().Get(),initial[0]*math.pi/180,rel_tol=1e-6)):
        raise RuntimeError('Carry wrist native and authored force drive disagree')

    def native_drives():
        fields=('stiffness','damping','max_effort','max_velocity','lower','upper',
                'drive_mode','type','has_limits')
        result={}
        for name,handle in dofs.items():
            properties=dc.get_dof_properties(handle)
            result[name]={field:(str(getattr(properties,field)) if field in ('drive_mode','type')
                                else bool(getattr(properties,field)) if field=='has_limits'
                                else float(getattr(properties,field))) for field in fields}
        return result

    def snapshot():
        p,q,v,w=controller._read_state();actuator=controller._rotor_actuator
        return {'time':timeline.get_current_time(),
            'physics_step':executor.evidence['physics_step'],
            'physics_time_s':executor.evidence['physics_time_s'],
            'base':[a.tolist() for a in (p,q,v,w)],
            'target':executor.monitor._body_state(target_handle),
            'joints':{n:[float(dc.get_dof_position(h)),float(dc.get_dof_velocity(h))]
                      for n,h in dofs.items()},
            'position_targets':controller._gripper_position_targets.copy(),
            'velocity_targets':executor.joint_velocity_targets.copy(),
            'hold_position':executor.hold_position.tolist(),
            'hold_velocity':executor.hold_velocity.tolist(),
            'hold_acceleration':executor.hold_acceleration.tolist(), 'hold_yaw':executor.hold_yaw,
            'frozen_base_position':executor.frozen_base_position.tolist(),
            'frozen_base_quaternion':executor.frozen_base_quaternion.tolist(),
            'attitude_integral':actuator.attitude_integral.tolist(),
            'last_attitude_target':actuator.last_attitude_target.tolist(),
            'attitude_handoff_pending':actuator.attitude_handoff_pending,
            'last_attitude_gains':list(actuator.last_attitude_gains),
            'reference':frozen_reference(),'elapsed':executor.elapsed,'phase_elapsed':executor.phase_elapsed,
            'warmup_needed':SimulationManager._warmup_needed,
            'pose_writes':dc.runtime_pose_writes,'joint_state_writes':dc.runtime_joint_position_writes,
            'native_properties':native_properties(),
            'scene_solver_type':scene.GetSolverTypeAttr().Get(),
            'monitor_dt':executor.monitor._dt,
            'dt_history':list(executor.monitor._actual_dt_history)}
    reference=frozen_reference();before=snapshot()
    drives_before=native_drives()
    drives_expected=copy.deepcopy(drives_before)
    drives_expected[wrist_name]['stiffness']=strengthened[0]
    timeline.pause()
    try:
        await omni.kit.app.get_app().next_update_async()
        if (timeline.is_playing() or timeline.is_stopped() or snapshot()!=before
                or executor.monitor._capture_relative is not capture_objects[0]
                or executor.monitor._capture_relative_rotation is not capture_objects[1]):
            raise RuntimeError('Restore pause changed state/reference/integral')
        if native_drives()!=drives_before:
            raise RuntimeError('Carry pause changed native drive properties')
        if not wrist_drive.GetStiffnessAttr().Set(strengthened[0]*math.pi/180):
            raise RuntimeError('Carry wrist authored stiffness update failed')
        wrist_properties.stiffness=strengthened[0]
        if not dc.set_dof_properties(wrist_handle,wrist_properties):
            raise RuntimeError('Carry wrist native stiffness update failed')
        if not scene.GetTimeStepsPerSecondAttr().Set(60) or snapshot()!=before:
            raise RuntimeError('Carry rate/drive update changed physical state or references')
        if (native_drives()!=drives_expected
                or not math.isclose(wrist_drive.GetStiffnessAttr().Get(),strengthened[0]*math.pi/180,rel_tol=1e-6)):
            raise RuntimeError('Carry wrist update changed another drive property')
        executor._event('carry_timestep_restored',before=before,after=snapshot(),
            time_steps_per_second=60,native_drives_before=drives_before,native_drives_after=native_drives(),
            wrist_stiffness_nm_per_rad=strengthened[0],wrist_damping_nm_s_per_rad=strengthened[1],
            wrist_maximum_effort_nm=strengthened[2],state_reset=False,timeline_stop=False)
    finally:
        if not timeline.is_playing() and not timeline.is_stopped():timeline.play()
    while executor.evidence['physics_step']<=before['physics_step']+executor.monitor.freshness_steps:
        if executor.phase!='verify_lift' or executor.error:
            raise RuntimeError('Physical holding failed during carry rate restore')
        await omni.kit.app.get_app().next_update_async()
        if (not qualify(require_settled=False) or frozen_reference()!=reference
                or executor.monitor._capture_relative is not capture_objects[0]
                or executor.monitor._capture_relative_rotation is not capture_objects[1]):
            raise RuntimeError('Carry restore lost the original frozen physical holding')
    e=executor.evidence;reports=e['contact_pairs']
    if (not qualify(require_settled=False) or frozen_reference()!=reference or native_properties()!=expected
            or native_drives()!=drives_expected
            or scene.GetSolverTypeAttr().Get()!='TGS'
            or scene.GetTimeStepsPerSecondAttr().Get()!=60
            or not math.isclose(executor.monitor._dt,1/60,rel_tol=1e-6,abs_tol=1e-10)
            or not reports or any(not math.isclose(r['physics_dt_s'],1/60,rel_tol=1e-6,abs_tol=1e-10)
                                  for r in reports)):
        raise RuntimeError('Carry restore lacks fresh60Hz unchanged-reference physical holding')
    executor._event('carry_timestep_verified',physics_step=e['physics_step'],actual_dt_s=executor.monitor._dt,
                    native_properties=expected,contact_evidence=e,
                    native_endpoint_hold_pending=True)
