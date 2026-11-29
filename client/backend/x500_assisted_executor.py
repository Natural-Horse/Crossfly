"""Case-independent visual pickup; CuRobo moves the arm, the object follows it.

Assistance is explicit in evidence and recordings. It never certifies force
closure and never writes robot, aircraft, or joint poses.
"""
import time

import numpy as np

from x500_so100_robot import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME
from x500_grasp_deadlines import check_pickup_deadlines


class AssistedGraspDriver:
    def __init__(self, executor):
        from x500_assisted_attachment import AssistedAttachment
        self.executor = executor
        self.attachment = AssistedAttachment(executor.stage, executor.controller._dc,
            executor.configured_target_path, executor.robot_path + '/base_link/so100_gripper')
        self.prepared = False
        self.initial_com = None
        self.lift_verified = False

    @property
    def attached(self):
        return self.attachment.attached

    def _evidence(self, dt):
        e = self.executor
        target = self.attachment.body_state(e.configured_target_path)
        self.physics_step = getattr(self, 'physics_step', 0) + 1
        if self.initial_com is None:
            self.initial_com = np.asarray(target['com_world_m']).copy()
        lift = float(np.asarray(target['com_world_m'])[2] - self.initial_com[2])
        return {'ready': True, 'native_valid': False, 'robot_collision_valid': None,
                'execution_mode': 'assisted', 'attachment_mode': 'kinematic_follow',
                'physics_step': self.physics_step, 'physics_time_s': e.elapsed,
                'target': target, 'target_lift_m': lift,
                'assisted_attachment_verified': self.attached,
                'assisted_lift_verified': self.lift_verified,
                'assisted_object_pose_writes': self.attachment.pose_write_count,
                'contact_verified': False, 'bilateral_contact': False,
                'lift_verified': False, 'holding_verified': False,
                'grip_retained': False, 'lift_milestone_verified': False,
                'jaw_normal_forces_n': {'fixed': 0., 'moving': 0.},
                'other_target_support_contacts': [], 'error': None}

    def _attach(self):
        from x500_carry_envelope import assisted_payload_cover, ASSISTED_DRIFT_M, ASSISTED_ROTATION_RAD
        e = self.executor
        reference = self.attachment.attach()
        coverage = e.raw_payload_coverage
        e.payload_spheres = assisted_payload_cover(e.raw_payload_spheres[e.target_key], reference)
        e.flight_payload_spheres = e.payload_spheres
        e.payload_coverage = {'cell_size_m': coverage['cell_size_m'],
            'padding_m': coverage['padding_m_by_link'][e.target_key],
            'total_spheres': coverage['total_spheres'], 'source_sha256': coverage['native_geometry_sha256']}
        e.payload_transfer = {'target_path': e.target_path, 'physical_attachment': False,
            'assisted_attachment': True, 'attachment_mode': 'kinematic_follow',
            'collision_model_link': 'so100_gripper', 'actual_contact_verified': False,
            'target_coverage': coverage, 'reference': reference,
            'maximum_relative_drift_m': ASSISTED_DRIFT_M,
            'maximum_relative_rotation_rad': ASSISTED_ROTATION_RAD,
            'sphere_inflation': 'Explicit small USD/native synchronization allowance',
            'static_world_retained': True, 'motion_stage': 'assisted_carry'}
        # Kinematic objects exert no physical weight on the aircraft. Geometry
        # remains attached for planning, but payload_body is intentionally None.
        e.payload_body = None
        position, quaternion, _, _ = e.controller._read_state()
        from x500_runtime_base import _yaw_from_quat_xyzw
        e.hold_position, e.hold_yaw = position.copy(), _yaw_from_quat_xyzw(quaternion)
        self.lift_origin = position.copy()
        e._event('assisted_attachment_created', reference=reference,
                 attachment_mode='kinematic_follow', physical_grasp_verified=False,
                 payload_sphere_count=len(e.payload_spheres))
        e._phase('assisted_lift')

    def _lift(self, dt, position, velocity, angular_velocity):
        e = self.executor
        duration, height = 3.0, .09
        s = min(e.phase_elapsed / duration, 1.)
        blend = 10*s**3 - 15*s**4 + 6*s**5
        derivative = (30*s**2 - 60*s**3 + 30*s**4) / duration
        acceleration = (60*s - 180*s**2 + 120*s**3) / duration**2
        e.hold_position = self.lift_origin + [0., 0., height*blend]
        e.hold_velocity = np.array([0., 0., height*derivative])
        e.hold_acceleration = np.array([0., 0., height*acceleration])
        joint_speed = [abs(float(e.controller._dc.get_dof_velocity(e.controller._gripper_dofs[n])))
                       for n in ARM_JOINT_NAMES]
        settled = (s == 1. and e.evidence['target_lift_m'] >= .08 and
                   np.linalg.norm(position-e.hold_position) < .02 and
                   np.linalg.norm(velocity) < .05 and np.linalg.norm(angular_velocity) < .1 and
                   max(joint_speed) < .03)
        e.stable_elapsed = e.stable_elapsed + dt if settled else 0.
        if e.stable_elapsed >= .5:
            self.lift_verified = True
            e._event('assisted_lift_completed', target_lift_m=e.evidence['target_lift_m'],
                     physical_lift_verified=False)
            e._plan([], carrying=True)
        elif e.phase_elapsed > duration + 15:
            raise TimeoutError('Assisted lift reference did not settle')

    def step(self, dt):
        e = self.executor
        if e.phase in ('idle', 'failed'):
            return
        e.elapsed += dt
        e.phase_elapsed += dt
        try:
            if e.error:
                raise RuntimeError(e.error)
            if not self.prepared:
                if e.phase != 'prepare' or e.collision_model is None:
                    return
                self.attachment.prepare()
                self.prepared = True
            if self.attached:
                self.attachment.update()
            e.evidence = self._evidence(dt)
            check_pickup_deadlines(e.phase, e.phase_elapsed,
                time.monotonic()-e.phase_started_monotonic,
                time.monotonic()-e.pickup_started_monotonic)
            position, quaternion, velocity, angular_velocity = e.controller._read_state()
            if not all(np.isfinite(v).all() for v in (position, quaternion, velocity, angular_velocity)):
                raise RuntimeError('Assisted demo received nonfinite aircraft state')
            # The demo tolerates visually insignificant base wobble. Native
            # world/self geometry still qualifies every planned arm trajectory.
            if e.hold_position is not None and np.linalg.norm(position-e.hold_position) > .05:
                raise RuntimeError('Aircraft left the assisted arm motion reference')
            if e.phase == 'prepare' and e.collision_model is not None:
                e._ego(e.standard_position, e.standard_yaw, 'standard_stable')
            elif e.phase == 'ego_publication':
                if e._response() is not None:
                    e._phase('ego_arrival')
            elif e.phase == 'ego_arrival':
                if e._stable(position, quaternion, velocity, angular_velocity, dt):
                    e._phase(e.after_goal)
            elif e.phase == 'standard_stable':
                e._begin_grasp_placement()
            elif e.phase == 'grasp_placement':
                if e._placement_task.done():
                    e._accept_grasp_placement()
            elif e.phase == 'open_fingers':
                q = float(e.controller._dc.get_dof_position(e.controller._gripper_dofs[GRIPPER_JOINT_NAME]))
                e.stable_elapsed = e.stable_elapsed + dt if abs(q-e.placement['gripper_open_rad']) <= .02 else 0.
                if e.stable_elapsed >= .5:
                    e._ego(e.placement['open_base_position_world_m'], e.standard_yaw, 'approach_stable')
            elif e.phase == 'approach_stable':
                e._plan([{'name': 'grasp', 'kind': 'cspace', 'goal_q': list(e.grasp_q)}])
            elif e.phase == 'arm_planning':
                if e._response() is not None:
                    e._accept_plan()
            elif e.phase == 'arm_execution':
                e._execute_arm(dt)
            elif e.phase == 'contact_approach_audit':
                if e._response() is not None:
                    e._accept_contact_approach()
            elif e.phase == 'contact_approach':
                e._execute_contact_approach(dt, position, quaternion, velocity, angular_velocity)
            elif e.phase == 'close_fingers':
                q, dq = e.closing_reference.sample(e.phase_elapsed)
                e.controller._gripper_position_targets[GRIPPER_JOINT_NAME] = q
                e.joint_velocity_targets[GRIPPER_JOINT_NAME] = dq
                actual = float(e.controller._dc.get_dof_position(e.controller._gripper_dofs[GRIPPER_JOINT_NAME]))
                if e.phase_elapsed >= e.closing_reference.duration and abs(actual-q) < .05:
                    self._attach()
                elif e.phase_elapsed > e.closing_reference.duration + 5:
                    raise TimeoutError('Assisted closing drive did not reach its geometric aperture')
            elif e.phase == 'assisted_lift':
                self._lift(dt, position, velocity, angular_velocity)
            elif e.phase == 'carry_selection':
                if e._carry_selection_task.done():
                    e._accept_carry_selection()
            elif e.phase == 'verify_lift':
                if not self.attached or not self.lift_verified:
                    raise RuntimeError('Assisted attachment/lift lifecycle was lost')
                e._ego(e.standard_position, e.standard_yaw, 'complete')
            elif e.phase == 'complete':
                e.controller._write_scene_object_command_state(e.command_id, 'success',
                    message='Assisted pickup completed; EGO returned to the standard waypoint',
                    extra={'robot_kind': 'x500_so100', 'executed': True, 'execution_mode': 'assisted',
                           'attachment_mode': 'kinematic_follow', 'assisted_grasp_verified': True,
                           'assisted_lift_verified': self.lift_verified, 'physical_grasp_verified': False,
                           'contact_verified': False, 'holding_verified': False,
                           'physical_control_valid': True, 'contact_evidence': e.evidence})
                e._phase('carrying')
            elif e.phase == 'carrying' and not self.attached:
                raise RuntimeError('Assisted carried-object attachment was lost')
        except Exception as error:
            e.fail(str(error))
