"""Teleport-held aircraft and visual arm targets in URDF base_link coordinates.

Planning uses robot proprioception and CAD. The evaluator-owned object is bound
to the actual hand after closure for assisted carrying, and released at place.
Scene geometry is recorded privately for metrics, never sent to the policy.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import uuid
import xml.etree.ElementTree as ET

import numpy as np

from x500_eval_assisted_manipulation import (
    X500EvalAssistedManipulationExecutor, _Driver, validate_arm_trajectory,
    UsdHandAttachment,
)
from x500_eval_manipulation_protocol import ManipulationMailbox, atomic_json
from x500_eval_manipulation_runtime import ManipulationRuntime, OperationOutcome
from x500_so100_robot import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME, URDF_PATH, FLIGHT_FOLDED


def assisted_grasp_gate(tcp_world, geometry_center_world):
    tcp, center = np.asarray(tcp_world, dtype=float), np.asarray(geometry_center_world, dtype=float)
    if tcp.shape != (3,) or center.shape != (3,) or not np.isfinite([tcp, center]).all():
        raise ValueError('Evaluator grasp requires finite TCP and geometry center vectors')
    distance = float(np.linalg.norm(tcp - center))
    return {'threshold_m': .035, 'distance_m': distance, 'passed': distance <= .035,
            'reference': 'actual calibrated TCP to signature-selected asset body world AABB center after closure',
            'ground_truth_access': 'evaluator_only'}


def robot_grasp_calibration():
    """Deployment default from original robot CAD, independent of scene/object."""
    from x500_grasp_geometry import SO100GraspGeometry
    from x500_grasp_candidates import NOMINAL_GRASP_Q
    geometry = SO100GraspGeometry(finger_section_offset_m=.020)
    transform = geometry.forward_kinematics(NOMINAL_GRASP_Q)
    r = transform[:3, :3]
    # Davenport symmetric eigenproblem, xyzw convention; robust also at pi.
    matrix = np.array([
        [r[0,0]-r[1,1]-r[2,2], r[0,1]+r[1,0], r[0,2]+r[2,0], r[2,1]-r[1,2]],
        [r[0,1]+r[1,0], r[1,1]-r[0,0]-r[2,2], r[1,2]+r[2,1], r[0,2]-r[2,0]],
        [r[0,2]+r[2,0], r[1,2]+r[2,1], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
        [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], np.trace(r)]])
    _, vectors = np.linalg.eigh(matrix)
    xyzw = vectors[:, -1]
    if xyzw[3] < 0: xyzw = -xyzw
    # The reference section defines a single calibrated grasp point, rather
    # than treating the so100_gripper link origin as the finger aperture.
    offset = geometry.local_section(.65)['center']
    return {'quaternion_wxyz': [float(xyzw[3]), *map(float, xyzw[:3])],
            'nominal_grasp_center_base_m': (transform[:3, 3] + transform[:3, :3] @ offset).tolist(),
            'tcp_offset_tool_m': geometry.local_section(.65)['center'].tolist(),
            'jaw_open_rad': 1.25, 'jaw_close_rad': 0.,
            'source': 'original_SO100_STL_section_20mm_at_0.65rad_and_nominal_URDF_orientation'}


class X500EvalBaseManipulationExecutor(X500EvalAssistedManipulationExecutor):
    """Reuse measured arm drive trajectories only; replace all task geometry."""
    def __init__(self, controller, robot_path, config):
        if config.get('tcp_frame') != 'base_link' or config.get('tcp_units') != 'm':
            raise ValueError('Position-held base commands require base_link/metres')
        if config.get('fixed_base_grasp') is not True:
            raise ValueError('Fixed-base manipulation must be explicitly enabled')
        self.controller, self.robot_path = controller, str(robot_path)
        self.runtime = Path(config.get('runtime_root', Path(controller._model_state_file).parent))
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.calibration = robot_grasp_calibration()
        self.relative_approach_mode = config.get('relative_approach_mode', 'fixed_base')
        if self.relative_approach_mode not in ('fixed_base', 'calibrated_teleport'):
            raise ValueError('Unknown relative_approach_mode')
        self._approach_private = None
        self.phase, self.error, self.command_id = 'idle', '', None
        self.execution_mode = 'assisted'
        self.assisted = self.payload_body = self.monitor = self.payload_transfer = None
        self.flight_payload_spheres = None
        self.collision_model = None
        self.relax_collision_checks = True
        self.hold_position = self.hold_yaw = None
        self.hold_velocity, self.hold_acceleration = np.zeros(3), np.zeros(3)
        self.joint_velocity_targets = {n: 0. for n in (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME)}
        self._request = self._pending = self._trajectory = None
        self._records, self.evidence = {}, {}
        self.elapsed = self.phase_elapsed = self._stable_elapsed = 0.
        self.base_held = False
        self._frozen_position = self._frozen_quaternion = None
        self._attachment = None
        self.configured_target_path = config.get('target_path')
        self._pick_anchor_local = None
        self._pick_complete = self._place_complete = False
        self._evaluation_events = []
        self._mailbox = ManipulationMailbox(config['request_file'], config['response_file'])
        self._runtime = ManipulationRuntime(self._mailbox, _Driver(self), set_owner=self._set_owner, on_failure=self.fail)
        self._lock_names = [j.get('name') for j in ET.parse(URDF_PATH).getroot().findall('joint')
                            if j.get('type') != 'fixed' and j.get('name') not in ARM_JOINT_NAMES]

    @property
    def attached(self):
        return self._attachment is not None and self._attachment.attached

    @property
    def attachment(self):
        if self._attachment is None:
            import omni.usd
            if not self.configured_target_path:
                raise ValueError('Assisted attachment requires evaluator-owned target_path')
            self._attachment = UsdHandAttachment(omni.usd.get_context().get_stage(), self.configured_target_path, self._hand_world)
        return self._attachment

    def _set_owner(self, owner):
        # Keep navigation excluded after freeze and after close. An explicit
        # release operation is needed before any subsequent navigation.
        self.controller._eval_manipulation_owner = ('manipulation' if self.base_held and owner == 'navigation' else owner)

    def snapshot(self):
        dc = self.controller._dc
        return {'frame': 'base_link', 'units': 'm', 'phase': self.phase,
                'base_fixed': self.base_held,
                'arm_q': [float(dc.get_dof_position(self.controller._gripper_dofs[n])) for n in ARM_JOINT_NAMES],
                'jaw_q': float(dc.get_dof_position(self.controller._gripper_dofs[GRIPPER_JOINT_NAME])),
                'scene_state_sent_to_policy': False, 'scene_geometry_used_for_planning': False, 'physical_grasp_verified': False}

    def evaluation_telemetry(self):
        return {'frame': 'base_link', 'units': 'm', 'phase': self.phase,
                'owner': self.controller._eval_manipulation_owner,
                'requires_preparation': False, 'base_fixed': self.base_held,
                'execution_mode': 'fixed_base', 'manipulation_semantics': 'assisted',
                'physical_grasp_verified': False}

    def _evidence(self):
        return {'execution_mode': 'assisted', 'physical_grasp_verified': False,
                'base_fixed': self.base_held, 'assisted_attachment_verified': self.attached,
                'object_pose_writes': self._attachment.pose_write_count if self._attachment else 0}

    def _freeze(self):
        position, quaternion, _, _ = self._body()
        self.base_held = True
        self._frozen_position, self._frozen_quaternion = position.copy(), quaternion.copy()
        self.controller._hold_relative_base()
        self._latch_hold()

    def _start(self, request):
        self._request, self.command_id = request, request.request_id
        self._approach_private = None
        self._records = {'execution_mode': 'assisted', 'physical_grasp_verified': False,
                         'scene_state_sent_to_policy': False, 'scene_geometry_used_for_planning': False}
        if request.operation == 'freeze_base':
            if self.base_held:
                raise RuntimeError('Base is already frozen')
            self._freeze()
            self._phase('base_freezing')
            return
        if request.operation == 'release_base':
            if not self.base_held or self.phase not in ('base_ready', 'base_done', 'base_placed'):
                raise RuntimeError('Only an idle frozen base can be released')
            self.base_held = False
            self.hold_position = self.hold_yaw = None
            self.controller._release_relative_base()
            self._phase('base_released')
            return
        if request.operation not in ('pick_base', 'place_base') or self.phase != 'base_ready' or not self.base_held:
            raise RuntimeError('pick_base/place_base requires completed freeze_base and a fresh perception target')
        if request.operation == 'pick_base' and (self.attached or self._pick_complete):
            raise RuntimeError('Pickup already completed in this episode')
        if request.operation == 'place_base' and not self.attached:
            raise RuntimeError('Placement requires an attached payload')
        self._pick_tcp = list(request.tcp_position)
        self._records['tcp_position_base_m'] = self._pick_tcp
        self._records['calibration'] = dict(self.calibration)
        self._record_evaluation('requested')
        if self.relative_approach_mode == 'calibrated_teleport':
            self._start_calibrated_approach()
            return
        self._start_arm_operation()

    def _start_arm_operation(self):
        if self._request.operation == 'pick_base':
            self._start_jaw(self.calibration['jaw_open_rad'], 'base_plan', opening=True)
        else:
            self._send_base_plan()

    def _start_calibrated_approach(self):
        """Translate from perception plus robot FK, never from a scene object."""
        from x500_grasp_geometry import quaternion_rotation_xyzw
        before, quat, _, _ = self._body()
        rotation = quaternion_rotation_xyzw(quat)
        original = np.asarray(self._request.tcp_position, dtype=float)
        desired = np.asarray(self.calibration['nominal_grasp_center_base_m'], dtype=float)
        delta = original - desired
        self._phase('base_approach')
        expected, frozen_quat = self.controller._translate_manipulation_base(delta)
        self._approach_private = {
            'mode': 'calibrated_teleport', 'input_point_base_before_m': original.tolist(),
            'planned_point_base_after_m': desired.tolist(), 'delta_base_m': delta.tolist(),
            'body_before_world_m': before.tolist(), 'body_before_quaternion_xyzw': quat.tolist(),
            'body_expected_world_m': np.asarray(expected).tolist(),
            'body_expected_quaternion_xyzw': np.asarray(frozen_quat).tolist(),
            'predicted_static_target_world_m': (before + rotation @ original).tolist(),
            'robot_calibration_source': self.calibration['source'], 'scene_geometry_used': False}
        self._pick_tcp = desired.tolist()
        self._approach_tick_pending = True
        self._records['relative_approach_mode'] = self.relative_approach_mode
        self._records['planned_tcp_position_base_m'] = desired.tolist()

    def _finish_calibrated_approach(self, dt):
        from x500_grasp_geometry import quaternion_rotation_xyzw
        self.phase_elapsed += dt
        position, quat, velocity, angular = self._body()
        info = self._approach_private
        expected = np.asarray(info['body_expected_world_m'])
        expected_quat = np.asarray(info['body_expected_quaternion_xyzw'])
        position_error = float(np.linalg.norm(position-expected))
        rotation_error = 2*math.acos(float(np.clip(abs(np.dot(quat, expected_quat)), 0., 1.)))
        if position_error > 1e-4 or rotation_error > 1e-4 or np.linalg.norm(velocity) > .01 or np.linalg.norm(angular) > .03:
            if self.phase_elapsed > 5.: raise TimeoutError('Native manipulation translation did not reach its exact held pose')
            return
        preserved = position + quaternion_rotation_xyzw(quat) @ np.asarray(self._pick_tcp)
        target_error = float(np.linalg.norm(preserved-np.asarray(info['predicted_static_target_world_m'])))
        if target_error > 2e-4:
            raise RuntimeError('Manipulation translation changed the predicted static world target')
        info.update(body_actual_world_m=position.tolist(), body_actual_quaternion_xyzw=quat.tolist(),
                    body_translation_error_m=position_error, body_rotation_error_rad=rotation_error,
                    static_target_transform_error_m=target_error)
        self._frozen_position, self._frozen_quaternion = position.copy(), quat.copy()
        self._latch_hold()
        self._record_evaluation('approach_completed')
        self._start_arm_operation()

    def _complete_with_optional_retreat(self, terminal_phase):
        if self.relative_approach_mode != 'calibrated_teleport':
            self._finalize_completed(terminal_phase)
            return
        from x500_grasp_geometry import quaternion_rotation_xyzw
        position, quat, _, _ = self._body()
        original = np.asarray(self._approach_private['body_before_world_m'])
        delta = quaternion_rotation_xyzw(quat).T @ (original-position)
        self._record_evaluation('before_retreat')
        self._phase('base_retreat')
        expected, frozen_quat = self.controller._translate_manipulation_base(delta)
        self._approach_private['retreat'] = {'delta_base_m':delta.tolist(),
            'body_before_world_m':position.tolist(), 'body_expected_world_m':np.asarray(expected).tolist(),
            'body_expected_quaternion_xyzw':np.asarray(frozen_quat).tolist()}
        self._retreat_terminal_phase = terminal_phase
        self._retreat_tick_pending = True

    def _finish_calibrated_retreat(self, dt):
        self.phase_elapsed += dt
        position, quat, velocity, angular = self._body()
        original = np.asarray(self._approach_private['body_before_world_m'])
        original_quat = np.asarray(self._approach_private['body_before_quaternion_xyzw'])
        pos_error = float(np.linalg.norm(position-original))
        rot_error = 2*math.acos(float(np.clip(abs(np.dot(quat, original_quat)),0.,1.)))
        if pos_error > 1e-4 or rot_error > 1e-4 or np.linalg.norm(velocity) > .01 or np.linalg.norm(angular) > .03:
            if self.phase_elapsed > 5.: raise TimeoutError('Native manipulation retreat did not restore the original held pose')
            return
        if self.attached: self.attachment.update()
        self._approach_private['retreat'].update(body_actual_world_m=position.tolist(),
            body_actual_quaternion_xyzw=quat.tolist(), body_translation_error_m=pos_error,
            body_rotation_error_rad=rot_error)
        self._frozen_position, self._frozen_quaternion = position.copy(), quat.copy()
        self._latch_hold()
        self._record_evaluation('retreat_completed')
        self._finalize_completed(self._retreat_terminal_phase)

    def _finalize_completed(self, terminal_phase):
        if terminal_phase == 'base_done':
            self._pick_complete = True
            self._records.update(executed=True, assisted_grasp_verified=self.attached, physical_grasp_verified=False)
        else:
            self._place_complete = True
            self._records.update(executed=True, place_verified=not self.attached, physical_grasp_verified=False)
        self._record_evaluation('completed')
        self._phase(terminal_phase)

    def _send_base_plan(self):
        dc = self.controller._dc
        q = [float(dc.get_dof_position(self.controller._gripper_dofs[n])) for n in ARM_JOINT_NAMES]
        dq = [float(dc.get_dof_velocity(self.controller._gripper_dofs[n])) for n in ARM_JOINT_NAMES]
        from x500_runtime_base import INVALID_HANDLE
        locks = {}
        for name in self._lock_names:
            handle = dc.find_articulation_dof(self.controller._articulation, name)
            if handle == INVALID_HANDLE:
                raise RuntimeError('Missing actual joint ' + name)
            locks[name] = float(dc.get_dof_position(handle))
        identity = {'schema_version': 1, 'command_id': self.command_id,
                    'request_id': uuid.uuid4().hex, 'kind': 'eval_base_arm_plan'}
        self._plan_input = self.runtime / ('base_arm_' + identity['request_id'] + '.request.json')
        self._plan_output = self.runtime / ('base_arm_' + identity['request_id'] + '.result.json')
        atomic_json(self._plan_input, {**identity, 'current_q': q, 'current_velocity': dq,
            'lock_joints': locks, 'state_timestamp': time.time(), 'tcp_position': self._pick_tcp,
            'tcp_offset_tool_m': self.calibration['tcp_offset_tool_m'],
            'quaternion_wxyz': self.calibration['quaternion_wxyz'],
            'frame': 'base_link', 'tool_frame': 'so100_gripper'})
        atomic_json(self.runtime / 'x500_grasp_request.json', {**identity,
            'plan_request_path': str(self._plan_input), 'plan_output_path': str(self._plan_output)})
        self._pending, self._arm_start = identity, q
        self._arm_next = 'base_close' if self._request.operation == 'pick_base' else 'base_open_place'
        self._phase('arm_planning')

    def _poll_plan(self):
        path = self.runtime / 'x500_grasp_response.json'
        if not path.exists(): return
        response = json.loads(path.read_text())
        if any(response.get(k) != self._pending[k] for k in ('command_id', 'request_id', 'kind')): return
        if response.get('status') == 'error':
            raise RuntimeError('Base-frame CuRobo solve failed: ' + str(response.get('error')))
        if response.get('status') != 'planned' or not self._plan_output.exists(): return
        result = json.loads(self._plan_output.read_text())
        if any(result.get(k) != self._pending[k] for k in ('command_id', 'request_id', 'kind')) or result.get('status') != 'success':
            raise RuntimeError('Base-frame planner result identity mismatch')
        self._arm_goal = list(result['goal_q'])
        self._trajectory, self._trajectory_dt = validate_arm_trajectory(result['trajectory'], self._arm_start, self._arm_goal)
        self._records['planner_receipt'] = result['planner_receipt']
        self._phase('arm_execution')

    def _then(self, phase):
        if phase == 'base_plan': self._send_base_plan()
        elif phase == 'base_close':
            self._jaw_start = float(self.controller._dc.get_dof_position(self.controller._gripper_dofs[GRIPPER_JOINT_NAME]))
            self._phase('base_closing')
        elif phase == 'base_attach':
            event = self._record_evaluation('before_attachment')
            if not event['assisted_grasp_gate']['passed']:
                self._records.update(executed=True, assisted_grasp_verified=False)
                raise RuntimeError('Assisted grasp rejected: closed TCP exceeds 3.5 cm from target geometry center')
            anchor_world = np.r_[self.calibration['tcp_offset_tool_m'], 1.] @ self._hand_world()
            self._pick_anchor_local = anchor_world @ np.linalg.inv(self.attachment.world())
            self.attachment.attach()
            self._record_evaluation('after_attachment')
            self._send_plan(FLIGHT_FOLDED, 'base_picked')
        elif phase == 'base_picked':
            self._complete_with_optional_retreat('base_done')
        elif phase == 'base_open_place':
            self._start_jaw(self.calibration['jaw_open_rad'], 'base_release_payload', opening=True)
        elif phase == 'base_release_payload':
            self._record_evaluation('before_release')
            self.attachment.release()
            self._record_evaluation('after_release')
            self._send_plan(FLIGHT_FOLDED, 'base_placed')
        elif phase == 'base_placed':
            self._complete_with_optional_retreat('base_placed')
        else: raise RuntimeError('Unexpected fixed-base phase: ' + str(phase))

    def _advance(self, dt):
        if not math.isfinite(dt) or dt <= 0: return
        if self.attached: self.attachment.update()
        if self.phase == 'base_retreat':
            if self._retreat_tick_pending:
                self._retreat_tick_pending = False
                return
            self._finish_calibrated_retreat(dt)
            return
        if self.phase == 'base_approach':
            if self._approach_tick_pending:
                self._approach_tick_pending = False
                return
            self._finish_calibrated_approach(dt)
            return
        if self.base_held:
            position, quat, velocity, angular = self._body()
            deviation = float(np.linalg.norm(position-self._frozen_position))
            angle = 2*math.acos(float(np.clip(abs(np.dot(quat, self._frozen_quaternion)), 0., 1.)))
            if deviation > .02 or angle > .05:
                raise RuntimeError('Actual held base moved beyond 2cm/0.05rad')
            if self.phase == 'base_freezing':
                self.phase_elapsed += dt
                self._stable_elapsed = self._stable_elapsed+dt if np.linalg.norm(velocity) < .01 and np.linalg.norm(angular) < .03 else 0.
                if self._stable_elapsed >= .3: self._phase('base_ready')
                elif self.phase_elapsed > 5.: raise TimeoutError('Native base did not settle under position hold')
                return
        if self.phase == 'base_closing':
            self.phase_elapsed += dt
            u = min(self.phase_elapsed/1.5, 1.)
            self.controller._gripper_position_targets[GRIPPER_JOINT_NAME] = self._jaw_start + u*(self.calibration['jaw_close_rad']-self._jaw_start)
            if self.phase_elapsed >= 2.:
                self._then('base_attach')
            return
        super()._advance(dt)

    def _outcome(self):
        if self.error: return OperationOutcome(False, self._records, error=self.error)
        if self._request is not None and self.phase in ('base_ready', 'base_done', 'base_placed', 'base_released'):
            return OperationOutcome(True, dict(self._records), grasp_verified=self.attached)
        return None

    def close(self):
        if self.attached: self.attachment.release()
        self.base_held = False

    def _record_evaluation(self, stage_name):
        """Private evaluator artifact; never copied into the policy receipt."""
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics
        from x500_assisted_attachment import rigid_matrix
        from x500_target_mesh_selection import collect_target_meshes
        position, quat, _, _ = self._body()
        prim = self.attachment.prim
        cache = UsdGeom.XformCache()
        root = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        # Use actual mesh vertices and hierarchy transforms, not authored extents
        # or a root origin that may differ from the visible object's center.
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        mesh_count = 0
        selected_meshes,mesh_selection = collect_target_meshes(prim,cache)
        for path,points in selected_meshes:
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim.GetStage().GetPrimAtPath(path)), dtype=float)
            world = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
            low, high = np.minimum(low, world.min(axis=0)), np.maximum(high, world.max(axis=0))
            mesh_count += 1
        if not mesh_count: raise RuntimeError('Evaluator target has no actual Mesh.points')
        center = (low+high)/2
        bottom = np.array([center[0], center[1], low[2]])
        bodies = []
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                matrix = np.asarray(cache.GetLocalToWorldTransform(child), dtype=float)
                bodies.append({'path':str(child.GetPath()), 'origin_world_m':matrix[3,:3].tolist(),
                               'matrix_world':matrix.tolist(), 'transform_source':'USD_XformCache_row_vector'})
        obj = {'root_prim':str(prim.GetPath()), 'root_origin_world_m':root[3,:3].tolist(),
               'root_matrix_world':root.tolist(), 'matrix_convention':'row_vector',
               'geometry_center_world_m':center.tolist(), 'geometry_center_semantics':'selected_asset_body_world_AABB_center',
               'geometry_aabb_min_world_m':low.tolist(), 'geometry_aabb_max_world_m':high.tolist(),
               'geometry_source':'signature_selected_actual_Mesh.points_with_full_USD_hierarchy_transform',
               'mesh_selection':mesh_selection,
               'bottom_center_world_m':bottom.tolist(), 'bottom_center_semantics':'world_AABB_bottom_center',
               'rigid_bodies':bodies, 'attached':self.attached}
        if self._pick_anchor_local is not None:
            obj['placement_anchor_world_m'] = (self._pick_anchor_local @ root)[:3].tolist()
            obj['placement_anchor_semantics'] = 'captured_calibrated_grasp_point_in_object_local_frame'
        hand = self._hand_world()
        self._evaluation_events.append({'operation':self._request.operation, 'stage':stage_name,
            'request_id':self._request.request_id, 'wall_time':time.time(),
            'requested_tcp_base_m':list(self._request.tcp_position),
            'planned_tcp_base_m':list(self._pick_tcp),
            'relative_approach':json.loads(json.dumps(self._approach_private)),
            'world_from_base':rigid_matrix(position, quat).T.tolist(),
            'world_from_base_convention':'column_vector', 'object':obj,
            'hand_matrix_world':hand.tolist(), 'hand_matrix_convention':'row_vector',
            'tcp_offset_tool_m':self.calibration['tcp_offset_tool_m'],
            'tcp_world_m':(np.r_[self.calibration['tcp_offset_tool_m'],1.]@hand)[:3].tolist(),
            'execution_mode':'assisted', 'physical_grasp_verified':False})
        event = self._evaluation_events[-1]
        if stage_name == 'before_attachment':
            event['assisted_grasp_gate'] = assisted_grasp_gate(event['tcp_world_m'], center)
        atomic_json(self.runtime/'aerialmanip_evidence.json', {'schema_version':1,
            'object_prim':self.configured_target_path, 'events':self._evaluation_events})
        return event
