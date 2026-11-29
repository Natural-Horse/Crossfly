"""Explicit visual X500 pick/place with real CuRobo arm drive trajectories.

The object is a static USD visual. Its affine transform follows the actual
hand after attachment; no contact, friction, payload mass or collision claim
is made. Aircraft movement uses smooth controller references, never pose writes.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time
import uuid
import xml.etree.ElementTree as ET

import numpy as np

from x500_assisted_attachment import rigid_matrix
from x500_eval_manipulation_protocol import ManipulationMailbox, atomic_json, finite_position
from x500_eval_manipulation_runtime import ManipulationRuntime, OperationOutcome
from x500_grasp_candidates import NOMINAL_GRASP_Q, _finger_section_pool
from x500_grasp_geometry import SO100GraspGeometry
from x500_so100_robot import ARM_JOINT_NAMES, FLIGHT_FOLDED, GRIPPER_JOINT_NAME, URDF_PATH


def _position_array(value):
    return np.asarray(finite_position(value.tolist() if isinstance(value, np.ndarray) else value))


def smooth_body_reference(start, goal, elapsed, duration):
    """Quintic P/V/A with zero velocity and acceleration at both endpoints."""
    start, goal = _position_array(start), _position_array(goal)
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(elapsed):
        raise ValueError('assisted body reference requires finite time and positive duration')
    u = float(np.clip(elapsed/duration, 0., 1.))
    delta = goal-start
    s, ds, dds = 10*u**3-15*u**4+6*u**5, 30*u**2-60*u**3+30*u**4, 60*u-180*u**2+120*u**3
    return start+s*delta, ds/duration*delta, dds/(duration*duration)*delta


def validate_arm_trajectory(value, start_q, goal_q):
    if not isinstance(value, dict) or value.get('joint_names') != list(ARM_JOINT_NAMES):
        raise ValueError('assisted arm plan must retain the original five joint names/order')
    arrays = {key: np.asarray(value.get(key), dtype=float) for key in ('position', 'velocity', 'acceleration', 'jerk')}
    shape = arrays['position'].shape
    if len(shape) != 2 or shape[0] < 2 or shape[1] != 5 or any(a.shape != shape or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('assisted arm trajectory must contain finite complete native P/V/A/J samples')
    dt = value.get('dt')
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError('assisted arm trajectory needs its native positive dt')
    if (np.max(np.abs(arrays['position'][0]-start_q)) > .02 or
            np.max(np.abs(arrays['position'][-1]-goal_q)) > .02):
        raise ValueError('assisted arm plan endpoints differ from the actual requested joints')
    return arrays, float(dt)


class UsdHandAttachment:
    """Pure USD attachment; capture preserves the complete visible world pose."""
    def __init__(self, stage, target_path, hand_world):
        from pxr import Gf, Usd, UsdGeom
        self.Gf, self.Usd, self.UsdGeom = Gf, Usd, UsdGeom
        self.stage, self.target_path, self.hand_world = stage, str(target_path), hand_world
        self.prim = stage.GetPrimAtPath(self.target_path)
        if not self.prim.IsValid():
            raise ValueError('assisted target visual is missing: '+self.target_path)
        self.attached, self.pose_write_count = False, 0
        self.object_in_hand = None
        self._op = None

    def world(self):
        return np.asarray(self.UsdGeom.XformCache().GetLocalToWorldTransform(self.prim), dtype=float)

    def attach(self):
        if self.attached:
            raise RuntimeError('assisted object is already attached')
        before = self.world()
        self.object_in_hand = before @ np.linalg.inv(self.hand_world())
        xform = self.UsdGeom.Xformable(self.prim)
        reset = xform.GetResetXformStack()
        if self._op is None:
            self._op = xform.AddTransformOp(opSuffix='x500_eval_assisted')
        xform.SetXformOpOrder([self._op], resetXformStack=reset)
        self.attached = True
        self.update()
        if not np.allclose(self.world(), before, atol=1e-8, rtol=0):
            raise RuntimeError('assisted capture changed the original visible object pose')

    def update(self):
        if not self.attached:
            return
        world = self.object_in_hand @ self.hand_world()
        xform = self.UsdGeom.Xformable(self.prim)
        parent = (np.eye(4) if xform.GetResetXformStack() else
                  np.asarray(self.UsdGeom.XformCache().GetParentToWorldTransform(self.prim), dtype=float))
        local = world @ np.linalg.inv(parent)
        if not self._op.Set(self.Gf.Matrix4d(*local.reshape(-1).tolist())):
            raise RuntimeError('could not update assisted visual relative to the actual hand')
        self.pose_write_count += 1

    def release(self):
        if not self.attached:
            raise RuntimeError('cannot release an unattached visual')
        self.update()
        self.attached = False
        # Keep the last authored local matrix, so release does not move it.
        return self.world()


class _Driver:
    def __init__(self, executor): self.executor = executor
    def start_operation(self, request): self.executor._start(request)
    def step(self, dt): self.executor._advance(dt)
    def operation_outcome(self): return self.executor._outcome()
    def snapshot(self): return self.executor.snapshot()


class X500EvalAssistedManipulationExecutor:
    def __init__(self, controller, robot_path, config):
        import omni.usd
        from pxr import UsdGeom
        if config.get('tcp_frame') != 'world' or config.get('tcp_units') != 'm':
            raise ValueError('assisted evaluation requires the world/metre TCP contract')
        self.controller, self.robot_path = controller, str(robot_path)
        self.stage = omni.usd.get_context().get_stage()
        self.configured_target_path = str(config['target_path'])
        if not self.configured_target_path.startswith('/'):
            raise ValueError('assisted target path must be absolute')
        self.target_name = self.configured_target_path.rsplit('/', 1)[-1]
        self.runtime = Path(config.get('runtime_root', Path(controller._model_state_file).parent))
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.phase, self.error, self.command_id = 'idle', '', None
        self.assisted = self
        self.execution_mode = 'assisted'
        self.payload_body = self.monitor = self.payload_transfer = self.flight_payload_spheres = None
        self.collision_model = {}  # explicit lightweight readiness, not a collision certificate
        self.hold_position = self.hold_yaw = None
        self.hold_velocity, self.hold_acceleration = np.zeros(3), np.zeros(3)
        self.joint_velocity_targets = {n: 0. for n in (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME)}
        self.body_speed = float(config.get('body_speed_m_s', .25))
        self.body_acceleration = float(config.get('body_acceleration_m_s2', .5))
        if not np.isfinite([self.body_speed, self.body_acceleration]).all() or min(self.body_speed, self.body_acceleration) <= 0:
            raise ValueError('assisted body reference speed/acceleration must be positive')
        self.geometry = SO100GraspGeometry(finger_section_offset_m=.020)
        self._sections = _finger_section_pool(self.geometry)
        self._UsdGeom = UsdGeom
        self.attachment = UsdHandAttachment(self.stage, self.configured_target_path, self._hand_world)
        self._request = self._prepared = self._operation_result = None
        self._prepared_consumed = False
        self._pick_complete = self._place_complete = False
        self._pick_anchor_local = None
        self._pending = self._trajectory = None
        self.elapsed = self.phase_elapsed = self._stable_elapsed = 0.
        self._records = {}
        self.evidence = self._evidence()
        self._mailbox = ManipulationMailbox(config['request_file'], config['response_file'])
        self._runtime = ManipulationRuntime(self._mailbox, _Driver(self), set_owner=self._set_owner, on_failure=self.fail)
        tree = ET.parse(URDF_PATH).getroot()
        self._lock_names = [j.get('name') for j in tree.findall('joint') if j.get('type') != 'fixed'
                            and j.get('name') not in ARM_JOINT_NAMES]

    @property
    def attached(self): return self.attachment.attached

    def _set_owner(self, owner): self.controller._eval_manipulation_owner = owner

    def _phase(self, phase):
        self.phase, self.phase_elapsed, self._stable_elapsed = phase, 0., 0.
        self._phase_wall_started = time.monotonic()

    def _body(self):
        position, quat, velocity, angular = self.controller._read_rigid_body_state(self.controller._state_body)
        values = [np.asarray(v, dtype=float) for v in (position, quat, velocity, angular)]
        if not all(np.isfinite(v).all() for v in values):
            raise RuntimeError('assisted operation requires finite actual aircraft state')
        return values

    def _hand_world(self):
        dc = self.controller._dc
        handle = dc.get_rigid_body(self.robot_path+'/base_link/so100_gripper')
        pose = dc.get_rigid_body_pose(handle)
        return rigid_matrix(pose.p, pose.r)

    def _object_state(self):
        from pxr import Gf, Usd
        world = self.attachment.world()
        transform = Gf.Transform(Gf.Matrix4d(*world.reshape(-1).tolist()))
        quat = transform.GetRotation().GetQuat()
        bounds = self._UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide']).ComputeWorldBound(self.attachment.prim).ComputeAlignedRange()
        if bounds.IsEmpty():
            raise RuntimeError('assisted target has no authored visual bounds')
        return {'position_world_m': list(map(float, transform.GetTranslation())),
                'quaternion_xyzw': [*map(float, quat.GetImaginary()), float(quat.GetReal())],
                'matrix_world': world.tolist(),
                'bounds_world_m': [list(map(float, bounds.GetMin())), list(map(float, bounds.GetMax()))],
                'state_source': 'actual USD visual world transform; no dynamic object body'}

    def snapshot(self):
        position, quat, velocity, angular = self._body()
        return {'frame': 'world', 'units': 'm', 'execution_mode': 'assisted',
                'physical_grasp_verified': False, 'phase': self.phase,
                'robot': {'position_world_m': position.tolist(), 'quaternion_xyzw': quat.tolist(),
                          'linear_velocity_world_m_s': velocity.tolist(), 'angular_velocity_world_rad_s': angular.tolist()},
                'object': self._object_state(), 'object_path': self.configured_target_path,
                'hand_matrix_world': self._hand_world().tolist(), 'attached': self.attached}

    def _evidence(self):
        attached = self.attachment.attached if hasattr(self, 'attachment') else False
        return {'execution_mode': 'assisted', 'attachment_mode': 'usd_hand_relative',
                'assisted_attachment_verified': attached, 'assisted_grasp_verified': attached and not self.error,
                'physical_grasp_verified': False, 'contact_verified': False, 'holding_verified': False,
                'grip_retained': attached, 'lift_milestone_verified': False,
                'assisted_pick_completed': self._pick_complete, 'object_pose_writes': self.attachment.pose_write_count}

    def evaluation_telemetry(self):
        ready = self.phase == 'eval_tcp_ready' and self._prepared is not None
        return {'frame': 'world', 'units': 'm', 'owner': self._runtime.owner, 'phase': self.phase,
                'execution_mode': 'assisted', 'attachment_mode': 'usd_hand_relative',
                'requires_preparation': True, 'preparation_supported': True,
                'pick_tcp_position_world_m': copy.deepcopy(self._prepared['selected_tcp_position_world_m']) if ready else None,
                'prepared_generation': self._prepared['generation'] if ready else None,
                'pick_tcp_source': self._prepared.get('tcp_source') if ready else None,
                'assisted_grasp_verified': self.attached, 'physical_grasp_verified': False,
                'released': self._place_complete}

    def _latch_hold(self):
        position, quat, _, _ = self._body()
        x, y, z, w = quat
        self.hold_position = position.copy()
        self.hold_yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        self.hold_velocity.fill(0.)
        self.hold_acceleration.fill(0.)

    def _take_body_control(self):
        # Navigation's pinned waypoint has priority in the parent follower.
        # Release only that reference, keeping this callback's actual pose as
        # our initial hold; never reset an aircraft, joint or object state.
        self._latch_hold()
        self.controller._start_pose_snap_hold = False
        self.controller._start_pose_snap_release_pending = False
        self.controller._start_pose_snap_position = None
        self.controller._reset_ego_follow_state()
        self.controller._target_position = self.hold_position.copy()
        self.controller._target_yaw = self.hold_yaw
        self.controller._ego_target_yaw_rate = 0.

    def _start(self, request):
        self._request, self.command_id, self._operation_result = request, request.request_id, None
        self._operation_wall_started = time.monotonic()
        self._take_body_control()
        if request.operation in {'prepare_pick_tcp', 'prepare_pick_grounded'}:
            if self.phase != 'idle': raise RuntimeError('assisted preparation requires an idle episode')
            self._standard_position, self._standard_yaw = self.hold_position.copy(), self.hold_yaw
            obj = self._object_state()
            low, high = map(np.asarray, obj['bounds_world_m'])
            base_quat = [0., 0., math.sin(self.hold_yaw/2), math.cos(self.hold_yaw/2)]
            failures = []
            for section in self._sections:
                point = ((low+high)/2 if request.operation == 'prepare_pick_tcp'
                         else np.asarray(request.tcp_position, dtype=float).copy())
                if request.operation == 'prepare_pick_tcp':
                    point[2] -= section.finger_section_offset_m
                if np.any(point <= low) or np.any(point >= high): continue
                try:
                    placement = section.plan(NOMINAL_GRASP_Q, low, high, base_quat_xyzw=base_quat,
                                             grasp_point_world=point, open_clearance_m=.012)
                except ValueError as error:
                    failures.append(str(error)); continue
                self.geometry, self._placement = section, placement
                break
            else:
                raise RuntimeError('original SO100 jaw geometry cannot fit the authored target bbox: '+str(failures))
            self._prepared_world = np.asarray(obj['matrix_world'])
            self._prepared = {'selected_tcp_position_world_m': list(placement['grasp_point_world_m']),
                'frame': 'world', 'units': 'm', 'generation': request.request_id,
                'tcp_source': ('rynnbrain_predicted_box_center' if request.operation == 'prepare_pick_grounded'
                               else 'authored_USD_bbox_original_SO100_section'),
                'execution_mode': 'assisted', 'physical_grasp_verified': False,
                'candidate_evidence': {'source': ('predicted world box center with authored USD bbox and original SO100 STL line section'
                    if request.operation == 'prepare_pick_grounded' else 'authored USD bbox and original SO100 STL line section'),
                    'bbox_world_m': obj['bounds_world_m'], 'placement': copy.deepcopy(placement),
                    'world_collision_checked': False, 'self_collision_checked': False,
                    'physical_target_required': False}}
            self._phase('eval_tcp_ready')
            return
        point = list(finite_position(request.tcp_position))
        if request.operation == 'pick':
            if (self.phase != 'eval_tcp_ready' or self._prepared is None or self._prepared_consumed or
                    point != self._prepared['selected_tcp_position_world_m']):
                raise RuntimeError('assisted pick must consume its latest exact prepared TCP')
            if not np.allclose(self.attachment.world(), self._prepared_world, atol=1e-6, rtol=0):
                raise RuntimeError('authored target moved between assisted preparation and pickup')
            self._prepared_consumed = True
            self._pick_tcp = point
            self._records = {'execution_mode': 'assisted', 'physical_grasp_verified': False,
                             'prepared_generation': self._prepared['generation'], 'requested_anchor_world_m': point}
            self._start_jaw(self._placement['gripper_open_rad'], 'pick_plan', opening=True)
            return
        if request.operation != 'place' or not self._pick_complete or not self.attached:
            raise RuntimeError('assisted placement requires the completed attached pickup')
        self._place_standard_position = self.hold_position.copy()
        self._records = {'execution_mode': 'assisted', 'physical_grasp_verified': False,
                         'requested_anchor_world_m': point, 'place_metric_computed': False}
        self._place_tcp = np.asarray(point)
        self._send_plan(NOMINAL_GRASP_Q, 'place_translate')

    def _start_jaw(self, goal, next_phase, *, opening):
        actual = float(self.controller._dc.get_dof_position(self.controller._gripper_dofs[GRIPPER_JOINT_NAME]))
        self._jaw_start, self._jaw_goal, self._jaw_next = actual, float(goal), next_phase
        self._phase('assisted_open' if opening else 'assisted_close')

    def _start_body(self, goal, next_phase):
        start = self._body()[0]
        goal = _position_array(goal)
        distance = float(np.linalg.norm(goal-start))
        self._body_start, self._body_goal, self._body_next = start.copy(), goal, next_phase
        self._body_duration = max(.5, 1.875*distance/self.body_speed, math.sqrt(5.774*distance/self.body_acceleration))
        self._phase('assisted_body_motion')

    def _send_plan(self, goal, next_phase):
        dc = self.controller._dc
        q = [float(dc.get_dof_position(self.controller._gripper_dofs[n])) for n in ARM_JOINT_NAMES]
        dq = [float(dc.get_dof_velocity(self.controller._gripper_dofs[n])) for n in ARM_JOINT_NAMES]
        locks = {}
        from x500_runtime_base import INVALID_HANDLE
        for name in self._lock_names:
            handle = dc.find_articulation_dof(self.controller._articulation, name)
            if handle == INVALID_HANDLE: raise RuntimeError('assisted planner joint lock unavailable: '+name)
            locks[name] = float(dc.get_dof_position(handle))
        if not np.isfinite([*q, *dq, *locks.values()]).all():
            raise RuntimeError('assisted planner requires finite actual joints')
        identity = {'schema_version': 1, 'command_id': self.command_id, 'request_id': uuid.uuid4().hex,
                    'kind': 'eval_assisted_arm_plan'}
        self._plan_input = self.runtime/('assisted_arm_'+identity['request_id']+'.request.json')
        self._plan_output = self.runtime/('assisted_arm_'+identity['request_id']+'.result.json')
        atomic_json(self._plan_input, {**identity, 'current_q': q, 'current_velocity': dq,
            'goal_q': list(map(float, goal)), 'lock_joints': locks, 'state_timestamp': time.time()})
        atomic_json(self.runtime/'x500_grasp_request.json', {**identity,
            'plan_request_path': str(self._plan_input), 'plan_output_path': str(self._plan_output)})
        self._pending, self._arm_start, self._arm_goal = identity, q, list(goal)
        self._arm_next = next_phase
        self._phase('arm_planning')

    def _poll_plan(self):
        path = self.runtime/'x500_grasp_response.json'
        if not path.exists(): return
        response = json.loads(path.read_text())
        if any(response.get(k) != self._pending[k] for k in ('command_id', 'request_id', 'kind')): return
        if response.get('status') == 'error': raise RuntimeError('assisted CuRobo planning failed: '+str(response.get('error')))
        if response.get('status') != 'planned' or not self._plan_output.exists(): return
        result = json.loads(self._plan_output.read_text())
        if (any(result.get(k) != self._pending[k] for k in ('command_id', 'request_id', 'kind'))
                or result.get('status') != 'success'):
            raise RuntimeError('assisted CuRobo trajectory receipt does not match its native request')
        self._trajectory, self._trajectory_dt = validate_arm_trajectory(result['trajectory'], self._arm_start, self._arm_goal)
        self._records.setdefault('arm_plans', []).append({'request': copy.deepcopy(self._pending),
            'planner_receipt': result.get('planner_receipt'), 'trajectory_file': str(self._plan_output)})
        self._phase('arm_execution')

    def _then(self, phase):
        if phase == 'pick_plan': self._send_plan(NOMINAL_GRASP_Q, 'pick_open_body')
        elif phase == 'pick_open_body': self._start_body(self._placement['open_base_position_world_m'], 'pick_closed_body')
        elif phase == 'pick_closed_body': self._start_body(self._placement['closed_base_position_world_m'], 'pick_close')
        elif phase == 'pick_close': self._start_jaw(self._placement['gripper_closed_rad'], 'pick_attach', opening=False)
        elif phase == 'pick_attach':
            self.attachment.attach()
            world = self.attachment.world()
            self._pick_anchor_local = np.r_[self._pick_tcp, 1.] @ np.linalg.inv(world)
            self._records['attachment_world_state'] = self._object_state()
            self._records['object_in_hand'] = self.attachment.object_in_hand.tolist()
            self._send_plan(FLIGHT_FOLDED, 'pick_return')
        elif phase == 'pick_return': self._start_body(self._standard_position, 'pick_done')
        elif phase == 'pick_done':
            self._pick_complete = True
            self._records['actual_final_state'] = self.snapshot()
            self.hold_position = self.hold_yaw = None
            self.hold_velocity.fill(0.); self.hold_acceleration.fill(0.)
            self._phase('carrying')
        elif phase == 'place_translate':
            current_anchor = (self._pick_anchor_local @ self.attachment.world())[:3]
            self._records['captured_anchor_before_motion_world_m'] = current_anchor.tolist()
            self._start_body(self._body()[0]+self._place_tcp-current_anchor, 'place_open')
        elif phase == 'place_open': self._start_jaw(self._placement['gripper_open_rad'], 'place_release', opening=True)
        elif phase == 'place_release':
            self.attachment.release()
            self._records['actual_release_object'] = self._object_state()
            self._records['actual_release_anchor_world_m'] = (self._pick_anchor_local @ self.attachment.world())[:3].tolist()
            self._send_plan(FLIGHT_FOLDED, 'place_return')
        elif phase == 'place_return': self._start_body(self._place_standard_position, 'place_done')
        elif phase == 'place_done':
            self._place_complete = True
            self._records['actual_final_state'] = self.snapshot()
            self.hold_position = self.hold_yaw = None
            self.hold_velocity.fill(0.); self.hold_acceleration.fill(0.)
            self._phase('place_done')
        else: raise RuntimeError('unknown assisted manipulation continuation: '+str(phase))

    def _advance(self, dt):
        if not math.isfinite(dt) or dt <= 0: return
        self.elapsed += dt; self.phase_elapsed += dt
        try:
            if self.attached: self.attachment.update()
            if self.phase == 'arm_planning':
                if time.monotonic()-self._phase_wall_started > 900.: raise TimeoutError('assisted native CuRobo planning exceeded 900 wall seconds')
                self._poll_plan()
            elif self.phase == 'arm_execution':
                count = len(self._trajectory['position']); duration = (count-1)*self._trajectory_dt
                t = min(self.phase_elapsed, duration)/self._trajectory_dt
                index = min(int(t), count-2); weight = min(t-index, 1.)
                for column, name in enumerate(ARM_JOINT_NAMES):
                    for key, target in (('position', self.controller._gripper_position_targets), ('velocity', self.joint_velocity_targets)):
                        target[name] = float((1-weight)*self._trajectory[key][index, column]+weight*self._trajectory[key][index+1, column])
                dc = self.controller._dc
                q = np.array([dc.get_dof_position(self.controller._gripper_dofs[n]) for n in ARM_JOINT_NAMES])
                speed = np.array([dc.get_dof_velocity(self.controller._gripper_dofs[n]) for n in ARM_JOINT_NAMES])
                settled = self.phase_elapsed >= duration and np.max(np.abs(q-self._arm_goal)) <= .05 and np.max(np.abs(speed)) <= .1
                self._stable_elapsed = self._stable_elapsed+dt if settled else 0.
                if self._stable_elapsed >= .3:
                    for name in ARM_JOINT_NAMES: self.joint_velocity_targets[name] = 0.
                    self._then(self._arm_next)
                elif self.phase_elapsed > duration+15.: raise TimeoutError('actual assisted arm did not reach its CuRobo endpoint')
            elif self.phase in ('assisted_open', 'assisted_close'):
                u = min(self.phase_elapsed/1.5, 1.)
                self.controller._gripper_position_targets[GRIPPER_JOINT_NAME] = self._jaw_start+u*(self._jaw_goal-self._jaw_start)
                actual = float(self.controller._dc.get_dof_position(self.controller._gripper_dofs[GRIPPER_JOINT_NAME]))
                self._stable_elapsed = self._stable_elapsed+dt if u == 1. and abs(actual-self._jaw_goal) <= .05 else 0.
                if self._stable_elapsed >= .3: self._then(self._jaw_next)
                elif self.phase_elapsed > 15.: raise TimeoutError('actual assisted jaw did not reach its geometric target')
            elif self.phase == 'assisted_body_motion':
                self.hold_position, self.hold_velocity, self.hold_acceleration = smooth_body_reference(
                    self._body_start, self._body_goal, self.phase_elapsed, self._body_duration)
                position, _, velocity, angular = self._body()
                settled = (self.phase_elapsed >= self._body_duration and np.linalg.norm(position-self._body_goal) <= .02
                           and np.linalg.norm(velocity) <= .05 and np.linalg.norm(angular) <= .1)
                self._stable_elapsed = self._stable_elapsed+dt if settled else 0.
                if self._stable_elapsed >= .3: self._then(self._body_next)
                elif self.phase_elapsed > self._body_duration+20.: raise TimeoutError('actual assisted aircraft did not reach its control reference')
            self.evidence = self._evidence()
        except Exception as error:
            self.fail(str(error) or type(error).__name__)

    def _outcome(self):
        if self.error:
            return OperationOutcome(False, {**copy.deepcopy(self._records), 'actual_final_state': self.snapshot()}, error=self.error)
        if self._request is None: return None
        if self._request.operation in {'prepare_pick_tcp', 'prepare_pick_grounded'} and self.phase == 'eval_tcp_ready':
            return OperationOutcome(True, copy.deepcopy(self._prepared))
        if self._request.operation == 'pick' and self.phase == 'carrying':
            return OperationOutcome(True, {**copy.deepcopy(self._records), 'assisted_grasp_verified': self.attached,
                'physical_grasp_verified': False}, grasp_verified=self.attached)
        if self._request.operation == 'place' and self.phase == 'place_done':
            return OperationOutcome(True, copy.deepcopy(self._records))
        return None

    def step(self, dt): self._runtime.step(dt)

    def fail(self, error):
        self.error = str(error)
        self.phase = 'failed'
        self._set_owner('failed')
        self.controller._physical_control_error = self.error
        for name in self.joint_velocity_targets: self.joint_velocity_targets[name] = 0.
        self.evidence = self._evidence()

    def on_physical_failure(self, error, terminal_native_state):
        self._runtime.abort(str(error), records={'execution_mode': 'assisted', 'physical_grasp_verified': False,
                                               'terminal_native_state': terminal_native_state})

    def close(self):
        if self.attached: self.attachment.release()
