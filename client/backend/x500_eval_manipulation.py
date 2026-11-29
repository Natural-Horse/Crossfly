"""Physical X500 pick/place operations for the parallel benchmark evaluator.

The sole operation target is the demo's world/metre grasp anchor. It is not the
URDF tool origin. Geometry, object identity and collision models come from the
validated runtime case; they never replace the requested anchor.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

import numpy as np

from x500_contact_executor import X500ContactExecutor, atomic_json, quaternion_wxyz
from x500_eval_manipulation_protocol import ManipulationMailbox, finite_position
from x500_eval_manipulation_runtime import ManipulationRuntime, OperationOutcome
from x500_grasp_geometry import quaternion_rotation_xyzw
from x500_scene_alignment import require_scene_alignment
from x500_so100_robot import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME, URDF_PATH, arm_effort_unlimited
from x500_target_collision import target_meshes


def _rotation_distance(first, second):
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a, b]).all():
        raise ValueError('prepared grasp requires finite native quaternions')
    if abs(np.linalg.norm(a)-1.) > 1e-3 or abs(np.linalg.norm(b)-1.) > 1e-3:
        raise ValueError('prepared grasp native quaternions must remain normalized')
    return 2*math.acos(float(np.clip(abs(np.dot(a/np.linalg.norm(a), b/np.linalg.norm(b))), 0., 1.)))


def validate_prepared_grasp(binding, current, requested_tcp, *, generation, identity):
    """Reuse only the selected point and the original frozen physical budgets."""
    if binding['generation'] != generation or binding['identity'] != identity:
        raise RuntimeError('prepared grasp generation/case/geometry binding changed')
    if tuple(finite_position(requested_tcp)) != tuple(binding['selected_tcp_position_world_m']):
        raise RuntimeError('pickup TCP does not exactly match its prepared grasp generation')
    target, reference = current['target'], binding['target']
    if (np.linalg.norm(np.asarray(finite_position(target['position_world_m']))-finite_position(reference['position_world_m'])) > .002
            or _rotation_distance(target['quaternion_xyzw'], reference['quaternion_xyzw']) > .01):
        raise RuntimeError('target left the original prepared grasp pose budget')
    if (np.linalg.norm(finite_position(target['linear_velocity_world_m_s'])) > .01
            or np.linalg.norm(finite_position(target['angular_velocity_world_rad_s'])) > .03):
        raise RuntimeError('prepared grasp target is no longer physically settled')
    if (np.linalg.norm(np.asarray(finite_position(current['base_position_world_m']))-finite_position(binding['base_position_world_m'])) > .005
            or _rotation_distance(current['base_quaternion_xyzw'], binding['base_quaternion_xyzw']) > .01):
        raise RuntimeError('base left the original prepared grasp frame budget')
    if (np.linalg.norm(finite_position(current['base_linear_velocity_world_m_s'])) > .03
            or np.linalg.norm(finite_position(current['base_angular_velocity_world_rad_s'])) > .03):
        raise RuntimeError('prepared grasp base is no longer physically settled')
    arm, old_arm = np.asarray(current['arm_q']), np.asarray(binding['arm_q'])
    locks, old_locks = current['locked_joints'], binding['locked_joints']
    if (arm.shape != (5,) or not np.isfinite(arm).all() or np.max(np.abs(arm-old_arm)) > .02
            or set(locks) != set(old_locks) or
            any(not math.isfinite(v) or abs(v-old_locks[n]) > .02 for n, v in locks.items())):
        raise RuntimeError('joint left the original prepared grasp uncertainty budget')


def anchor_in_body(world_anchor, body_state):
    """Keep the requested demo anchor fixed in the physical object's frame."""
    point = np.asarray(finite_position(world_anchor), dtype=float)
    position = np.asarray(finite_position(body_state['position_world_m'], 'object position'))
    return quaternion_rotation_xyzw(body_state['quaternion_xyzw']).T @ (point-position)


def tool_goal_for_anchor(world_anchor, body_state, tool_state, object_anchor_body):
    """Retain actual grasp orientation while moving its selected anchor to xyz."""
    target = np.asarray(finite_position(world_anchor), dtype=float)
    body_position = np.asarray(finite_position(body_state['position_world_m'], 'object position'))
    tool_position = np.asarray(finite_position(tool_state['position_world_m'], 'tool position'))
    body_rotation = quaternion_rotation_xyzw(body_state['quaternion_xyzw'])
    tool_rotation = quaternion_rotation_xyzw(tool_state['quaternion_xyzw'])
    local_anchor = np.asarray(finite_position(list(object_anchor_body), 'captured anchor'))
    measured_anchor_world = body_position + body_rotation @ local_anchor
    anchor_in_tool = tool_rotation.T @ (measured_anchor_world-tool_position)
    return {'position_world_m': (target-tool_rotation @ anchor_in_tool).tolist(),
            'quaternion_xyzw': list(tool_state['quaternion_xyzw']),
            'anchor_in_tool_m': anchor_in_tool.tolist(),
            'requested_anchor_world_m': target.tolist()}


def release_standoff_m(native_vertices_body, payload_spheres_tool, body_state, tool_state, *,
                       collision_activation_m, base_position_budget_m, target_position_budget_m):
    """Clear the real bottom face by the complete conservative-cover excess.

    This is the prescribed pre-place release point, not a retry after rejection.
    It retains the world mesh and payload cover throughout the native plan.
    The final anchor error is left to the later evaluation metric.
    """
    vertices = np.asarray(native_vertices_body, dtype=float)
    centers = np.asarray([item['center'] for item in payload_spheres_tool], dtype=float)
    radii = np.asarray([item['radius'] for item in payload_spheres_tool], dtype=float)
    budgets = [collision_activation_m, base_position_budget_m, target_position_budget_m]
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) == 0
            or centers.ndim != 2 or centers.shape[1:] != (3,) or len(centers) == 0
            or radii.shape != (len(centers),) or np.any(radii <= 0)
            or not np.isfinite(vertices).all() or not np.isfinite(centers).all()
            or not np.isfinite(radii).all()
            or any(not math.isfinite(v) or v <= 0 for v in budgets)):
        raise ValueError('release stand-off requires complete finite native geometry and positive planning budgets')
    body_rotation = quaternion_rotation_xyzw(body_state['quaternion_xyzw'])
    tool_rotation = quaternion_rotation_xyzw(tool_state['quaternion_xyzw'])
    native_bottom = float((vertices @ body_rotation.T + body_state['position_world_m'])[:, 2].min())
    cover_bottom = float(((centers @ tool_rotation.T + tool_state['position_world_m'])[:, 2]-radii).min())
    cover_excess = max(0.0, native_bottom-cover_bottom)
    return {'release_standoff_m': float(cover_excess+sum(budgets)),
            'payload_cover_bottom_excess_m': cover_excess,
            'collision_activation_m': float(collision_activation_m),
            'base_position_budget_m': float(base_position_budget_m),
            'target_position_budget_m': float(target_position_budget_m)}


class _OperationDriver:
    """Separate physical stepping from mailbox stepping to avoid recursion."""
    def __init__(self, executor):
        self.executor = executor

    def start_operation(self, request):
        self.executor._start_eval_operation(request)

    def step(self, dt):
        self.executor._step_eval_operation(dt)

    def operation_outcome(self):
        return self.executor._eval_operation_outcome()

    def snapshot(self):
        return self.executor.snapshot()


class X500EvalManipulationExecutor(X500ContactExecutor):
    def __init__(self, controller, robot_path, config):
        config = dict(config)
        if config.get('tcp_frame') != 'world' or config.get('tcp_units') != 'm':
            raise ValueError('X500 evaluation requires the demo world/metre TCP anchor contract')
        case = config.get('case')
        if not isinstance(case, dict) or case.get('execution_mode') != 'physical':
            raise ValueError('evaluation requires an independently validated physical case')
        for field in ('request_file', 'response_file'):
            if not isinstance(config.get(field), str) or not Path(config[field]).is_absolute():
                raise ValueError('evaluation ' + field + ' must be an explicit absolute path')
        self._eval_request = None
        self._eval_anchor_world = None
        self._pick_anchor_body = None
        self._eval_placing = False
        self._eval_released = False
        self._eval_plan_started = 0.0
        self._eval_place_records = {}
        self._eval_preparing_tcp = False
        self._prepared_candidate = None
        self._prepared_binding = None
        self._prepared_generation = None
        self._prepared_consumed = False
        self._prepared_records = None
        super().__init__(controller, robot_path, case=case)
        if self.assisted is not None:
            raise ValueError('evaluation cannot substitute assisted attachment for physical grasp')
        mailbox = ManipulationMailbox(config['request_file'], config['response_file'])
        self._eval_runtime = ManipulationRuntime(mailbox, _OperationDriver(self),
                                                set_owner=self._set_eval_owner,
                                                on_failure=self.fail)

    def _set_eval_owner(self, owner):
        self.controller._eval_manipulation_owner = owner

    def on_physical_failure(self, error, terminal_native_state):
        # The flight audit runs before mailbox.step. A paused failed tick must
        # still close the active strict request instead of leaving it running.
        self._eval_runtime.abort(error, records={'terminal_native_state': terminal_native_state})

    def _body_state(self, path):
        from x500_runtime_base import INVALID_HANDLE
        reader = self.monitor or self.controller._flight_contact_monitor
        handle = self.controller._dc.get_rigid_body(path)
        if reader is None or handle == INVALID_HANDLE:
            raise RuntimeError('native evaluation body is unavailable: ' + path)
        return reader._body_state(handle)

    def snapshot(self):
        robot = self._body_state(self.robot_path + '/base_link/base_link')
        target = self._body_state(self.configured_target_path)
        tool = self._body_state(self.robot_path + '/base_link/so100_gripper')
        return {'frame': 'world', 'units': 'm', 'source': 'physx_dynamic_control',
                'physics_step': self.evidence.get('physics_step'),
                'physics_time_s': self.evidence.get('physics_time_s'),
                'robot': robot, 'object': target, 'tool': tool,
                'object_path': self.configured_target_path,
                'phase': self.phase, 'released': self._eval_released}

    def evaluation_telemetry(self):
        ready = self.phase == 'eval_tcp_ready' and self._prepared_records is not None
        point = copy.deepcopy(self._prepared_records['selected_tcp_position_world_m']) if ready else None
        source = 'demo_selected_original_geometry_anchor' if ready else None
        return {'frame': 'world', 'units': 'm', 'owner': self._eval_runtime.owner,
                'phase': self.phase, 'pick_tcp_position_world_m': point,
                'requires_preparation': True, 'preparation_supported': True,
                'prepared_generation': self._prepared_generation if ready else None,
                'pick_tcp_source': source,
                'grasp_verified': bool(self.evidence.get('grip_retained')),
                'released': self._eval_released,
                'request_id': None if self._eval_request is None else self._eval_request.request_id}

    def _grasp_anchor_world(self, target):
        if getattr(self, '_eval_preparing_tcp', False):
            return super()._grasp_anchor_world(target)
        if self._eval_anchor_world is None:
            raise RuntimeError('evaluation pickup has no supplied TCP anchor')
        return self._eval_anchor_world.copy()

    def _prepared_identity(self):
        data = {'case': self.case, 'target_path': self.configured_target_path,
                'target_geometry': self.native_target_coverage['native_geometry_sha256'],
                'robot_geometry': self.collision_model['collision_coverage']['native_geometry_sha256'],
                'world_geometry': self.collision_model['collision_coverage']['source_hashes']['scene_mesh_sha256']}
        return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def _prepared_current_state(self):
        from x500_runtime_base import INVALID_HANDLE
        base = self._body_state(self.robot_path+'/base_link/base_link')
        dc = self.controller._dc
        locks = {}
        for name in self._prepared_binding['locked_joints']:
            handle = dc.find_articulation_dof(self.controller._articulation, name)
            if handle == INVALID_HANDLE:
                raise RuntimeError('prepared joint lock is unavailable: '+name)
            locks[name] = float(dc.get_dof_position(handle))
        return {'target': self._body_state(self.configured_target_path),
                'base_position_world_m': base['position_world_m'],
                'base_quaternion_xyzw': base['quaternion_xyzw'],
                'base_linear_velocity_world_m_s': base['linear_velocity_world_m_s'],
                'base_angular_velocity_world_rad_s': base['angular_velocity_world_rad_s'],
                'arm_q': [float(dc.get_dof_position(self.controller._gripper_dofs[n])) for n in ARM_JOINT_NAMES],
                'locked_joints': locks}

    def _validate_prepared_candidate(self, tcp):
        validate_prepared_grasp(self._prepared_binding, self._prepared_current_state(), tcp,
                                generation=self._prepared_generation, identity=self._prepared_identity())

    def _accept_grasp_placement(self):
        if not self._eval_preparing_tcp:
            return super()._accept_grasp_placement()
        result = self._validated_grasp_placement_result()
        selected = list(finite_position(result['audit']['anchor_world_m']))
        if selected != list(finite_position(result['placement']['grasp_point_world_m'])):
            raise RuntimeError('prepared grasp audit and control placement disagree on the exact TCP')
        self._prepared_generation = self._eval_request.request_id
        self._prepared_binding = {**copy.deepcopy(self._placement_binding),
            'generation': self._prepared_generation, 'identity': self._prepared_identity(),
            'base_quaternion_xyzw': np.asarray(self.placement_base_quaternion).tolist(),
            'target': copy.deepcopy(self._placement_target), 'selected_tcp_position_world_m': selected}
        self._validate_prepared_candidate(selected)
        self._prepared_candidate = copy.deepcopy(result)
        evidence = self.runtime/('prepared_tcp_'+self._prepared_generation+'.json')
        atomic_json(evidence, {'generation': self._prepared_generation, 'binding': self._prepared_binding,
                              'candidate': self._prepared_candidate,
                              'scope': 'CPU original geometry candidate; native trajectories and physical grasp still required'})
        self._prepared_records = {'selected_tcp_position_world_m': selected, 'frame': 'world', 'units': 'm',
            'generation': self._prepared_generation, 'tcp_source': 'demo_selected_original_geometry_anchor',
            'candidate_evidence': {'file': str(evidence), 'sha256': hashlib.sha256(evidence.read_bytes()).hexdigest(),
                'selected_finger_section_offset_m': result['audit']['selected_finger_section_offset_m'],
                'binding_identity': self._prepared_binding['identity']}}
        self._event('prepared_pick_tcp', **self._prepared_records)
        self._phase('eval_tcp_ready')

    def _pickup_navigation_origin(self):
        position, quat, _, _ = self.controller._read_state()
        rotation = quaternion_rotation_xyzw(quat)
        body_yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        heading = math.atan2(math.sin(body_yaw-math.pi), math.cos(body_yaw-math.pi))
        return np.asarray(position).copy(), heading

    def _ego(self, position, yaw, next_phase):
        # Keep holding the actual body until the internal service acknowledges
        # its own navigation goal; an old VLA path must not run in this window.
        hold = np.asarray(self.controller._read_state()[0]).copy()
        super()._ego(position, yaw, next_phase)
        self.hold_position = hold
        rotation = quaternion_rotation_xyzw(self.controller._read_state()[1])
        self.hold_yaw = math.atan2(rotation[1, 0], rotation[0, 0])

    def _phase(self, name):
        super()._phase(name)
        if name == 'ego_arrival':
            self.hold_position = self.hold_yaw = None

    def _start_eval_operation(self, request):
        self._eval_request = request
        if request.operation == 'prepare_pick_grounded':
            raise RuntimeError('RynnBrain pickup is currently supported only in assisted execution mode')
        if self.collision_model is None:
            raise RuntimeError('original robot/target/world collision model is not ready')
        if request.operation == 'prepare_pick_tcp':
            if self.phase != 'idle' or self._prepared_generation is not None:
                raise RuntimeError('TCP preparation requires a new idle physical pickup episode')
            self._eval_preparing_tcp = True
            self.start(request.request_id, self.stage.GetPrimAtPath(self.configured_target_path))
            return
        self._eval_anchor_world = np.asarray(request.tcp_position, dtype=float)
        if request.operation == 'pick':
            if self._prepared_candidate is not None:
                if (self.phase != 'eval_tcp_ready' or self._prepared_consumed or
                        self._eval_runtime.owner != 'manipulation'):
                    raise RuntimeError('prepared grasp generation is not available for a single pickup')
                self._validate_prepared_candidate(request.tcp_position)
                require_scene_alignment(self.stage, self.case, self.collision_model['world_mesh'], robot_path=self.robot_path)
                self._prepared_consumed = True
                self._eval_preparing_tcp = False
                self.command_id = request.request_id
                target = self._body_state(self.configured_target_path)
                self._pick_anchor_body = anchor_in_body(request.tcp_position, target)
                self._event('prepared_pick_tcp_consumed', generation=self._prepared_generation,
                            tcp_position_world_m=list(request.tcp_position))
                # Keep the completed candidate future and original monitor.
                # The normal accept path opens fingers, then makes fresh native
                # CuRobo requests from actual joints; it does not search again.
                self._phase('grasp_placement')
                return
            if self.phase != 'idle':
                raise RuntimeError('evaluation permits one physical pickup per episode')
            target = self._body_state(self.configured_target_path)
            self._pick_anchor_body = anchor_in_body(request.tcp_position, target)
            self.start(request.request_id, self.stage.GetPrimAtPath(self.configured_target_path))
            return
        if (self.phase != 'carrying' or self._pick_anchor_body is None
                or self.evidence.get('grip_retained') is not True
                or self.evidence.get('lift_milestone_verified') is not True):
            raise RuntimeError('placement requires the physically verified carried pickup')
        self.command_id = request.request_id
        self._eval_placing = True
        self._eval_released = False
        actual = self.snapshot()
        from x500_curobo_plan import COLLISION_ACTIVATION_DISTANCE
        vertices = np.concatenate([np.asarray(piece) for pieces in self.native_target_pieces.values()
                                   for piece in pieces])
        clearance = release_standoff_m(vertices, self.payload_spheres, actual['object'], actual['tool'],
            collision_activation_m=COLLISION_ACTIVATION_DISTANCE, base_position_budget_m=.005,
            target_position_budget_m=self.target_translation_budget_m)
        release_anchor = self._eval_anchor_world + np.array([0., 0., clearance['release_standoff_m']])
        goal = tool_goal_for_anchor(release_anchor.tolist(), actual['object'], actual['tool'], self._pick_anchor_body)
        self._eval_place_records = {'tool_goal': goal,
            'requested_anchor_world_m': list(request.tcp_position),
            'release_anchor_world_m': release_anchor.tolist(),
            'release_clearance': clearance,
            'release_algorithm': 'native carried path to geometry-derived stand-off; open and settle under gravity',
            'place_metric_computed': False}
        self._plan_eval_pose(goal['position_world_m'], goal['quaternion_xyzw'], carrying=True,
                             name='place_captured_anchor')

    def _plan_eval_pose(self, world_position, world_quaternion, *, carrying, name):
        """Rebuild a full native request from this callback's actual state."""
        from pxr import Usd, UsdPhysics
        from x500_runtime_base import INVALID_HANDLE
        position, quaternion, _, _ = self.controller._read_state()
        rotation = quaternion_rotation_xyzw(quaternion)
        self.frozen_base_position = np.asarray(position).copy()
        self.frozen_base_quaternion = np.asarray(quaternion).copy()
        self.hold_position = self.frozen_base_position.copy()
        self.hold_yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        self.hold_velocity.fill(0.0)
        self.hold_acceleration.fill(0.0)
        self.controller._rotor_actuator.request_attitude_reference_handoff()
        locks = {}
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.robot_path)):
            if not prim.IsA(UsdPhysics.RevoluteJoint) or prim.GetName() in ARM_JOINT_NAMES:
                continue
            handle = self.controller._dc.find_articulation_dof(self.controller._articulation, prim.GetName())
            if handle == INVALID_HANDLE:
                raise RuntimeError('missing actual evaluation joint lock: ' + prim.GetName())
            locks[prim.GetName()] = float(self.controller._dc.get_dof_position(handle))
        q = [float(self.controller._dc.get_dof_position(self.controller._gripper_dofs[n])) for n in ARM_JOINT_NAMES]
        velocity = [float(self.controller._dc.get_dof_velocity(self.controller._gripper_dofs[n])) for n in ARM_JOINT_NAMES]
        if not np.isfinite([*q, *velocity, *locks.values()]).all() or max(map(abs, velocity)) > .03:
            raise RuntimeError('actual arm must settle before evaluation planning')
        self.locked_gripper_position = locks[GRIPPER_JOINT_NAME]
        model = copy.deepcopy(self.collision_model)
        model['scene_alignment'] = require_scene_alignment(self.stage, self.case, model['world_mesh'],
                                                          robot_path=self.robot_path)
        model['world_mesh']['pose'] = [*(-rotation.T @ position).tolist(), quaternion[3],
                                        -quaternion[0], -quaternion[1], -quaternion[2]]
        if carrying:
            if self.evidence.get('grip_retained') is not True:
                raise RuntimeError('actual load was lost before placement planning')
            if not arm_effort_unlimited():
                raise RuntimeError('loaded evaluation planning requires a fresh bounded-effort dynamics adapter')
            model['payload_spheres'] = {'attached_link': 'so100_gripper',
                'spheres': copy.deepcopy(self.payload_spheres),
                'target_coverage': copy.deepcopy(self.payload_coverage),
                'payload_transfer': copy.deepcopy(self.payload_transfer)}
        else:
            target = self._body_state(self.configured_target_path)
            model['target_meshes'] = target_meshes(self.native_target_pieces, self.native_target_coverage,
                target['position_world_m'], target['quaternion_xyzw'], position, quaternion,
                self.target_translation_budget_m, self.target_rotation_budget_rad)
            self.frozen_target = copy.deepcopy(target)
        segment = {'name': name, 'kind': 'pose',
                   'position_xyz': (rotation.T @ (np.asarray(world_position)-position)).tolist(),
                   'quaternion_wxyz': quaternion_wxyz(rotation.T @ quaternion_rotation_xyzw(world_quaternion))}
        identity = {'schema_version': 1, 'command_id': self.command_id, 'request_id': uuid.uuid4().hex}
        request = {**identity, **model, 'source_urdf': str(URDF_PATH), 'base_link': 'base_link',
                   'tool_frame': 'so100_gripper', 'active_joint_names': list(ARM_JOINT_NAMES),
                   'current_q': q, 'current_velocity': velocity, 'lock_joints': locks, 'segments': [segment]}
        self.plan_input = self.runtime / ('arm_request_' + identity['request_id'] + '.json')
        self.plan_output = self.runtime / ('arm_result_' + identity['request_id'] + '.json')
        self.plan_identity = identity
        self.carry_plan = carrying
        atomic_json(self.plan_input, request)
        self._request('arm_plan', request_id=identity['request_id'],
                      plan_request_path=str(self.plan_input), plan_output_path=str(self.plan_output))
        self._eval_plan_started = time.monotonic()
        self._phase('eval_place_planning' if carrying else 'eval_retract_planning')

    def _arm_segments_finished(self):
        if not self._eval_placing:
            return super()._arm_segments_finished()
        if not self._eval_released:
            paths = [item['path'] for item in self.collision_model['world_mesh']['source_colliders']]
            actual_release = self.snapshot()
            self._eval_place_records['actual_release_state'] = actual_release
            self._eval_place_records['actual_release_anchor_world_m'] = (
                np.asarray(actual_release['object']['position_world_m']) +
                quaternion_rotation_xyzw(actual_release['object']['quaternion_xyzw']) @ self._pick_anchor_body).tolist()
            self.monitor.begin_release(paths)
            self._eval_open_start = float(self.controller._gripper_position_targets[GRIPPER_JOINT_NAME])
            self._eval_open_goal = float(self.placement['gripper_open_rad'])
            self._eval_open_duration = max(1.0, abs(self._eval_open_goal-self._eval_open_start)/.2)
            self._phase('eval_place_open')
        else:
            self._phase('eval_place_done')

    def _step_place(self, dt):
        self.elapsed += dt
        self.phase_elapsed += dt
        if self.error:
            raise RuntimeError(self.error)
        self.evidence = self.monitor.on_step(dt)
        if (self.evidence.get('error') or self.evidence.get('native_valid') is not True
                or self.evidence.get('robot_collision_valid') is not True):
            raise RuntimeError(self.evidence.get('error') or 'invalid actual placement contact evidence')
        position, quaternion, velocity, angular_velocity = self.controller._read_state()
        if (not all(np.isfinite(v).all() for v in (position, quaternion, velocity, angular_velocity))
                or np.linalg.norm(position-self.frozen_base_position) > .005):
            raise RuntimeError('actual base left the frozen placement planning frame')
        angle = 2*math.acos(float(np.clip(abs(np.dot(quaternion, self.frozen_base_quaternion)), 0, 1)))
        if angle > .01:
            raise RuntimeError('actual base orientation left the frozen placement planning frame')
        if self.phase in ('eval_place_planning', 'eval_retract_planning'):
            from x500_grasp_deadlines import NATIVE_REQUEST_WALL_SEC
            if time.monotonic()-self._eval_plan_started > NATIVE_REQUEST_WALL_SEC:
                raise TimeoutError('native placement planning exceeded its wall-clock budget')
            if self._response() is not None:
                self._accept_plan()
        elif self.phase == 'arm_execution':
            self._execute_arm(dt)
        elif self.phase == 'eval_place_open':
            fraction = min(self.phase_elapsed/self._eval_open_duration, 1.0)
            self.controller._gripper_position_targets[GRIPPER_JOINT_NAME] = (
                self._eval_open_start + fraction*(self._eval_open_goal-self._eval_open_start))
            actual = float(self.controller._dc.get_dof_position(self.controller._gripper_dofs[GRIPPER_JOINT_NAME]))
            settled = fraction == 1.0 and abs(actual-self._eval_open_goal) <= .02
            self.stable_elapsed = self.stable_elapsed+dt if settled else 0.0
            if self.stable_elapsed >= .5:
                self._eval_released = True
                self.payload_body = None
                self.flight_payload_spheres = None
                self._phase('eval_place_settle')
            elif self.phase_elapsed > self._eval_open_duration+10.0:
                raise TimeoutError('actual gripper did not open to release the object')
        elif self.phase == 'eval_place_settle':
            target = self._body_state(self.configured_target_path)
            settled = (np.linalg.norm(target['linear_velocity_world_m_s']) <= .01
                       and np.linalg.norm(target['angular_velocity_world_rad_s']) <= .03)
            self.stable_elapsed = self.stable_elapsed+dt if settled else 0.0
            if self.stable_elapsed >= .5:
                self._eval_place_records['object_after_release'] = target
                tool = self._body_state(self.robot_path + '/base_link/so100_gripper')
                retreat = np.asarray(tool['position_world_m']) + np.array([0., 0., .08])
                self._plan_eval_pose(retreat, tool['quaternion_xyzw'], carrying=False,
                                     name='retract_after_release')
            elif self.phase_elapsed > 10.0:
                raise TimeoutError('released object did not physically settle within the execution budget')

    def _step_eval_operation(self, dt):
        try:
            if self._eval_placing and self.phase != 'failed':
                self._step_place(dt)
            elif not self._eval_released:
                super().step(dt)
            if self.phase == 'eval_tcp_ready':
                self._validate_prepared_candidate(self._prepared_records['selected_tcp_position_world_m'])
        except Exception as exc:
            self.fail(str(exc) or type(exc).__name__)

    def _eval_operation_outcome(self):
        if self.phase == 'failed' or self.error:
            records = copy.deepcopy(self._eval_place_records)
            records['actual_final_state'] = self.snapshot()
            return OperationOutcome(False, records, error=self.error or 'physical manipulation failed')
        if self._eval_request is None:
            return None
        if self._eval_request.operation == 'prepare_pick_tcp' and self.phase == 'eval_tcp_ready':
            return OperationOutcome(True, copy.deepcopy(self._prepared_records))
        if self._eval_request.operation == 'pick' and self.phase == 'carrying':
            verified = (self.evidence.get('grip_retained') is True
                        and self.evidence.get('lift_milestone_verified') is True)
            return OperationOutcome(verified, {'contact_evidence': copy.deepcopy(self.evidence),
                                               'prepared_generation': self._prepared_generation},
                                    grasp_verified=verified,
                                    error=None if verified else 'physical grasp was not retained')
        if self._eval_request.operation == 'place' and self.phase == 'eval_place_done':
            return OperationOutcome(True, copy.deepcopy(self._eval_place_records))
        return None

    def step(self, dt):
        self._eval_runtime.step(dt)


def install(controller, config):
    """Configure deferred factory selection before native handles are resolved."""
    if controller._contact_executor is not None:
        raise RuntimeError('evaluation executor must be configured before native handle initialization')
    controller._evaluation_manipulation_config = dict(config)
