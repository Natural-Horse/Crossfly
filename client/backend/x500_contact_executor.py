"""Bounded SO100 executor for the collector's existing pickup command.

Internal flight goals use the existing EGO service. Arm targets come only from
native CuRobo trajectories; success requires measured finger contact and lift.
The explicit assisted mode retains planning and drives, while a separate driver
keeps the object at its captured hand-relative transform for visual demos.
"""
import asyncio
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
from functools import partial

import numpy as np

from x500_so100_robot import (ARM_JOINT_NAMES, GRIPPER_JOINT_NAME, URDF_PATH,
                              validate_finger_contact_materials)
from x500_grasp_geometry import SO100GraspGeometry, quaternion_rotation_xyzw
from x500_frames import heading_to_body_yaw, body_quaternion_from_heading
from x500_collision_model import convex_cell_cover, export_robot_collision, export_scene_mesh, scene_mesh_sha256
from x500_contact_monitor import X500ContactMonitor
from x500_target_collision import target_meshes
from x500_scene_alignment import require_scene_alignment
from x500_case import load_runtime_case, case_target
from x500_support_departure import native_payload_key, validated_world_colliders
from x500_grasp_deadlines import check_pickup_deadlines
from x500_gripper_reference import ClosingReference


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, allow_nan=False)
    temporary.replace(path)


def detailed_contact_logs_enabled(runtime):
    path = Path(runtime) / 'x500_logging.json'
    if not path.exists():
        return False
    configuration = json.loads(path.read_text())
    if (not isinstance(configuration, dict) or
            set(configuration) != {'detailed_contact_logs'} or
            type(configuration['detailed_contact_logs']) is not bool):
        raise ValueError('Invalid X500 contact logging configuration')
    return configuration['detailed_contact_logs']


def quaternion_wxyz(rotation):
    # Gf follows the same active rotation convention as the original URDF FK.
    from pxr import Gf
    quaternion = Gf.Matrix3d(*np.asarray(rotation).reshape(-1).tolist()).GetTranspose().ExtractRotation().GetQuat()
    return [float(quaternion.GetReal()), *map(float, quaternion.GetImaginary())]


class X500ContactExecutor:
    def __init__(self, controller, robot_path, *, case=None):
        import omni.usd
        self.controller = controller
        self.stage = omni.usd.get_context().get_stage()
        self.robot_path = str(robot_path)
        self.runtime = Path(controller._model_state_file).parent
        self.runtime.mkdir(parents=True, exist_ok=True)
        # The standalone evaluator may use a different repository/runtime.
        # Its bootstrap supplies an independently validated native-stage case.
        # Demo callers retain their existing file-based case loading.
        self.case = load_runtime_case(self.runtime) if case is None else copy.deepcopy(case)
        self.assisted = None
        self.target_name, self.target_configuration = case_target(self.case)
        self.configured_target_path = self.target_configuration['prim_path']
        self.detailed_contact_logs = detailed_contact_logs_enabled(self.runtime)
        self.phase = 'idle'
        self.command_id = None
        self.error = ''
        self.elapsed = self.phase_elapsed = self.stable_elapsed = 0.0
        self.hold_position = self.hold_yaw = None
        self.hold_velocity = np.zeros(3)
        self.hold_acceleration = np.zeros(3)
        self.payload_body = None
        self.payload_transfer = None
        self.flight_payload_spheres = None
        self.departure_orientation_domain = None
        self.departure_joint_bounds = None
        self._postlift_solver_task = None
        self._carry_physics_task = None
        self._carry_selection_task = None
        self._placement_task = None
        self.monitor = None
        self.evidence = {}
        self.joint_velocity_targets = {name: 0.0 for name in (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME)}
        self.pending = None
        self.collision_model = None
        self.target_translation_budget_m = .002
        self.target_rotation_budget_rad = .01
        self.geometry = SO100GraspGeometry(finger_section_offset_m=.020)
        self.unconditional_anchor_mode = str(
            os.environ.get('X500_GRASP_UNCONDITIONAL_TCP', '0')).strip().lower() in {'1', 'true', 'yes', 'on'}
        self.unconditional_bbox_half_m = float(
            os.environ.get('X500_GRASP_UNCONDITIONAL_BBOX_HALF_M', '0.023'))
        if not math.isfinite(self.unconditional_bbox_half_m) or self.unconditional_bbox_half_m <= 0:
            raise ValueError('X500_GRASP_UNCONDITIONAL_BBOX_HALF_M must be finite and positive')
        self.relax_collision_checks = str(
            os.environ.get('X500_GRASP_RELAX_COLLISION', '0')).strip().lower() in {'1', 'true', 'yes', 'on'}
        self.unconditional_anchor = False
        self._event_file = self.runtime / 'x500_contact_executor.jsonl'
        # Explicit, closure-only physical experiment. It cannot enter payload
        # planning or emit a successful pickup receipt.
        self.closing_diagnostic = None
        self.closing_contact_reference = None
        diagnostic_path = self.runtime / 'closing_diagnostic.json'
        if diagnostic_path.exists():
            diagnostic = json.loads(diagnostic_path.read_text())
            manifest = json.loads((self.runtime / 'grasp_debug_manifest.json').read_text())
            if (set(diagnostic) != {'schema_version', 'scope', 'rotation_limit_rad',
                                    'pickup_acceptance', 'stop_on_bilateral', 'solver_type',
                                    'solver_velocity_iterations', 'physics_rate_hz'} or
                    diagnostic['schema_version'] != 1 or diagnostic['scope'] != 'closure_pose_diagnostic' or
                    diagnostic['rotation_limit_rad'] != .05 or diagnostic['pickup_acceptance'] is not False or
                    not isinstance(diagnostic['stop_on_bilateral'], bool) or
                    diagnostic['solver_type'] not in ('TGS', 'PGS') or
                    isinstance(diagnostic['solver_velocity_iterations'], bool) or
                    diagnostic['solver_velocity_iterations'] not in (1, 8) or
                    isinstance(diagnostic['physics_rate_hz'], bool) or
                    diagnostic['physics_rate_hz'] not in (60, 240) or
                    manifest.get('scope') != 'grasp_only_debug' or
                    manifest.get('worksheet_mission_completed') is not False):
                raise ValueError('Invalid closure-only diagnostic configuration')
            self.closing_diagnostic = diagnostic
            self._event('closing_diagnostic_configuration', diagnostic=diagnostic)
        if self.case.get('execution_mode', 'physical') == 'assisted':
            if self.closing_diagnostic is not None:
                raise ValueError('Closure diagnostics require physical execution mode')
            from x500_assisted_executor import AssistedGraspDriver
            self.assisted = AssistedGraspDriver(self)
        self._prepare_task = asyncio.ensure_future(self._prepare_model())

    async def _prepare_model(self):
        try:
            from pxr import UsdPhysics, UsdShade, PhysxSchema
            solver_configuration = {}
            for prim in self.stage.Traverse():
                if prim.IsA(UsdPhysics.Scene):
                    solver_configuration[str(prim.GetPath())] = {
                        name: prim.GetAttribute(name).Get() for name in (
                            'physxScene:solverType', 'physxScene:enableExternalForcesEveryIteration',
                            'physxScene:timeStepsPerSecond', 'physxScene:minPositionIterationCount',
                            'physxScene:maxPositionIterationCount', 'physxScene:minVelocityIterationCount',
                            'physxScene:maxVelocityIterationCount')}
            for path, prefix in ((self.robot_path + '/base_link/base_link', 'physxArticulation'),
                                 (self.configured_target_path, 'physxRigidBody')):
                prim = self.stage.GetPrimAtPath(path)
                solver_configuration[path] = {name: prim.GetAttribute(name).Get() for name in (
                    prefix + ':solverPositionIterationCount', prefix + ':solverVelocityIterationCount')}
            self._event('physics_solver_configuration', configuration=solver_configuration)
            contact_materials = []
            for prim in self.stage.Traverse():
                path = str(prim.GetPath())
                if (path.startswith(self.robot_path + '/') and
                        ('/visuals/Fixed_Jaw/' in path or '/visuals/Moving_Jaw/' in path) and
                        prim.HasAPI(UsdPhysics.CollisionAPI)):
                    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
                    if not material.GetPrim().IsValid():
                        raise ValueError('Original finger collider has no bound physics material')
                    api = UsdPhysics.MaterialAPI(material.GetPrim())
                    combine = PhysxSchema.PhysxMaterialAPI(material.GetPrim())
                    contact_materials.append({'collider': path, 'material': str(material.GetPath()),
                        'static_friction': api.GetStaticFrictionAttr().Get(),
                        'dynamic_friction': api.GetDynamicFrictionAttr().Get(),
                        'restitution': api.GetRestitutionAttr().Get(),
                        'combine_mode': combine.GetFrictionCombineModeAttr().Get()})
            validate_finger_contact_materials(contact_materials)
            self._event('original_finger_physics_materials', colliders=contact_materials,
                        readback_scope='USD bound physics material; not native effective friction')
            from x500_so100_robot import JOINT_NAMES, joint_drive_gains
            drive_readback = []
            for name in JOINT_NAMES:
                prim = self.stage.GetPrimAtPath(self.robot_path + '/base_link/joints/' + name)
                if not prim or not prim.HasAPI(UsdPhysics.DriveAPI, 'angular'):
                    raise ValueError('Missing physical SO100 force drive: ' + name)
                drive = UsdPhysics.DriveAPI(prim, 'angular')
                values = (float(drive.GetStiffnessAttr().Get())*180/math.pi,
                          float(drive.GetDampingAttr().Get())*180/math.pi,
                          float(drive.GetMaxForceAttr().Get()))
                expected = joint_drive_gains(name)
                if (drive.GetTypeAttr().Get() != 'force' or not np.isfinite(values).all()
                        or not np.allclose(values, expected, rtol=1e-6, atol=1e-8)):
                    raise ValueError('Physical SO100 drive gains or effort differ from contact configuration: ' + name)
                drive_readback.append({'joint': name, 'type': 'force',
                    'stiffness_nm_per_rad': values[0], 'damping_nm_s_per_rad': values[1],
                    'maximum_effort_nm': values[2]})
            self._event('physical_joint_drive_configuration', joints=drive_readback)
            self.native_robot_colliders = {}
            spheres, coverage = await export_robot_collision(
                self.stage, self.robot_path,
                cell_size_m_by_link={'so100_shoulder': .005, 'so100_gripper': .005, 'so100_jaw': .005},
                cell_refinement_by_link={'base_link': {'subdivisions': 3,
                    'parent_cell_indices': [[-4, -1, -4], [-4, 0, -4], [-3, -1, -4], [-3, 0, -4]]}},
                cell_size_m_by_collider={self.robot_path + '/base_link/base_link/collisions/x500_body_collision/box': .025},
                native_geometry_by_collider_out=self.native_robot_colliders)
            # Archive the already exported original pieces for independent
            # physical-geometry audits; no recooking or geometry changes.
            atomic_json(self.runtime / 'x500_native_robot_colliders.json', {
                'native_geometry_sha256': coverage['native_geometry_sha256'],
                'colliders': self.native_robot_colliders})
            self.native_target_pieces = {}
            self.raw_payload_spheres, self.raw_payload_coverage = await export_robot_collision(
                self.stage, self.configured_target_path, .008,
                native_geometry_out=self.native_target_pieces)
            self.native_target_coverage = self.raw_payload_coverage
            self.target_key = native_payload_key(self.native_target_coverage, self.configured_target_path)
            if (set(self.native_target_pieces) != {self.target_key} or
                    set(self.raw_payload_spheres) != {self.target_key}):
                raise ValueError('Target geometry must represent exactly the configured physical body')
            world = export_scene_mesh(self.stage, self.case['alignment']['collision_root'])
            self.alignment = require_scene_alignment(self.stage, self.case, world, robot_path=self.robot_path)
            coverage['source_hashes'] = {
                'urdf_sha256': hashlib.sha256(URDF_PATH.read_bytes()).hexdigest(),
                'native_geometry_sha256': coverage['native_geometry_sha256'],
                'scene_mesh_sha256': scene_mesh_sha256(world),
            }
            self.collision_model = {'collision_spheres': spheres, 'collision_coverage': coverage, 'world_mesh': world}
            components = []
            for collider, geometry in sorted(self.native_robot_colliders.items()):
                if geometry['link'] != 'so100_gripper':
                    continue
                if '/visuals/Fixed_Jaw/' in collider:
                    component_link = 'x500_fixed_finger'
                elif '/visuals/Fixed_Jaw_Motor/' in collider:
                    component_link = 'so100_gripper'
                else:
                    raise ValueError('Unrecognized original fixed gripper collider: ' + collider)
                cell = coverage['cell_size_m_by_link']['so100_gripper']
                pieces, padding = geometry['pieces'], geometry['padding_m']
                covered, certificate = convex_cell_cover(pieces, cell, padding, return_certificate=True)
                components.append({'source_collider': collider, 'physical_link': 'so100_gripper',
                    'component_link': component_link, 'native_pieces': pieces, 'spheres': covered,
                    'coverage': {'cell_size_m': cell, 'padding_m': padding, 'native_hull_count': len(pieces),
                        'native_geometry_sha256': hashlib.sha256(b''.join(
                            np.asarray(piece, dtype='<f8').tobytes() for piece in pieces)).hexdigest(),
                        'compression': certificate}})
            if len(components) != 2:
                raise ValueError('Both original fixed finger and motor must be retained')
            self.collision_model['gripper_collision_components'] = components
            atomic_json(self.runtime / 'x500_arm_collision_model.json', self.collision_model)
        except Exception as error:
            self.error = 'collision model export: ' + str(error)
            self.controller._physical_control_error = self.error

    def contact_log_path(self, filename):
        return self.runtime / filename if self.detailed_contact_logs else None

    def _robot_mass_com(self):
        from x500_runtime_base import INVALID_HANDLE
        properties = {}
        for link in self.collision_model['collision_spheres']:
            handle = self.controller._dc.get_rigid_body(self.robot_path + '/base_link/' + link)
            if handle == INVALID_HANDLE:
                raise RuntimeError('Missing actual robot mass/COM body: ' + link)
            native = self.controller._dc.get_rigid_body_properties(handle)
            properties[link] = {'mass_kg': float(native.mass),
                                'com_body_m': [float(native.cMassLocalPose.x),
                                               float(native.cMassLocalPose.y),
                                               float(native.cMassLocalPose.z)]}
        return properties

    def _begin_grasp_placement(self):
        """Freeze native inputs, then search off the physics callback thread."""
        from pxr import Usd, UsdPhysics
        from x500_runtime_base import INVALID_HANDLE
        from x500_grasp_candidates import select_grasp_candidate
        target = copy.deepcopy(self.evidence['target'])
        target['physics_step'] = self.evidence['physics_step']
        target['physics_time_s'] = self.evidence['physics_time_s']
        target['contact_padding_m'] = float(self.native_target_coverage['padding_m_by_link'][self.target_key])
        if (np.linalg.norm(target['linear_velocity_world_m_s']) > .01 or
                np.linalg.norm(target['angular_velocity_world_rad_s']) > .03):
            raise RuntimeError('Grasp placement requires a physically settled target')
        self._placement_target = target
        locks = {}
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.robot_path)):
            if not prim.IsA(UsdPhysics.RevoluteJoint) or prim.GetName() in ARM_JOINT_NAMES:
                continue
            handle = self.controller._dc.find_articulation_dof(self.controller._articulation, prim.GetName())
            if handle == INVALID_HANDLE:
                raise RuntimeError('Missing actual placement joint: ' + prim.GetName())
            locks[prim.GetName()] = float(self.controller._dc.get_dof_position(handle))
        properties = self._robot_mass_com()
        q = [float(self.controller._dc.get_dof_position(self.controller._gripper_dofs[name]))
             for name in ARM_JOINT_NAMES]
        position, quaternion, _, _ = self.controller._read_state()
        self._placement_binding = {'arm_q': list(q), 'locked_joints': dict(locks),
            'base_position_world_m': np.asarray(position).tolist(),
            'base_quaternion_xyzw': np.asarray(quaternion).tolist()}
        anchor_world = self._grasp_anchor_world(target)
        self.placement_base_quaternion = body_quaternion_from_heading(self.standard_yaw)
        self.hold_position = self.standard_position.copy()
        self.hold_yaw = heading_to_body_yaw(self.standard_yaw)
        self._event('grasp_mode', unconditional_tcp=self.unconditional_anchor_mode,
                    unconditional_bbox_half_m=self.unconditional_bbox_half_m,
                    relax_collision_checks=self.relax_collision_checks)
        work = partial(select_grasp_candidate, geometry=self.geometry,
                       native_target_pieces=self.native_target_pieces, target_state=target,
                       collision_model=self.collision_model,
                       base_quaternion_xyzw=self.placement_base_quaternion,
                       locked_joints=locks, current_q=q, standard_position=self.standard_position,
                       collision_radius_m=self.case['flight']['collision_radius_m'],
                       annotated_anchor_world_m=anchor_world, robot_body_properties=properties,
                       open_clearance_m=.040,
                       allow_anchor_outside_target=self.unconditional_anchor_mode,
                       unconditional_bbox_half_m=self.unconditional_bbox_half_m,
                       relax_open_collision_checks=self.relax_collision_checks)
        self._placement_task = asyncio.get_event_loop().run_in_executor(None, work)
        self._phase('grasp_placement')

    def _grasp_anchor_world(self, target):
        """Demo anchor selection; evaluation overrides this with its supplied TCP."""
        anchor = self.target_configuration.get('grasp_point_body_m')
        return (None if anchor is None else
                quaternion_rotation_xyzw(target['quaternion_xyzw']) @ np.asarray(anchor) +
                np.asarray(target['position_world_m']))

    def _accept_grasp_placement(self):
        result = self._validated_grasp_placement_result()
        self.grasp_q, self.placement = result['arm_q'], result['placement']
        audit = result.get('audit', {})
        self.unconditional_anchor = bool(audit.get('anchor_outside_target_bounds', False))
        self.unconditional_bbox_half_m = float(
            audit.get('unconditional_bbox_half_m', self.unconditional_bbox_half_m))
        # Fresh actual-joint planning and closure must use the same original
        # jaw-surface section that passed the complete candidate certificate.
        self.geometry = SO100GraspGeometry(self.geometry.urdf_path,
            finger_section_offset_m=self.placement['finger_section_offset_m'])
        self.controller._gripper_position_targets[GRIPPER_JOINT_NAME] = self.placement['gripper_open_rad']
        self._event('original_target_placement', placement=self.placement,
                    arm_q=self.grasp_q, candidate_audit=result['audit'])
        self._phase('open_fingers')

    def _validated_grasp_placement_result(self):
        target = self.evidence.get('target')
        if target is None:
            raise RuntimeError('Actual placement target was lost')
        frozen = self._placement_target
        displacement = np.linalg.norm(np.asarray(target['position_world_m']) - frozen['position_world_m'])
        angle = 2 * math.acos(float(np.clip(abs(np.dot(
            target['quaternion_xyzw'], frozen['quaternion_xyzw'])), 0, 1)))
        if displacement > self.target_translation_budget_m or angle > self.target_rotation_budget_rad:
            raise RuntimeError('Target moved beyond the frozen grasp-placement pose budget')
        return self._placement_task.result()

    def _event(self, event, **values):
        if (not self.detailed_contact_logs and
                event in ('closing_physics_state', 'carry_native_endpoint_state')):
            return
        with self._event_file.open('a') as stream:
            stream.write(json.dumps({'wall_time': time.time(), 'physics_elapsed_s': self.elapsed,
                                     'command_id': self.command_id, 'phase': self.phase,
                                     'event': event, **values}, allow_nan=False) + '\n')

    def _phase(self, name):
        self.joint_velocity_targets[GRIPPER_JOINT_NAME] = 0.0
        self.phase, self.phase_elapsed, self.stable_elapsed = name, 0.0, 0.0
        self.phase_started_monotonic = time.monotonic()
        self.hold_velocity.fill(0.0)
        self._event('phase')

    def _record_closing_state(self, position, quaternion, velocity, angular_velocity):
        """Read this callback's state before any closing command or rejection.

        Rotor telemetry belongs to the previous actuator application. Keep it
        separate from the current native joint/body reads and contact evidence.
        """
        dc = self.controller._dc
        names = (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME)
        if not getattr(self, '_native_drive_properties_recorded', False):
            properties = []
            for name in names:
                item = dc.get_dof_properties(self.controller._gripper_dofs[name])
                values = [float(item.stiffness), float(item.damping), float(item.max_effort)]
                if not np.isfinite(values).all():
                    raise RuntimeError('Native SO100 drive properties are nonfinite: ' + name)
                properties.append({'joint': name, 'native_stiffness': values[0],
                    'native_damping': values[1], 'native_max_effort': values[2],
                    'native_drive_mode': str(item.drive_mode)})
            self._event('native_joint_drive_properties', joints=properties,
                        physics_step=self.evidence['physics_step'])
            self._native_drive_properties_recorded = True
        joints = {name: {
            'position_rad': float(dc.get_dof_position(self.controller._gripper_dofs[name])),
            'velocity_rad_s': float(dc.get_dof_velocity(self.controller._gripper_dofs[name])),
            # Preserve the getter's actual report. Do not infer TGS implicit
            # drive effort by substituting q/dq into an explicit PD equation.
            'native_reported_effort_nm': float(dc.get_dof_effort(self.controller._gripper_dofs[name])),
            'position_reference_before_step_rad': float(self.controller._gripper_position_targets[name]),
        } for name in names}
        jaws = {}
        for side, path in self.monitor.jaw_paths.items():
            handle = dc.get_rigid_body(path)
            if handle == self.monitor.invalid_handle:
                raise RuntimeError('Missing actual closing jaw body: ' + path)
            jaws[side] = {'path': path, **self.monitor._body_state(handle)}
        self._event('closing_physics_state', physics_step=self.evidence['physics_step'],
                    physics_time_s=self.evidence['physics_time_s'], joints=joints, jaws=jaws,
                    base={'position_world_m': position.tolist(), 'quaternion_xyzw': quaternion.tolist(),
                          'linear_velocity_world_m_s': velocity.tolist(),
                          'angular_velocity_body_rad_s': angular_velocity.tolist(),
                          'angular_velocity_world_rad_s': (quaternion_rotation_xyzw(quaternion) @ angular_velocity).tolist()},
                    contact_evidence=self.evidence,
                    previous_actuator_telemetry=self.controller._rotor_telemetry)

    def _request(self, kind, request_id=None, **values):
        if self.pending is not None:
            raise RuntimeError('Previous grasp service request is still pending')
        identity = {'schema_version': 1, 'command_id': self.command_id,
                    'request_id': request_id or uuid.uuid4().hex, 'kind': kind}
        self.pending = identity
        atomic_json(self.runtime / 'x500_grasp_request.json', {**identity, **values})
        return identity

    def _response(self):
        path = self.runtime / 'x500_grasp_response.json'
        if not path.exists():
            return None
        response = json.loads(path.read_text())
        if any(response.get(key) != self.pending[key] for key in ('command_id', 'request_id', 'kind')):
            return None
        if response.get('status') == 'error':
            raise RuntimeError('Grasp service: ' + str(response.get('error')))
        if response.get('status') not in ('published', 'planned', 'audited'):
            return None
        self.pending = None
        return response

    def _ego(self, position, yaw, next_phase):
        self.hold_position = self.hold_yaw = None
        self.goal_position, self.goal_yaw = np.asarray(position).copy(), float(yaw)
        self.after_goal = next_phase
        self._request('ego_goal', position_world_m=self.goal_position.tolist(), yaw_rad=self.goal_yaw)
        self._phase('ego_publication')

    def _stable(self, position, quaternion, velocity, angular_velocity, dt):
        from x500_runtime_base import _yaw_from_quat_xyzw, _wrap_pi
        valid = (np.linalg.norm(position - self.goal_position) <= .005 and
                 np.linalg.norm(velocity) <= .03 and
                 np.linalg.norm(angular_velocity) <= .03 and
                 abs(_wrap_pi(_yaw_from_quat_xyzw(quaternion) -
                              heading_to_body_yaw(self.goal_yaw))) <= math.radians(1))
        self.stable_elapsed = self.stable_elapsed + dt if valid else 0.0
        return self.stable_elapsed >= 1.0

    def start(self, command_id, target):
        if self.phase != 'idle' or self.command_id:
            raise RuntimeError('SO100 already has an active or carried pickup')
        if str(target.GetPath()) != self.configured_target_path:
            raise ValueError('Pickup command does not identify the configured original target')
        self.command_id = str(command_id)
        self.pickup_started_monotonic = time.monotonic()
        self.target_path = str(target.GetPath())
        self.standard_position, self.standard_yaw = self._pickup_navigation_origin()
        self.monitor = X500ContactMonitor(self.stage, self.controller._dc, self.target_path,
                                          self.robot_path, minimum_lift_m=.08,
                                          event_log_path=self.contact_log_path('x500_finger_contacts.jsonl'))
        self._phase('prepare')
        self.controller._write_scene_object_command_state(self.command_id, 'running',
                message='SO100 assisted pickup started' if self.assisted else 'SO100 physical pickup started',
                extra={'executed': False, 'robot_kind': 'x500_so100',
                       'execution_mode': 'assisted' if self.assisted else 'physical'})

    def _pickup_navigation_origin(self):
        event = json.loads(Path(self.controller._goal_event_file).read_text())['goal']
        return np.asarray(event['position'], dtype=float), float(event['rpy'][2])

    def _plan(self, segments, *, carrying=False, support_departure=False, contact_approach=False):
        if support_departure and (not carrying or segments):
            raise ValueError('Support departure requires the whole payload and no arm segments')
        if contact_approach and (carrying or support_departure or segments):
            raise ValueError('Contact approach requires an open jaw, no payload and no arm segments')
        from pxr import Usd, UsdPhysics
        from x500_runtime_base import INVALID_HANDLE
        position, quaternion, _, _ = self.controller._read_state()
        self.frozen_base_position = position.copy()
        self.frozen_base_quaternion = quaternion.copy()
        from x500_runtime_base import _yaw_from_quat_xyzw
        self.hold_position = position.copy()
        self.hold_yaw = _yaw_from_quat_xyzw(quaternion)
        # This changes a control reference, never a body state. Preserve the
        # existing PI moment when switching from the settled EGO reference.
        if not support_departure:
            self.controller._rotor_actuator.request_attitude_reference_handoff()
        # An independent support audit is not an arm-reference handoff. The
        # measured frame reset must not write a new attitude integral bias.
        self.hold_acceleration = np.zeros(3)
        self.controller._target_yaw = self.hold_yaw
        self.controller._ego_target_yaw_rate = 0.0
        rotation = quaternion_rotation_xyzw(quaternion)
        inverse_quaternion = [-quaternion[0], -quaternion[1], -quaternion[2], quaternion[3]]
        world_pose = [*(-rotation.T @ position).tolist(), inverse_quaternion[3], *inverse_quaternion[:3]]
        q = [float(self.controller._dc.get_dof_position(self.controller._gripper_dofs[name]))
             for name in ARM_JOINT_NAMES]
        velocity = [float(self.controller._dc.get_dof_velocity(self.controller._gripper_dofs[name]))
                    for name in ARM_JOINT_NAMES]
        if not np.isfinite(velocity).all():
            raise RuntimeError('Actual arm velocity is invalid')
        if not support_departure and max(map(abs, velocity)) > .03:
            raise RuntimeError('Arm must physically settle before freezing its planning frame')
        if support_departure:
            # This certificate covers actual q +/- .02 throughout a drone-only
            # translation. It has no zero joint-speed boundary condition, unlike
            # a CuRobo arm trajectory. Keep measured velocities in the request.
            self._event('support_departure_native_joint_state',
                        position_rad=q, velocity_rad_s=velocity,
                        joint_position_budget_rad=.02)
        locks = {}
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.robot_path)):
            if not prim.IsA(UsdPhysics.RevoluteJoint) or prim.GetName() in ARM_JOINT_NAMES:
                continue
            dof = self.controller._dc.find_articulation_dof(self.controller._articulation, prim.GetName())
            if dof == INVALID_HANDLE:
                raise RuntimeError('Missing actual locked joint: ' + prim.GetName())
            locks[prim.GetName()] = float(self.controller._dc.get_dof_position(dof))
        self.locked_gripper_position = locks[GRIPPER_JOINT_NAME]
        model = copy.deepcopy(self.collision_model)
        model['scene_alignment'] = require_scene_alignment(self.stage, self.case, model['world_mesh'], robot_path=self.robot_path)
        model['world_mesh']['pose'] = world_pose
        if carrying:
            attached = self.assisted is not None and self.assisted.attached
            if not attached and not self.evidence.get('contact_verified'):
                raise RuntimeError('Payload model requires sustained actual bilateral contact')
            model['payload_spheres'] = {'attached_link': 'so100_gripper', 'spheres': self.payload_spheres,
                                        'target_coverage': self.payload_coverage,
                                        'payload_transfer': self.payload_transfer}
        else:
            self.frozen_target = copy.deepcopy(self.evidence.get('target'))
            if self.frozen_target is None:
                raise RuntimeError('Actual target body is unavailable for planning')
            if (np.linalg.norm(self.frozen_target['linear_velocity_world_m_s']) > .01 or
                    np.linalg.norm(self.frozen_target['angular_velocity_world_rad_s']) > .03):
                raise RuntimeError('Actual target must settle before freezing its collision model')
            model['target_meshes'] = target_meshes(
                self.native_target_pieces, self.native_target_coverage,
                self.frozen_target['position_world_m'], self.frozen_target['quaternion_xyzw'],
                position, quaternion, self.target_translation_budget_m,
                self.target_rotation_budget_rad)
        identity = {'schema_version': 1, 'command_id': self.command_id, 'request_id': uuid.uuid4().hex}
        for segment in segments:
            if segment['kind'] == 'pose':
                # Placement describes the desired tool pose in the world.
                # Arrival tolerance must not silently displace that pose by
                # treating ideal-placement coordinates as actual-base local.
                planned_rotation = quaternion_rotation_xyzw(self.placement_base_quaternion)
                world_position = (planned_rotation @ np.asarray(segment['position_xyz']) +
                                  np.asarray(self.placement['open_base_position_world_m']))
                segment['position_xyz'] = (rotation.T @ (world_position - position)).tolist()
                w, x, y, z = segment['quaternion_wxyz']
                world_rotation = planned_rotation @ quaternion_rotation_xyzw([x, y, z, w])
                segment['quaternion_wxyz'] = quaternion_wxyz(rotation.T @ world_rotation)
        request = {**identity, **model, 'source_urdf': str(URDF_PATH), 'base_link': 'base_link',
                   'tool_frame': 'so100_gripper', 'active_joint_names': list(ARM_JOINT_NAMES),
                   'current_q': q, 'current_velocity': velocity, 'lock_joints': locks, 'segments': segments}
        from x500_so100_robot import arm_effort_unlimited
        if carrying and not support_departure and not arm_effort_unlimited():
            from x500_native_inertia import capture_native_inertias
            from x500_so100_robot import joint_drive_gains
            from pxr import UsdGeom
            if UsdGeom.GetStageMetersPerUnit(self.stage) != 1 or str(UsdGeom.GetStageUpAxis(self.stage)) != 'Z':
                raise ValueError('Loaded dynamics requires the original SI/Z-up native stage')
            body_names = list(self.collision_model['collision_spheres'])
            body_paths = {name: self.robot_path + '/base_link/' + name for name in body_names}
            body_paths['actual_target'] = self.target_path
            snapshot = capture_native_inertias(body_paths=body_paths, dc=self.controller._dc,
                physics_clock_getter=lambda: (self.evidence['physics_step'], self.evidence['physics_time_s']))
            caps = {name: float(self.controller._dc.get_dof_properties(
                self.controller._gripper_dofs[name]).max_effort) for name in ARM_JOINT_NAMES}
            if any(caps[name] != joint_drive_gains(name, carrying=True)[2] for name in ARM_JOINT_NAMES):
                raise ValueError('Loaded dynamics effort caps differ from the original physical drives')
            request['loaded_dynamics'] = {'schema_version': 1, 'native_snapshot': snapshot,
                'robot_body_names': body_names,
                'robot_body_paths': {name: body_paths[name] for name in body_names},
                'base_quaternion_xyzw': quaternion.tolist(),
                'effort_caps_nm': caps, 'scope': 'nominal stationary-base inverse dynamics'}
        if contact_approach:
            from x500_grasp_geometry import NativeConvexTargetSection
            if self.unconditional_anchor:
                anchor = np.asarray(self.placement['grasp_point_world_m'], dtype=float)
                half = float(self.unconditional_bbox_half_m)
                plan_low, plan_high = anchor - half, anchor + half
                plan_section = None
            else:
                section = NativeConvexTargetSection(self.native_target_pieces,
                    self.frozen_target['position_world_m'], self.frozen_target['quaternion_xyzw'])
                vertices = np.concatenate([np.asarray(piece) for pieces in self.native_target_pieces.values()
                                           for piece in pieces])
                target_rotation = quaternion_rotation_xyzw(self.frozen_target['quaternion_xyzw'])
                vertices = vertices @ target_rotation.T + self.frozen_target['position_world_m']
                plan_low, plan_high = vertices.min(0), vertices.max(0)
                plan_section = section
            placement = self.geometry.plan(q, plan_low, plan_high,
                base_quat_xyzw=quaternion, grasp_point_world=self.placement['grasp_point_world_m'],
                open_clearance_m=self.placement['open_clearance_m'], native_target_section=plan_section)
            end = np.asarray(placement['closed_base_position_world_m'])
            self.contact_approach_origin = position.copy()
            self.contact_approach_delta = end - position
            self.contact_approach_q = np.asarray(q)
            self.contact_approach_locks = locks.copy()
            self.contact_approach_placement = placement
            del request['segments']
            request['kind'] = 'contact_approach_audit'
            request['contact_approach'] = {
                'base_pose_world': {'position_xyz': position.tolist(),
                                   'quaternion_wxyz': [quaternion[3], *quaternion[:3]]},
                'translation_world_m': self.contact_approach_delta.tolist(),
                'budgets': {'joint_rad': .02, 'base_translation_m': .005, 'base_rotation_rad': .01,
                            'joint_rad_by_name': {name: .02 for name in (*ARM_JOINT_NAMES, *locks)}},
                'target_pose_world': copy.deepcopy(self.frozen_target),
                'native_target_pieces': self.native_target_pieces,
                'native_target_coverage': self.native_target_coverage,
                'robot_body_properties': self._robot_mass_com(),
                'collision_radius_m': self.case['flight']['collision_radius_m'],
                'physics_step': self.evidence['physics_step'],
                'physics_time_s': self.evidence['physics_time_s']}
        if support_departure:
            from x500_departure_orientation import make_support_attitude_domain, validate_departure_domain
            self.departure_orientation_domain = make_support_attitude_domain([quaternion[3], *quaternion[:3]])
            validate_departure_domain(self.departure_orientation_domain, [quaternion[3], *quaternion[:3]])
            self.departure_joint_bounds = {name: .02 for name in (*ARM_JOINT_NAMES, *locks)}
            del request['segments']
            request['kind'] = 'support_departure_audit'
            request['support_departure'] = {
                'base_pose_world': {'position_xyz': position.tolist(),
                    'quaternion_wxyz': [quaternion[3], *quaternion[:3]]},
                'translation_world_m': [0.0, 0.0, .090],
                'budgets': {'joint_rad': .02, 'base_translation_m': .005, 'base_rotation_rad': .01,
                            'joint_rad_by_name': self.departure_joint_bounds.copy()},
                'orientation_domain': copy.deepcopy(self.departure_orientation_domain),
                'support_contacts': copy.deepcopy(self.evidence['other_target_support_contacts']),
                'native_target_pieces': self.native_target_pieces[self.target_key],
                'target_pose_world': copy.deepcopy(self.evidence['target']),
                'contact_position_budget_m': self.native_target_coverage['padding_m_by_link'][self.target_key],
                'physics_step': self.evidence['physics_step'],
                'physics_time_s': self.evidence['physics_time_s'],
            }
            self.departure_origin = position.copy()
            self.departure_q = np.asarray(q)
            self.departure_locks = locks.copy()
            # Preserve the settled drive targets. Replacing them with measured
            # q would remove their equilibrium gravity compensation and cause
            # a second static deflection while the planner freezes that q.
            for name in ARM_JOINT_NAMES:
                self.joint_velocity_targets[name] = 0.0
        self.plan_input = self.runtime / ('arm_request_' + identity['request_id'] + '.json')
        self.plan_output = self.runtime / ('arm_result_' + identity['request_id'] + '.json')
        atomic_json(self.plan_input, request)
        self.plan_identity = identity
        self.carry_plan = carrying
        if carrying and not support_departure:
            from x500_carry_candidates import select_carry_candidates
            if segments:
                raise ValueError('Carried arm goals must be selected from the actual captured load')
            self._carry_selection_request = request
            work = partial(select_carry_candidates, request=copy.deepcopy(request),
                           base_position_world_m=position.tolist(),
                           base_quaternion_xyzw=quaternion.tolist(),
                           robot_body_properties=self._robot_mass_com(),
                           raw_payload_spheres=copy.deepcopy(self.raw_payload_spheres[self.target_key]),
                           collision_radius_m=self.case['flight']['collision_radius_m'])
            self._carry_selection_task = asyncio.get_event_loop().run_in_executor(None, work)
            self._phase('carry_selection')
            return
        kind = ('contact_approach_audit' if contact_approach else
                'support_departure_audit' if support_departure else 'arm_plan')
        self._request(kind, request_id=identity['request_id'],
                      plan_request_path=str(self.plan_input), plan_output_path=str(self.plan_output))
        self._phase(kind if kind != 'arm_plan' else 'arm_planning')

    def _accept_carry_selection(self):
        assisted = self.assisted is not None and self.assisted.attached and self.assisted.lift_verified
        if not assisted and (self.evidence.get('grip_retained') is not True or
                self.evidence.get('lift_milestone_verified') is not True):
            raise RuntimeError('Actual captured load was lost during carry selection')
        result = self._carry_selection_task.result()
        self._event('actual_load_carry_candidates', candidates=result['candidates'],
                    audit=result['audit'])
        goals = [candidate['goal_q'] for candidate in result['candidates']]
        if not goals:
            raise RuntimeError('Finite actual-load carry search returned no candidate')
        request = self._carry_selection_request
        request['segments'] = [{'name': 'fold_carried_arm', 'kind': 'cspace',
                                'goal_q': goals[0], 'goal_candidates_q': goals}]
        atomic_json(self.plan_input, request)
        self._request('arm_plan', request_id=self.plan_identity['request_id'],
                      plan_request_path=str(self.plan_input), plan_output_path=str(self.plan_output))
        self._phase('arm_planning')

    def _accept_support_departure(self):
        result = json.loads(self.plan_output.read_text())
        if any(result.get(key) != value for key, value in self.plan_identity.items()):
            raise ValueError('Support departure certificate identity mismatch')
        if (result.get('kind') != 'support_departure_audit' or result.get('status') != 'audited' or
                result.get('audit_certified') is not True or
                result.get('certificate', {}).get('audit_certified') is not True):
            raise ValueError('Complete continuous support departure was not certified')
        certificate = result['certificate']
        from x500_support_departure import NUMERICAL_TOLERANCE_M, _json_sha, validated_world_colliders
        from x500_departure_orientation import validate_departure_domain, SUPPORT_DOMAIN_SCHEMA
        if self.departure_orientation_domain.get('schema') != SUPPORT_DOMAIN_SCHEMA:
            raise ValueError('Support execution requires the current frozen attitude domain')
        validate_departure_domain(self.departure_orientation_domain,
                                  [self.frozen_base_quaternion[3], *self.frozen_base_quaternion[:3]])
        if (certificate.get('schema') != 'x500.directional_support_departure.audit.v2' or
                certificate.get('orientation_domain') != self.departure_orientation_domain or
                certificate.get('budget_metadata', {}).get('limits') != {
                    'joint_rad': .02, 'base_translation_m': .005, 'base_rotation_rad': .01,
                    'joint_rad_by_name': self.departure_joint_bounds} or
                certificate.get('translation_world_m') != [0., 0., .090]):
            raise ValueError('Departure certificate does not cover the frozen control domain')
        source = certificate.get('geometry_source_hashes', {})
        request = json.loads(self.plan_input.read_text())
        native = result.get('native_query_metadata', {})
        if (source.get('orientation_domain_sha256') != _json_sha(self.departure_orientation_domain) or
                source.get('scene_mesh_sha256') != scene_mesh_sha256(self.collision_model['world_mesh']) or
                source.get('world_source_colliders_sha256') != _json_sha(
                    validated_world_colliders(self.collision_model['world_mesh'])) or
                source.get('fresh_support_contacts_sha256') != _json_sha(request['support_departure']['support_contacts']) or
                source.get('payload_transfer_sha256') != _json_sha(request['payload_spheres']['payload_transfer']) or
                source.get('native_endpoint_query_sha256') != _json_sha(native) or
                native.get('orientation_domain_sha256') != _json_sha(self.departure_orientation_domain) or
                native.get('native_orientation_corner_count') != 2 or
                native.get('native_vertical_corner_count') != 2):
            raise ValueError('Departure certificate source binding differs from the actual request')
        raw = np.concatenate(self.native_target_pieces[self.target_key]).astype(np.float64)
        if source.get('original_raw_native_vertices_sha256') != hashlib.sha256(raw.astype('<f8').tobytes()).hexdigest():
            raise ValueError('Departure raw target geometry differs from the original physical target')
        planes = certificate.get('supported_surface_planes')
        if not isinstance(planes, list) or not planes:
            raise ValueError('Departure requires explicit original support-plane guards')
        mesh = self.collision_model['world_mesh']
        vertices = np.asarray(mesh['vertices'])
        faces = np.asarray(mesh['faces'])
        checked = []
        for plane in planes:
            if set(plane) != {'triangle_index', 'point_world_m', 'normal_world', 'maximum_raw_penetration_m'}:
                raise ValueError('Malformed departure support-plane guard')
            index = plane['triangle_index']
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(faces):
                raise ValueError('Departure support plane has no original triangle')
            triangle = vertices[faces[index]]
            normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
            normal /= np.linalg.norm(normal)
            point = np.asarray(plane['point_world_m'], dtype=float)
            claimed = np.asarray(plane['normal_world'], dtype=float)
            bound = plane['maximum_raw_penetration_m']
            if (point.shape != (3,) or claimed.shape != (3,) or
                    not np.isfinite(point).all() or not np.isfinite(claimed).all() or
                    not np.allclose(point, triangle[0], rtol=0, atol=1e-12) or
                    not np.allclose(claimed, normal, rtol=0, atol=1e-12) or
                    isinstance(bound, bool) or bound != request['support_departure']['contact_position_budget_m']):
                raise ValueError('Departure support guard differs from its original mesh or contact bound')
            checked.append((point, normal, float(bound)))
        self.departure_raw_vertices = raw
        self.departure_support_planes = checked
        self.departure_numerical_tolerance_m = NUMERICAL_TOLERANCE_M
        self._check_departure_raw_support_planes()
        self.departure_certificate = result
        self.payload_body = self.controller._dc.get_rigid_body(self.target_path)
        self._event('support_departure_certified', request_id=self.plan_identity['request_id'],
                    path=str(self.plan_output))
        self._phase('support_departure')

    def _check_departure_raw_support_planes(self):
        # monitor.on_step reads the actual DC target pose in this same callback.
        # Never substitute the predicted gripper FK or a nominal arc pose.
        target = self.evidence['target']
        points = (self.departure_raw_vertices @ quaternion_rotation_xyzw(target['quaternion_xyzw']).T +
                  np.asarray(target['position_world_m']))
        if not np.isfinite(points).all():
            raise RuntimeError('Actual departure target vertices are invalid')
        for point, normal, bound in self.departure_support_planes:
            minimum = float(np.min((points-point) @ normal))
            if minimum < -bound-self.departure_numerical_tolerance_m:
                raise RuntimeError('Actual raw target exceeded the original support-plane contact bound')

    def _execute_support_departure(self, dt, position, quaternion, velocity, angular_velocity):
        # A smooth physical hover reference; no pose/velocity or joint-state writes.
        # The certified full world sweep applies to the entire extended robot/load.
        duration = 6.0
        fraction = min(self.phase_elapsed / duration, 1.0)
        from x500_support_reference import support_lift_reference
        dz, vz, az = support_lift_reference(self.phase_elapsed)
        self.hold_position = self.departure_origin + np.array([0., 0., dz])
        self.hold_velocity = np.array([0., 0., vz])
        self.hold_acceleration = np.array([0., 0., az])
        if self.phase_elapsed > duration + 10.0:
            raise TimeoutError('Actual support departure did not lift and settle the whole payload')
        settled = (fraction == 1.0 and np.linalg.norm(velocity) <= .03 and
                   np.linalg.norm(angular_velocity) <= .03 and self.evidence['holding_verified'])
        if self._postlift_solver_task is not None:
            if self._postlift_solver_task.done():
                self._postlift_solver_task.result()
                joint_velocity = np.asarray([float(self.controller._dc.get_dof_velocity(
                    self.controller._gripper_dofs[name])) for name in ARM_JOINT_NAMES])
                if not np.isfinite(joint_velocity).all():
                    raise RuntimeError('Actual postlift arm velocity is invalid')
                settled = settled and bool(np.all(np.abs(joint_velocity) <= .03))
            else:
                settled = False
        self.stable_elapsed = self.stable_elapsed + dt if settled else 0.0
        if self.stable_elapsed >= 1.0:
            if self._postlift_solver_task is None:
                self._event('actual_support_departure_verified', contact_evidence=self.evidence)
                from x500_postlift_solver import refine_postlift_solver
                self._postlift_solver_task = asyncio.ensure_future(refine_postlift_solver(self))
                self.stable_elapsed = 0.0
            else:
                self._activate_carried_manipulation_limits()
                self._plan([], carrying=True)

    def _accept_plan(self):
        plan = json.loads(self.plan_output.read_text())
        if any(plan.get(key) != value for key, value in self.plan_identity.items()):
            raise ValueError('Native arm plan identity mismatch')
        if plan.get('success') is not True or plan.get('joint_names') != list(ARM_JOINT_NAMES):
            raise ValueError('Native CuRobo plan did not succeed for the original five joints')
        self.trajectories = plan['segments']
        if not self.trajectories or any(segment.get('success') is not True for segment in self.trajectories):
            raise ValueError('Every requested native arm segment must succeed')
        for segment in self.trajectories:
            for name in ('position', 'velocity', 'acceleration', 'jerk'):
                values = np.asarray(segment[name], dtype=float)
                if values.ndim != 2 or values.shape[1] != 5 or not np.isfinite(values).all():
                    raise ValueError('Invalid native arm trajectory ' + name)
            times = np.asarray(segment['time_s'], dtype=float)
            if (times.shape != (len(segment['position']),) or len(times) < 2 or
                    not np.isfinite(times).all() or times[0] != 0 or not np.all(np.diff(times) > 0) or
                    any(len(segment[name]) != len(times)
                        for name in ('position', 'velocity', 'acceleration', 'jerk'))):
                raise ValueError('Invalid native interpolation times')
        actual = np.array([self.controller._dc.get_dof_position(self.controller._gripper_dofs[name])
                           for name in ARM_JOINT_NAMES])
        if np.max(np.abs(actual - np.asarray(self.trajectories[0]['position'])[0])) > .02:
            raise ValueError('Actual arm moved away from the native trajectory initial state')
        self.segment_index, self.trajectory_elapsed = 0, 0.0
        self._event('native_plan_accepted', request_id=self.plan_identity['request_id'],
                    path=str(self.plan_output), carrying=self.carry_plan)
        if self.carry_plan and self.assisted is None:
            self.payload_body = self.controller._dc.get_rigid_body(self.target_path)
        self._phase('arm_execution')

    def _accept_contact_approach(self):
        from x500_support_departure import _json_sha
        result = json.loads(self.plan_output.read_text())
        request = json.loads(self.plan_input.read_text())
        if (any(result.get(key) != value for key, value in self.plan_identity.items()) or
                result.get('kind') != 'contact_approach_audit' or result.get('status') != 'audited' or
                result.get('request_sha256') != _json_sha(request) or
                not isinstance(result.get('certificate'), dict)):
            raise ValueError('Complete actual-state contact approach was not certified')
        if (result.get('audit_certified') is not True or
                result['certificate'].get('certified') is not True):
            if not self.relax_collision_checks:
                raise ValueError('Complete actual-state contact approach was not certified')
            self._event('contact_approach_audit_relaxed', request_id=self.plan_identity['request_id'],
                        path=str(self.plan_output), audit_certified=result.get('audit_certified'),
                        certificate_certified=result['certificate'].get('certified'))
        self._event('contact_approach_certified', request_id=self.plan_identity['request_id'],
                    path=str(self.plan_output), translation_world_m=self.contact_approach_delta.tolist())
        self._phase('contact_approach')

    def _execute_contact_approach(self, dt, position, quaternion, velocity, angular_velocity):
        duration = 4.0
        fraction = min(self.phase_elapsed / duration, 1.0)
        blend = 10*fraction**3 - 15*fraction**4 + 6*fraction**5
        derivative = (30*fraction**2 - 60*fraction**3 + 30*fraction**4) / duration
        second = (60*fraction - 180*fraction**2 + 120*fraction**3) / duration**2
        self.hold_position = self.contact_approach_origin + blend*self.contact_approach_delta
        self.hold_velocity = derivative*self.contact_approach_delta
        self.hold_acceleration = second*self.contact_approach_delta
        settled = (fraction == 1 and np.linalg.norm(position-self.hold_position) <= .005 and
                   np.linalg.norm(velocity) <= .03 and np.linalg.norm(angular_velocity) <= .03)
        self.stable_elapsed = self.stable_elapsed + dt if settled else 0.0
        if self.phase_elapsed > duration + 5:
            raise TimeoutError('Actual fixed-arm contact approach did not settle')
        if self.stable_elapsed >= .5:
            self.placement = self.contact_approach_placement
            self.frozen_base_position = position.copy()
            self.frozen_base_quaternion = quaternion.copy()
            self.hold_position = position.copy()
            self._begin_closure()

    def _begin_closure(self):
        self._phase('close_fingers')
        start = float(self.controller._dc.get_dof_position(
            self.controller._gripper_dofs[GRIPPER_JOINT_NAME]))
        preload = .08 if self.assisted is None else 0.0
        self.closing_reference = ClosingReference(start, self.placement['gripper_closed_rad'] - preload)
        self.controller._gripper_position_targets[GRIPPER_JOINT_NAME] = start
        self._event('closing_reference', start_rad=start, end_rad=self.closing_reference.end,
                    duration_s=self.closing_reference.duration,
                    max_velocity_rad_s=self.closing_reference.max_velocity)

    def _execute_arm(self, dt):
        segment = self.trajectories[self.segment_index]
        times = np.asarray(segment['time_s'])
        # The measured state follows the previously applied drive command.
        # Comparing it to a future sample adds v*dt to the physical error.
        expected = [float(np.interp(self.trajectory_elapsed, times,
                    np.asarray(segment['position'])[:, index])) for index in range(5)]
        errors = [abs(self.controller._dc.get_dof_position(self.controller._gripper_dofs[name]) -
                      expected[index]) for index, name in enumerate(ARM_JOINT_NAMES)]
        if not np.isfinite(errors).all():
            raise RuntimeError('Actual arm trajectory state is nonfinite')
        if max(errors) > .08:
            raise RuntimeError('Physical arm failed native trajectory tracking: ' + str(max(errors)))
        self.trajectory_elapsed += dt
        for index, name in enumerate(ARM_JOINT_NAMES):
            self.controller._gripper_position_targets[name] = float(np.interp(
                self.trajectory_elapsed, times, np.asarray(segment['position'])[:, index]))
            self.joint_velocity_targets[name] = float(np.interp(
                self.trajectory_elapsed, times, np.asarray(segment['velocity'])[:, index]))
        if self.trajectory_elapsed < times[-1]:
            return
        for name in ARM_JOINT_NAMES:
            self.joint_velocity_targets[name] = 0.0
        actual_velocity = [float(self.controller._dc.get_dof_velocity(self.controller._gripper_dofs[name]))
                           for name in ARM_JOINT_NAMES]
        if not np.isfinite(actual_velocity).all():
            raise RuntimeError('Actual arm endpoint velocity is nonfinite')
        settled = max(errors) <= .02 and max(map(abs, actual_velocity)) < .03
        self.stable_elapsed = self.stable_elapsed + dt if settled else 0.0
        if self.trajectory_elapsed > times[-1] + 5.0:
            raise TimeoutError('Physical arm did not settle at the native endpoint')
        if self.stable_elapsed < .5:
            return
        self.segment_index += 1
        self.trajectory_elapsed = self.stable_elapsed = 0.0
        if self.segment_index < len(self.trajectories):
            return
        self._arm_segments_finished()

    def _arm_segments_finished(self):
        """Operation boundary; the evaluator supplies its own release/retract flow."""
        if self.carry_plan:
            self._phase('verify_lift')
        elif self.closing_diagnostic is not None:
            # The explicit nonaccepting closure experiment retains its original
            # fixed-base protocol and cannot emit a successful pickup receipt.
            self._begin_closure()
        else:
            self._plan([], contact_approach=True)

    def _configure_support_elbow_drive(self):
        """Increase only verified-grip elbow stiffness before the fresh audit.

        This changes a physical motor gain, never measured q/v or the drive
        command. All position/contact/collision limits remain independently
        enforced. A new frozen complete certificate follows this change.
        """
        from pxr import UsdPhysics
        from x500_so100_robot import joint_drive_gains
        if self.closing_diagnostic is not None or not self.evidence['contact_verified']:
            raise RuntimeError('Support elbow drive requires verified normal bilateral grip')
        name = 'so100_elbow_flex'
        dc = self.controller._dc
        dof = self.controller._gripper_dofs[name]
        properties = dc.get_dof_properties(dof)
        before = (float(properties.stiffness), float(properties.damping), float(properties.max_effort))
        if not np.allclose(before, joint_drive_gains(name), rtol=1e-6, atol=1e-8):
            raise RuntimeError('Unexpected initial native elbow drive properties')
        joint_state_before = {joint: (float(dc.get_dof_position(handle)), float(dc.get_dof_velocity(handle)))
                              for joint, handle in self.controller._gripper_dofs.items()}
        position_targets = self.controller._gripper_position_targets.copy()
        velocity_targets = self.joint_velocity_targets.copy()
        unchanged_fields = ('damping', 'max_effort', 'max_velocity', 'lower', 'upper', 'drive_mode', 'type', 'has_limits')
        unchanged = {field: getattr(properties, field) for field in unchanged_fields}
        native_before = {}
        for joint, handle in self.controller._gripper_dofs.items():
            current = dc.get_dof_properties(handle)
            native_before[joint] = {field: getattr(current, field) for field in ('stiffness', *unchanged_fields)}
        stiffness, damping, effort = joint_drive_gains(name, support_departure=True)
        drive = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(self.robot_path+'/base_link/joints/'+name), 'angular')
        if drive.GetTypeAttr().Get() != 'force':
            raise RuntimeError('Support elbow must retain its force drive')
        if not drive.GetStiffnessAttr().Set(stiffness*math.pi/180):
            raise RuntimeError('Could not author support elbow drive stiffness')
        properties.stiffness = stiffness
        if not dc.set_dof_properties(dof, properties):
            raise RuntimeError('Could not apply support elbow drive stiffness')
        actual = dc.get_dof_properties(dof)
        native_after = {}
        for joint, handle in self.controller._gripper_dofs.items():
            current = dc.get_dof_properties(handle)
            native_after[joint] = {field: getattr(current, field) for field in ('stiffness', *unchanged_fields)}
        expected_native = {joint: fields.copy() for joint, fields in native_before.items()}
        expected_native[name]['stiffness'] = stiffness
        if (native_after != expected_native
                or any(getattr(actual, field) != value for field, value in unchanged.items())
                or float(actual.stiffness) != stiffness
                or not math.isclose(float(drive.GetStiffnessAttr().Get())*180/math.pi, stiffness, rel_tol=1e-6)
                or any((float(dc.get_dof_position(handle)), float(dc.get_dof_velocity(handle))) !=
                       joint_state_before[joint] for joint, handle in self.controller._gripper_dofs.items())
                or position_targets != self.controller._gripper_position_targets
                or velocity_targets != self.joint_velocity_targets):
            raise RuntimeError('Support elbow gain update changed other properties or actual joint state')
        self._support_elbow_drive_step = self.evidence['physics_step']
        serialize_properties = lambda values: {joint: {field: value if isinstance(value, (int, float, bool))
                                                       else str(value) for field, value in fields.items()}
                                               for joint, fields in values.items()}
        self._event('support_elbow_drive_configuration', joint=name,
                    previous_stiffness_nm_per_rad=before[0], stiffness_nm_per_rad=stiffness,
                    damping_nm_s_per_rad=damping, maximum_effort_nm=effort,
                    actual_joint_states_unchanged=joint_state_before,
                    native_properties_before=serialize_properties(native_before),
                    native_properties_after=serialize_properties(native_after),
                    unchanged_position_targets_rad=position_targets,
                    unchanged_velocity_targets_rad_s=velocity_targets,
                    physics_step=self.evidence['physics_step'])

    async def _prepare_payload(self):
        try:
            from x500_support_physics import refine_support_physics
            await refine_support_physics(self)
            # The target's rigid local geometry was already exported completely.
            # Re-expressing it through a later world pose introduces floating
            # roundoff and a different source hash. Reuse that same immutable
            # geometry/cover, and transfer it with the fresh measured body pose.
            if (self.target_path != self.configured_target_path or
                    self.target_path.rsplit('/', 1)[-1] != self.target_key or
                    len(self.raw_payload_spheres[self.target_key]) != self.raw_payload_coverage['total_spheres']):
                raise ValueError('Complete original payload geometry is missing')
            self._event('payload_geometry_reused',
                        native_geometry_sha256=self.raw_payload_coverage['native_geometry_sha256'],
                        total_spheres=self.raw_payload_coverage['total_spheres'])
        except Exception as error:
            self.error = 'payload collision model: ' + str(error)

    def _freeze_payload_model(self):
        # Runs synchronously within one physics callback after cooking finishes.
        # The monitor and model share the exact same measured reference pair.
        original_drift_limit = self.monitor.maximum_relative_drift_m
        original_rotation_limit = self.monitor.maximum_relative_rotation_rad
        reference = self.monitor.freeze_payload_reference()
        # Tighten future permitted COM motion, keeping the entire original shape
        # cover and rotation allowance. Monitoring and model use the same limit.
        self.monitor.maximum_relative_drift_m = .005
        self._event('payload_reference_frozen', reference=reference,
                    reference_validation_drift_m=original_drift_limit,
                    reference_validation_rotation_rad=original_rotation_limit,
                    maximum_relative_drift_m=self.monitor.maximum_relative_drift_m,
                    maximum_relative_rotation_rad=self.monitor.maximum_relative_rotation_rad)
        target, jaw = reference['target'], reference['jaw']
        rotation = quaternion_rotation_xyzw(jaw['quaternion_xyzw']).T
        target_rotation = quaternion_rotation_xyzw(target['quaternion_xyzw'])
        translation = np.asarray(target['position_world_m']) - np.asarray(jaw['position_world_m'])
        com = np.asarray(target['com_body_m'])
        self.payload_spheres = []
        for sphere in self.raw_payload_spheres[self.target_key]:
            center, radius = np.asarray(sphere['center']), sphere['radius']
            rotation_margin = 2 * math.sin(self.monitor.maximum_relative_rotation_rad / 2) * (
                np.linalg.norm(center - com) + radius)
            self.payload_spheres.append({
                'center': (rotation @ (target_rotation @ center + translation)).tolist(),
                'radius': float(radius + self.monitor.maximum_relative_drift_m + rotation_margin)})
        coverage = self.raw_payload_coverage
        self.payload_transfer = {'target_path': self.target_path, 'physical_attachment': False,
                                 'collision_model_link': 'so100_gripper',
                                 'actual_contact_verified': True, 'target_coverage': coverage,
                                 'reference': reference,
                                 'maximum_relative_drift_m': self.monitor.maximum_relative_drift_m,
                                 'maximum_relative_rotation_rad': self.monitor.maximum_relative_rotation_rad,
                                 'sphere_inflation': 'COM drift plus 2*sin(rotation_limit/2)*COM lever bound',
                                 'static_world_retained': True}
        self.payload_coverage = {'cell_size_m': coverage['cell_size_m'],
                                 'padding_m': coverage['padding_m_by_link'][self.target_key],
                                 'total_spheres': coverage['total_spheres'],
                                 'source_sha256': coverage['native_geometry_sha256']}

    def _activate_carried_manipulation_limits(self):
        from x500_carry_envelope import payload_motion_cover, CARRIED_FLIGHT_DRIFT_M, CARRIED_FLIGHT_ROTATION_RAD
        from x500_support_departure import _json_sha
        task = self._postlift_solver_task
        lift = self.evidence.get('target_lift_m')
        if (isinstance(lift, bool) or not isinstance(lift, (float, int)) or not math.isfinite(lift) or
                not math.isfinite(self.phase_elapsed) or not math.isfinite(self.stable_elapsed) or self.phase != 'support_departure' or self.phase_elapsed < 6.0 or
                self.stable_elapsed < 1.0 or self.closing_diagnostic is not None or
                task is None or not task.done() or
                not self.evidence.get('holding_verified') or not self.evidence.get('lift_verified') or
                not self.evidence.get('contact_verified') or
                lift < .08 or
                self.evidence.get('other_target_support_contacts') or
                not self.monitor._payload_reference_frozen or
                self.monitor.maximum_relative_drift_m != .005 or
                self.monitor.maximum_relative_rotation_rad != .03 or
                self.payload_transfer.get('maximum_relative_drift_m') != .005 or
                self.payload_transfer.get('maximum_relative_rotation_rad') != .03 or
                self.payload_transfer.get('physical_attachment') is not False or
                self.payload_transfer.get('actual_contact_verified') is not True or
                self.target_path != self.configured_target_path or
                len(self.raw_payload_spheres[self.target_key]) != self.raw_payload_coverage['total_spheres']):
            raise ValueError('Carried manipulation requires actual unsupported lift and settled postlift success')
        task.result() # a completed failed postlift operation cannot authorize the transition
        reference = self.payload_transfer['reference']
        reference_sha = _json_sha(reference)
        candidate = payload_motion_cover(self.raw_payload_spheres[self.target_key], reference,
                                         CARRIED_FLIGHT_DRIFT_M, CARRIED_FLIGHT_ROTATION_RAD)
        if _json_sha(reference) != reference_sha:
            raise ValueError('Original frozen payload reference changed while building carried cover')
        transfer = dict(self.payload_transfer)
        transfer['maximum_relative_drift_m'] = CARRIED_FLIGHT_DRIFT_M
        transfer['maximum_relative_rotation_rad'] = CARRIED_FLIGHT_ROTATION_RAD
        transfer['motion_stage'] = 'carried_manipulation'
        # All geometry is rebuilt at the existing immutable reference before
        # carry selection freezes its request. No recapture or history reset.
        self.payload_spheres = candidate
        self.payload_transfer = transfer
        self.monitor.maximum_relative_drift_m = CARRIED_FLIGHT_DRIFT_M
        self.monitor.maximum_relative_rotation_rad = CARRIED_FLIGHT_ROTATION_RAD
        self._event('carried_manipulation_motion_limits',
                    maximum_relative_drift_m=CARRIED_FLIGHT_DRIFT_M,
                    maximum_relative_rotation_rad=CARRIED_FLIGHT_ROTATION_RAD,
                    frozen_reference_sha256=reference_sha,
                    payload_sphere_count=len(candidate),
                    native_geometry_sha256=self.raw_payload_coverage['native_geometry_sha256'])

    def _activate_carried_flight_limits(self):
        from x500_carry_envelope import (flight_payload_cover, CARRIED_FLIGHT_DRIFT_M,
                                         CARRIED_FLIGHT_ROTATION_RAD)
        if (self.phase != 'complete' or self.evidence.get('grip_retained') is not True or
                self.evidence.get('lift_milestone_verified') is not True or
                not self.monitor._payload_reference_frozen or
                len(self.raw_payload_spheres[self.target_key]) != self.raw_payload_coverage['total_spheres']):
            raise ValueError('Carried flight allowances require verified complete pickup and original geometry')
        candidate = flight_payload_cover(self.raw_payload_spheres[self.target_key], self.payload_transfer['reference'])
        if self.controller._carry_envelope is None:
            raise ValueError('Original complete flight envelope is unavailable')
        position = self.controller._read_state()[0]
        envelope = self.controller._carry_envelope.radius(position, candidate, relative_slip_m=0.0)
        if envelope['required_collision_radius_m'] > self.controller._collision_radius:
            raise ValueError('Expanded carried payload does not fit the EGO collision radius')
        # No recapture or history reset: this is the same frozen reference with
        # a larger permitted motion domain and its matching full-shape cover.
        self.flight_payload_spheres = candidate
        self.monitor.maximum_relative_drift_m = CARRIED_FLIGHT_DRIFT_M
        self.monitor.maximum_relative_rotation_rad = CARRIED_FLIGHT_ROTATION_RAD
        self._event('carried_flight_motion_limits',
                    maximum_relative_drift_m=CARRIED_FLIGHT_DRIFT_M,
                    maximum_relative_rotation_rad=CARRIED_FLIGHT_ROTATION_RAD,
                    payload_sphere_count=len(candidate), envelope=envelope)

    def step(self, dt):
        if self.assisted is not None:
            return self.assisted.step(dt)
        if self.phase == 'idle':
            return
        self.elapsed += dt
        self.phase_elapsed += dt
        try:
            if self.error:
                raise RuntimeError(self.error)
            self.evidence = self.monitor.on_step(dt)
            if self.evidence.get('error'):
                raise RuntimeError(self.evidence['error'])
            if not self.evidence.get('ready'):
                raise RuntimeError(self.evidence.get('not_ready_reason', 'Physical target is not ready'))
            if not self.evidence.get('robot_collision_valid'):
                raise RuntimeError(self.evidence.get('robot_collision_not_ready_reason', 'Physical robot collision audit failed'))
            wall_now = time.monotonic()
            check_pickup_deadlines(self.phase, self.phase_elapsed,
                                   wall_now - self.phase_started_monotonic,
                                   wall_now - self.pickup_started_monotonic)
            position, quaternion, velocity, angular_velocity = self.controller._read_state()
            if (not all(np.isfinite(value).all() for value in (position, quaternion, velocity, angular_velocity)) or
                    abs(np.linalg.norm(quaternion) - 1.0) > 1e-3):
                raise RuntimeError('Actual base state is invalid')
            if self.phase in ('contact_approach', 'close_fingers', 'payload_model', 'support_departure_audit', 'support_departure'):
                self._record_closing_state(position, quaternion, velocity, angular_velocity)
            if self.phase == 'payload_model':
                capture_guard = getattr(self, '_support_capture_guard', None)
                if capture_guard is not None:
                    capture_guard()
            if self.hold_position is not None:
                if np.linalg.norm(position - self.hold_position) > .02:
                    raise RuntimeError('Physical base left the frozen arm-planning frame')
                if self.phase in ('contact_approach_audit', 'contact_approach', 'carry_selection', 'arm_planning', 'arm_execution', 'close_fingers', 'payload_model',
                                  'verify_lift', 'support_departure_audit', 'support_departure'):
                    angle = 2 * math.acos(float(np.clip(abs(np.dot(quaternion, self.frozen_base_quaternion)), 0, 1)))
                    if self.phase == 'support_departure':
                        from x500_departure_orientation import nearest_geodesic_rotation
                        domain = self.departure_orientation_domain
                        distance = nearest_geodesic_rotation([quaternion[3], *quaternion[:3]],
                            domain['initial_quaternion_wxyz'], domain['final_quaternion_wxyz'])
                        angle = distance['distance_rad']
                        self._check_departure_raw_support_planes()
                    expected_base = (self.hold_position if self.phase in ('support_departure', 'contact_approach')
                                     else self.frozen_base_position)
                    # Opening/arm motion uses the frozen CuRobo scene. Once the
                    # jaw closes, moving-contact geometry is monitored by PhysX;
                    # the old open-jaw model is no longer that phase's certificate.
                    contact_phase = self.phase in ('close_fingers', 'payload_model')
                    rotation_limit = (.05 if self.closing_diagnostic is not None and
                                      self.phase == 'close_fingers' else
                                      .03 if contact_phase and self.closing_diagnostic is None else .01)
                    if contact_phase and self.closing_diagnostic is None:
                        actual_rotation = quaternion_rotation_xyzw(quaternion)
                        frozen_rotation = quaternion_rotation_xyzw(self.frozen_base_quaternion)
                        yaw_delta = (math.atan2(actual_rotation[1, 0], actual_rotation[0, 0]) -
                                     math.atan2(frozen_rotation[1, 0], frozen_rotation[0, 0]))
                        yaw_error = abs(math.atan2(math.sin(yaw_delta), math.cos(yaw_delta)))
                        if yaw_error > .01:
                            raise RuntimeError('Actual contact-control heading exceeded its bounded reference')
                    if (self.closing_diagnostic is not None and self.phase == 'close_fingers' and
                            angle > .01 and not getattr(self, '_diagnostic_original_gate_crossed', False)):
                        self._diagnostic_original_gate_crossed = True
                        self._event('diagnostic_original_pose_gate_crossed',
                                    base_rotation_rad=angle,
                                    base_translation_m=float(np.linalg.norm(position - expected_base)),
                                    contact_evidence=self.evidence)
                    position_error = float(np.linalg.norm(position - expected_base))
                    if position_error > .005 or angle > rotation_limit:
                        self._event('base_pose_tolerance_exceeded',
                                    physics_step=self.evidence['physics_step'],
                                    position_world_m=position.tolist(),
                                    quaternion_xyzw=quaternion.tolist(),
                                    expected_position_world_m=expected_base.tolist(),
                                    frozen_quaternion_xyzw=self.frozen_base_quaternion.tolist(),
                                    position_error_m=position_error,
                                    rotation_error_rad=angle,
                                    position_limit_m=.005,
                                    rotation_limit_rad=rotation_limit)
                        raise RuntimeError('Actual base pose exceeded the frozen CuRobo world-frame tolerance')
            if self.phase in ('support_departure_audit', 'support_departure'):
                actual_q = np.asarray([self.controller._dc.get_dof_position(
                    self.controller._gripper_dofs[name]) for name in ARM_JOINT_NAMES])
                if not np.isfinite(actual_q).all() or np.max(np.abs(actual_q - self.departure_q)) > .02:
                    raise RuntimeError('Actual arm left the complete support-departure joint budget')
                for name, reference in self.departure_locks.items():
                    dof = self.controller._dc.find_articulation_dof(self.controller._articulation, name)
                    actual = float(self.controller._dc.get_dof_position(dof))
                    if not math.isfinite(actual) or abs(actual - reference) > .02:
                        raise RuntimeError('Actual locked joint left the support-departure budget: ' + name)
            if self.phase in ('contact_approach_audit', 'contact_approach'):
                for name, reference in {**dict(zip(ARM_JOINT_NAMES, self.contact_approach_q)),
                                        **self.contact_approach_locks}.items():
                    dof = self.controller._dc.find_articulation_dof(self.controller._articulation, name)
                    actual = float(self.controller._dc.get_dof_position(dof))
                    if not math.isfinite(actual) or abs(actual-reference) > .02:
                        raise RuntimeError('Actual joint left its contact-approach certificate: ' + name)
            if self.phase in ('contact_approach_audit', 'contact_approach', 'carry_selection', 'arm_planning', 'arm_execution'):
                actual_gripper = float(self.controller._dc.get_dof_position(
                    self.controller._gripper_dofs[GRIPPER_JOINT_NAME]))
                if not math.isfinite(actual_gripper) or abs(actual_gripper - self.locked_gripper_position) > .02:
                    raise RuntimeError('Actual moving jaw left its native planning joint lock')
                if not self.carry_plan:
                    current_target = self.evidence.get('target')
                    if current_target is None:
                        raise RuntimeError('Actual target body was lost during arm planning/execution')
                    displacement = np.linalg.norm(np.asarray(current_target['position_world_m']) -
                                                  self.frozen_target['position_world_m'])
                    angle = 2 * math.acos(float(np.clip(abs(np.dot(
                        current_target['quaternion_xyzw'], self.frozen_target['quaternion_xyzw'])), 0, 1)))
                    if displacement > self.target_translation_budget_m or angle > self.target_rotation_budget_rad:
                        raise RuntimeError('Actual target moved beyond its native planning pose budget')
            if self.phase == 'prepare' and self.collision_model is not None:
                self._ego(self.standard_position, self.standard_yaw, 'standard_stable')
            elif self.phase == 'ego_publication':
                if self._response() is not None:
                    self._phase('ego_arrival')
            elif self.phase == 'ego_arrival':
                if self._stable(position, quaternion, velocity, angular_velocity, dt):
                    self._phase(self.after_goal)
            elif self.phase == 'standard_stable':
                self._begin_grasp_placement()
            elif self.phase == 'grasp_placement':
                if self._placement_task.done():
                    self._accept_grasp_placement()
            elif self.phase == 'carry_selection':
                if self._carry_selection_task.done():
                    self._accept_carry_selection()
            elif self.phase == 'open_fingers':
                error = abs(float(self.controller._dc.get_dof_position(
                    self.controller._gripper_dofs[GRIPPER_JOINT_NAME])) - self.placement['gripper_open_rad'])
                self.stable_elapsed = self.stable_elapsed + dt if error <= .02 else 0.0
                if self.stable_elapsed >= .5:
                    self._ego(self.placement['open_base_position_world_m'], self.standard_yaw, 'approach_stable')
            elif self.phase == 'approach_stable':
                # Candidate selection supplies an original five-joint goal.
                # The complete native collision planner certifies the route
                # from the actual start; no arbitrary six-DOF via-pose is needed.
                self._plan([{'name': 'grasp', 'kind': 'cspace',
                             'goal_q': list(self.grasp_q)}])
            elif self.phase == 'arm_planning':
                if self._response() is not None:
                    self._accept_plan()
            elif self.phase == 'arm_execution':
                self._execute_arm(dt)
            elif self.phase == 'contact_approach_audit':
                if self._response() is not None:
                    self._accept_contact_approach()
            elif self.phase == 'contact_approach':
                self._execute_contact_approach(dt, position, quaternion, velocity, angular_velocity)
            elif self.phase == 'close_fingers':
                target, target_velocity = self.closing_reference.sample(self.phase_elapsed)
                hold_contact = (self.evidence['contact_verified'] if self.closing_diagnostic is None
                                else self.closing_diagnostic['stop_on_bilateral'] and
                                     self.evidence['bilateral_contact'])
                if hold_contact and self.closing_contact_reference is None:
                    # A transient first touch is not stable force closure.
                    # Follow the bounded reference until the original sustained
                    # bilateral gate passes, then retain the last applied target.
                    self.closing_contact_reference = float(
                        self.controller._gripper_position_targets[GRIPPER_JOINT_NAME])
                    self._event('diagnostic_contact_position_hold' if self.closing_diagnostic is not None
                                else 'contact_position_hold',
                                position_reference_rad=self.closing_contact_reference,
                                contact_evidence=self.evidence)
                if self.closing_contact_reference is not None:
                    target, target_velocity = self.closing_contact_reference, 0.0
                self.controller._gripper_position_targets[GRIPPER_JOINT_NAME] = target
                self.joint_velocity_targets[GRIPPER_JOINT_NAME] = target_velocity
                if self.closing_diagnostic is not None:
                    if self.phase_elapsed >= self.closing_reference.duration and self.evidence['contact_verified']:
                        self._event('diagnostic_bilateral_closure', contact_evidence=self.evidence)
                        raise RuntimeError('Closure diagnostic reached bilateral contact; pickup acceptance withheld')
                elif self.closing_contact_reference is not None and self.evidence['contact_verified']:
                    self._configure_support_elbow_drive()
                    self._payload_task = asyncio.ensure_future(self._prepare_payload())
                    self._phase('payload_model')
                if self.phase == 'close_fingers' and self.phase_elapsed > 10:
                    raise TimeoutError('Original finger surfaces did not establish bilateral contact')
            elif self.phase == 'payload_model':
                if self._payload_task.done() and not self.error:
                    if self.evidence['physics_step'] <= self._support_elbow_drive_step:
                        raise RuntimeError('Payload freeze requires a real physics step after the elbow gain update')
                    if not self.evidence['contact_verified']:
                        raise RuntimeError('Verified bilateral grip was lost after the elbow gain update')
                    self._freeze_payload_model()
                    self._plan([], carrying=True, support_departure=True)
            elif self.phase == 'support_departure_audit':
                if self._response() is not None:
                    self._accept_support_departure()
            elif self.phase == 'support_departure':
                self._execute_support_departure(dt, position, quaternion, velocity, angular_velocity)
            elif self.phase == 'verify_lift':
                if self._carry_physics_task is None:
                    from x500_carry_physics import restore_carried_physics
                    self._carry_physics_task = asyncio.ensure_future(restore_carried_physics(self))
                    self.stable_elapsed = 0.0
                elif not self._carry_physics_task.done():
                    self.stable_elapsed = 0.0
                else:
                    self._carry_physics_task.result()
                    endpoint = np.asarray(self.trajectories[-1]['position'][-1])
                    actual = np.asarray([self.controller._dc.get_dof_position(
                        self.controller._gripper_dofs[name]) for name in ARM_JOINT_NAMES])
                    speeds = np.asarray([self.controller._dc.get_dof_velocity(
                        self.controller._gripper_dofs[name]) for name in ARM_JOINT_NAMES])
                    if not np.isfinite(actual).all() or not np.isfinite(speeds).all():
                        raise RuntimeError('Carried native endpoint state is nonfinite')
                    settled = (self.evidence.get('grip_retained') is True
                               and self.evidence.get('lift_milestone_verified') is True
                               and np.max(np.abs(actual-endpoint)) <= .02
                               and np.max(np.abs(speeds)) < .03
                               and np.linalg.norm(velocity) <= .03
                               and np.linalg.norm(angular_velocity) <= .03)
                    self.stable_elapsed = self.stable_elapsed + dt if settled else 0.0
                    self._event('carry_native_endpoint_state', physics_step=self.evidence['physics_step'],
                                actual_dt_s=dt, position_rad=actual.tolist(), velocity_rad_s=speeds.tolist(),
                                endpoint_rad=endpoint.tolist(), base_velocity_world_m_s=velocity.tolist(),
                                base_angular_velocity_rad_s=angular_velocity.tolist(),
                                holding_verified=self.evidence['holding_verified'],
                                grip_retained=self.evidence['grip_retained'],
                                lift_milestone_verified=self.evidence['lift_milestone_verified'],
                                settled=bool(settled), stable_elapsed_s=self.stable_elapsed)
                    if self.stable_elapsed >= 1.0:
                        self._ego(self.standard_position, self.standard_yaw, 'complete')
                if self.phase == 'verify_lift' and self.phase_elapsed > 10:
                    raise TimeoutError('Actual contact/lift/hold did not pass')
            elif self.phase in ('complete', 'carrying'):
                if (self.evidence.get('grip_retained') is not True or
                        self.evidence.get('lift_milestone_verified') is not True):
                    raise RuntimeError('Actual carrying grip or verified lift history was lost')
                if self.phase == 'complete':
                    self._activate_carried_flight_limits()
                    self.controller._write_scene_object_command_state(
                        self.command_id, 'success', message='Original target physically held; EGO returned to standard goal',
                        extra={'robot_kind': 'x500_so100', 'executed': True,
                               'contact_verified': self.evidence['contact_verified'],
                               'lift_verified': self.evidence['lift_verified'],
                               'holding_verified': self.evidence['holding_verified'],
                               'lift_milestone_verified': self.evidence['lift_milestone_verified'],
                               'grip_retained': self.evidence['grip_retained'], 'physical_control_valid': True,
                               'contact_evidence': self.evidence})
                    self._phase('carrying')
        except Exception as error:
            self.fail(str(error))

    def fail(self, error):
        if self.phase == 'failed':
            return
        self.error = str(error)
        self.joint_velocity_targets[GRIPPER_JOINT_NAME] = 0.0
        self.controller._physical_control_error = self.error
        self._event('failure', error=self.error, contact_evidence=self.evidence)
        self.controller._write_scene_object_command_state(self.command_id, 'error', error=self.error,
                                                         extra={'executed': True, 'robot_kind': 'x500_so100',
                                                                'physical_control_valid': False})
        self._phase('failed')

    def close(self):
        if self.assisted is not None:
            self.assisted.attachment.close(preserve_pose=True)
        if self._placement_task is not None:
            self._placement_task.cancel()
        if self._carry_physics_task is not None:
            self._carry_physics_task.cancel()
        if self._carry_selection_task is not None:
            self._carry_selection_task.cancel()
        self._prepare_task.cancel()
        if hasattr(self, '_payload_task'):
            self._payload_task.cancel()
        if self._postlift_solver_task is not None:
            self._postlift_solver_task.cancel()
        if self.monitor is not None:
            self.monitor.close()
