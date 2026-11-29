"""Read-only PhysX evidence for contact with the two original SO100 fingers.

Root initialization must enable a dynamic, gravity-driven target, original
colliders, and target PhysxContactReportAPI with threshold zero. Call on_step(dt)
once per actual physics step, before that step's contact reports.
physics_time_s is monitor-local accumulated actual dt, not an absolute ROS clock.
Every original robot body also needs PhysxContactReportAPI threshold zero for
robot_collision_valid; positive-separation contact offsets do not imply collision. The optional
gripper_world_transform is a measured Gf-style row-vector world matrix; absent
it, the original fixed-jaw rigid-body frame is read from dynamicControl.
freeze_payload_reference() returns one fresh native target/jaw pose pair after
payload cooking; it preserves the original lift COM and all contact/error history.
No pose, drive, schema, material, or physics-property writes occur here.
"""
import json
from collections import deque
import copy
import math
import os
import threading
import time

import numpy as np


def vector(value, size, label):
    # Native carb vectors expose indexed scalars. NumPy's generic object
    # conversion repeatedly probes the binding and is much slower; indexed
    # conversion preserves every component and the original shape/finite gates.
    try:
        if isinstance(value, np.ndarray):
            result = np.asarray(value, dtype=np.float64)
        else:
            if len(value) != size:
                raise ValueError('invalid ' + label)
            result = np.asarray([value[index] for index in range(size)], dtype=np.float64)
    except (TypeError, IndexError, KeyError) as error:
        raise ValueError('invalid ' + label) from error
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError('invalid ' + label)
    return result


def rotation_xyzw(value):
    q = vector(value, 4, 'rigid body quaternion')
    if abs(float(np.linalg.norm(q)) - 1.0) > 1e-3:
        raise ValueError('rigid body quaternion is not unit length')
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def contact_measures(contacts, dt):
    if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0:
        raise ValueError('contact report has no actual physics dt')
    normal_impulse, impulse_magnitudes, penetrating_impulse = 0.0, 0.0, 0.0
    copied = []
    for contact in contacts:
        impulse = vector(contact.impulse, 3, 'contact impulse')
        normal = vector(contact.normal, 3, 'contact normal')
        point = vector(contact.position, 3, 'contact position')
        separation = float(contact.separation)
        if abs(float(np.linalg.norm(normal)) - 1) > 1e-3 or not math.isfinite(separation):
            raise ValueError('invalid contact normal or separation')
        projected_impulse = abs(float(np.dot(impulse, normal)))
        normal_impulse += projected_impulse
        if separation < 0:
            penetrating_impulse += projected_impulse
        impulse_magnitudes += float(np.linalg.norm(impulse))
        copied.append({'impulse_ns': impulse.tolist(), 'normal': normal.tolist(),
                       'point_world_m': point.tolist(), 'separation_m': separation})
    return {'normal_impulse_ns': normal_impulse, 'normal_force_n': normal_impulse / dt,
            'penetrating_normal_force_n': penetrating_impulse / dt,
            'sum_impulse_magnitudes_ns': impulse_magnitudes,
            'sum_force_magnitudes_n': impulse_magnitudes / dt, 'contacts': copied}


def friction_measures(anchors):
    # PhysX combines both signed tangential impulses into each actor0 anchor
    # vector. These are separate from the normal contact-point impulses.
    return [{'impulse_ns': vector(anchor.impulse, 3, 'friction anchor impulse').tolist(),
             'point_world_m': vector(anchor.position, 3, 'friction anchor position').tolist()}
            for anchor in anchors]


def report_slice(values, offset, count, label):
    if (isinstance(offset, bool) or not isinstance(offset, int)
            or isinstance(count, bool) or not isinstance(count, int)
            or offset < 0 or count < 0 or offset + count > len(values)):
        raise ValueError('invalid native ' + label + ' report span')
    return values[offset:offset + count]


class X500ContactMonitor:
    def __init__(self, stage, dc, target_path, robot_path, *,
                 minimum_normal_force_n=.05, bilateral_hold_s=.3,
                 minimum_lift_m=.01, maximum_relative_drift_m=.01,
                 freshness_steps=3, collision_normal_force_n=.05, maximum_relative_rotation_rad=.03, event_log_path=None):
        from omni.isaac.dynamic_control import _dynamic_control
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools

        self.stage, self.dc = stage, dc
        self.target_path, self.robot_path = str(target_path).rstrip('/'), str(robot_path).rstrip('/')
        self.Usd, self.UsdGeom, self.UsdPhysics = Usd, UsdGeom, UsdPhysics
        self.PhysxSchema, self.PhysicsSchemaTools = PhysxSchema, PhysicsSchemaTools
        self.contact_types = ContactEventType
        self.invalid_handle = _dynamic_control.INVALID_HANDLE
        for value, maximum, label in ((minimum_normal_force_n, 1000., 'normal force'),
                                      (collision_normal_force_n, 1000., 'collision normal force'),
                                      (bilateral_hold_s, 10., 'bilateral hold window'),
                                      (minimum_lift_m, 1., 'lift threshold'),
                                      (maximum_relative_drift_m, .1, 'relative drift limit'),
                                      (maximum_relative_rotation_rad, .3, 'relative rotation limit')):
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= maximum:
                raise ValueError('invalid ' + label)
        if isinstance(freshness_steps, bool) or not isinstance(freshness_steps, int) or not 1 <= freshness_steps <= 10:
            raise ValueError('freshness_steps must be an integer in [1,10]')
        self.minimum_normal_force_n = float(minimum_normal_force_n)
        self.collision_normal_force_n = float(collision_normal_force_n)
        self.relax_target_penetration = str(
            os.environ.get('X500_GRASP_RELAX_COLLISION', '0')).strip().lower() in {'1', 'true', 'yes', 'on'}
        self.bilateral_hold_s = float(bilateral_hold_s)
        self.minimum_lift_m = float(minimum_lift_m)
        self.maximum_relative_drift_m = float(maximum_relative_drift_m)
        self.maximum_relative_rotation_rad = float(maximum_relative_rotation_rad)
        self.freshness_steps = freshness_steps
        self.jaw_paths = {'fixed': self.robot_path + '/base_link/so100_gripper',
                          'moving': self.robot_path + '/base_link/so100_jaw'}
        self.finger_colliders = {key: set() for key in self.jaw_paths}
        self._lock = threading.Lock()
        self._pairs = {}
        self._robot_pairs = {}
        self._robot_collision_failures = []
        self._relaxed_robot_collisions = []
        self._robot_body_paths = None
        self._filtered_adjacent_pairs = self._original_filtered_adjacent_pairs()
        for side in self.finger_colliders:
            self.finger_colliders[side] = self._finger_surface_paths(side)
        self._dt = None
        self._actual_dt_history = deque(maxlen=freshness_steps)
        self._step = 0
        self._elapsed = 0.0
        self._hold = 0.0
        self._initial_com = self._capture_relative = None
        self._capture_relative_rotation = None
        self._payload_reference_frozen = False
        self._release_support_colliders = None
        self._ever_verified_lift = False
        self._error = None
        self._closed = False
        self._log_fd = None
        if event_log_path is not None:
            self._log_fd = os.open(os.fspath(event_log_path), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            self._subscription = get_physx_simulation_interface().subscribe_full_contact_report_events(self._on_contacts)
        except Exception:
            if self._log_fd is not None:
                os.close(self._log_fd)
                self._log_fd = None
            raise

    def _log(self, payload):
        if self._log_fd is not None:
            payload = {'wall_time': time.time(), 'target_path': self.target_path, **payload}
            os.write(self._log_fd, (json.dumps(payload, allow_nan=False) + '\n').encode())

    def _on_contacts(self, headers, data, friction_anchors):
        try:
            with self._lock:
                if self._closed:
                    return
                for header in headers:
                    actors = [str(self.PhysicsSchemaTools.intToSdfPath(value)) for value in (header.actor0, header.actor1)]
                    has_target = self.target_path in actors
                    has_robot = any(path == self.robot_path or path.startswith(self.robot_path + '/') for path in actors)
                    if not has_target and not has_robot:
                        continue
                    colliders = [str(self.PhysicsSchemaTools.intToSdfPath(value)) for value in (header.collider0, header.collider1)]
                    target_index = actors.index(self.target_path) if has_target else None
                    if has_target:
                        if not colliders[target_index].startswith(self.target_path + '/') and colliders[target_index] != self.target_path:
                            raise ValueError('target contact collider lies outside original target')
                        key = (colliders[target_index], colliders[1-target_index], actors[1-target_index])
                    robot_key = tuple(sorted(zip(actors, colliders)))
                    if header.type == self.contact_types.CONTACT_LOST:
                        if has_target:
                            self._pairs.pop(key, None)
                        self._robot_pairs.pop(robot_key, None)
                        self._log({'event': 'contact_lost', 'physics_step': self._step,
                                   'actors': actors, 'colliders': colliders})
                        continue
                    if header.type not in (self.contact_types.CONTACT_FOUND, self.contact_types.CONTACT_PERSIST):
                        raise ValueError('unexpected native contact event type')
                    if self._dt is None:
                        # There is no legitimate impulse-to-force denominator yet.
                        continue
                    contacts = report_slice(data, header.contact_data_offset, header.num_contact_data, 'normal contact')
                    measured = contact_measures(contacts, self._dt)
                    anchors = report_slice(friction_anchors, header.friction_anchors_offset,
                                           header.num_friction_anchors_data, 'friction anchor')
                    report = {'event': 'contact_report', 'physics_step': self._step,
                              'physics_time_s': self._elapsed, 'physics_dt_s': self._dt,
                              'native_event_type': str(header.type),
                              'actors': actors, 'colliders': colliders,
                              **measured, 'friction_anchors': friction_measures(anchors),
                              'includes_friction_impulses': True}
                    # One native header may contain multiple PhysX patches.
                    # Preserve its source spans and its half-open ranges in the
                    # aggregate arrays without duplicating contacts or anchors.
                    report['native_header_groups'] = [{
                        'contact_data_offset': header.contact_data_offset,
                        'num_contact_data': header.num_contact_data,
                        'friction_anchors_offset': header.friction_anchors_offset,
                        'num_friction_anchors_data': header.num_friction_anchors_data,
                        'contact_range': [0, len(report['contacts'])],
                        'friction_anchor_range': [0, len(report['friction_anchors'])],
                        'actors': list(actors), 'colliders': list(colliders),
                        'native_event_type': str(header.type)}]
                    if has_target:
                        report.update(other_actor=actors[1-target_index], other_collider=colliders[1-target_index])
                        # PhysX normals point from shape 1 toward shape 0.
                        # Preserve the raw normal and record the direction into
                        # the payload independently of the reported pair order.
                        for contact in report['contacts']:
                            normal = np.asarray(contact['normal'])
                            contact['normal_world_toward_payload'] = (
                                normal if target_index == 0 else -normal).tolist()
                    self._log(report)
                    def merge(previous):
                        # The packet's nested contact/anchor values are complete
                        # before publication and never mutated afterwards. Each
                        # cache gets separate metadata; on_step still deep-copies
                        # its complete public evidence under the lock.
                        combined = report.copy()
                        groups = copy.deepcopy(report['native_header_groups'])
                        if previous is not None and previous['physics_step'] == self._step:
                            # Several convex hulls may report the same USD pair.
                            for field in ('normal_impulse_ns', 'normal_force_n', 'penetrating_normal_force_n',
                                          'sum_impulse_magnitudes_ns', 'sum_force_magnitudes_n'):
                                combined[field] += previous[field]
                            combined['contacts'] = previous['contacts'] + combined['contacts']
                            combined['friction_anchors'] = previous['friction_anchors'] + combined['friction_anchors']
                            for group in groups:
                                group['contact_range'] = [index + len(previous['contacts'])
                                                          for index in group['contact_range']]
                                group['friction_anchor_range'] = [index + len(previous['friction_anchors'])
                                                                  for index in group['friction_anchor_range']]
                            groups = copy.deepcopy(previous['native_header_groups']) + groups
                        combined['native_header_groups'] = groups
                        return combined
                    if has_target:
                        self._pairs[key] = merge(self._pairs.get(key))
                    if has_robot:
                        collision_report = merge(self._robot_pairs.get(robot_key))
                        reason = self._robot_collision_reason(actors, colliders)
                        collision_report['collision_exemption'] = reason
                        self._robot_pairs[robot_key] = collision_report
                        if (reason is None and collision_report['penetrating_normal_force_n'] > self.collision_normal_force_n):
                            robot_actors = [actor for actor in actors
                                            if str(actor).startswith(self.robot_path + '/')]
                            arm_world_contact = (
                                self.target_path not in actors and
                                any('/base_link/so100_' in str(actor) for actor in robot_actors))
                            if self.relax_target_penetration and self.target_path in actors:
                                collision_report['relaxed_target_penetration'] = True
                                if len(self._relaxed_robot_collisions) < 32:
                                    self._relaxed_robot_collisions.append(copy.deepcopy(collision_report))
                            elif self.relax_target_penetration and arm_world_contact:
                                collision_report['relaxed_arm_world_penetration'] = True
                                if len(self._relaxed_robot_collisions) < 32:
                                    self._relaxed_robot_collisions.append(copy.deepcopy(collision_report))
                            else:
                                failure = copy.deepcopy(collision_report)
                                if len(self._robot_collision_failures) < 32:
                                    self._robot_collision_failures.append(failure)
                                self._error = 'robot penetrating contact outside original filtered joint pairs and intentional finger target contact'
        except Exception as error:
            with self._lock:
                self._error = 'contact report invalid: ' + str(error)

    def _original_filtered_adjacent_pairs(self):
        # Only authored original joints with PhysX collision filtering qualify.
        # Mere path proximity, same parent, and arbitrary robot links never do.
        root = self.stage.GetPrimAtPath(self.robot_path)
        if not root.IsValid():
            return set()
        pairs = set()
        for prim in self.Usd.PrimRange(root):
            if not prim.IsA(self.UsdPhysics.Joint):
                continue
            joint = self.UsdPhysics.Joint(prim)
            if joint.GetCollisionEnabledAttr().Get() is not False:
                continue
            first, second = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if len(first) == len(second) == 1:
                paths = (str(first[0]), str(second[0]))
                if all(path.startswith(self.robot_path + '/') for path in paths):
                    pairs.add(tuple(sorted(paths)))
        return pairs

    def _robot_collision_reason(self, actors, colliders):
        if tuple(sorted(actors)) in self._filtered_adjacent_pairs:
            return 'original_collision_filtered_joint_adjacent'
        if self.target_path in actors:
            other = 1 - actors.index(self.target_path)
            for side, jaw in self.jaw_paths.items():
                if actors[other] == jaw and colliders[other] in self.finger_colliders[side]:
                    return 'intentional_original_target_finger_surface'
        return None

    def _robot_reporting_ready(self):
        if self._robot_body_paths is None:
            root = self.stage.GetPrimAtPath(self.robot_path)
            self._robot_body_paths = [str(prim.GetPath()) for prim in self.Usd.PrimRange(root)
                                      if prim.HasAPI(self.UsdPhysics.RigidBodyAPI) and
                                      self.UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is True
                                      ] if root.IsValid() else []
        if not self._robot_body_paths:
            return 'original robot has no native rigid bodies'
        for path in self._robot_body_paths:
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.HasAPI(self.PhysxSchema.PhysxContactReportAPI):
                return 'native robot contact reporting missing: ' + path
            if self.PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr().Get() != 0:
                return 'native robot contact-report threshold must be zero: ' + path
        return None

    def _native_ready(self):
        target = self.stage.GetPrimAtPath(self.target_path)
        if not target.IsValid() or not target.HasAPI(self.UsdPhysics.RigidBodyAPI):
            return 'original target has no native rigid body'
        rigid = self.UsdPhysics.RigidBodyAPI(target)
        if rigid.GetRigidBodyEnabledAttr().Get() is not True or rigid.GetKinematicEnabledAttr().Get() is not False:
            return 'target must be enabled and dynamic'
        if not target.HasAPI(self.PhysxSchema.PhysxRigidBodyAPI):
            return 'target PhysxRigidBodyAPI is missing'
        if self.PhysxSchema.PhysxRigidBodyAPI(target).GetDisableGravityAttr().Get() is not False:
            return 'target gravity is not enabled'
        if not target.HasAPI(self.PhysxSchema.PhysxContactReportAPI):
            return 'target native contact reporting is not enabled'
        if self.PhysxSchema.PhysxContactReportAPI(target).GetThresholdAttr().Get() != 0:
            return 'target contact-report threshold must be zero'
        for side, jaw_path in self.jaw_paths.items():
            jaw = self.stage.GetPrimAtPath(jaw_path)
            if not jaw.IsValid() or not jaw.HasAPI(self.UsdPhysics.RigidBodyAPI):
                return 'original ' + side + ' jaw rigid body is missing'
            candidates = self.finger_colliders[side] or self._finger_surface_paths(side)
            if not candidates:
                return 'original ' + side + ' finger surface collider is not enabled'
            if any(not self.stage.GetPrimAtPath(path).IsValid()
                   or self.UsdPhysics.CollisionAPI(self.stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get() is not True
                   for path in candidates):
                return 'original ' + side + ' finger surface collider changed'
            self.finger_colliders[side] = candidates
        handle = self.dc.get_rigid_body(self.target_path)
        jaw_handle = self.dc.get_rigid_body(self.jaw_paths['fixed'])
        if handle == self.invalid_handle or jaw_handle == self.invalid_handle:
            return 'native target or fixed-jaw body handle is not initialized'
        return handle, jaw_handle

    def _finger_surface_paths(self, side):
        jaw = self.stage.GetPrimAtPath(self.jaw_paths[side])
        if not jaw.IsValid():
            return set()
        surface = 'Fixed_Jaw' if side == 'fixed' else 'Moving_Jaw'
        return {str(prim.GetPath()) for prim in self.Usd.PrimRange(jaw)
                if prim.IsA(self.UsdGeom.Mesh) and '/visuals/' + surface + '/' in str(prim.GetPath())
                and prim.HasAPI(self.UsdPhysics.CollisionAPI)
                and self.UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is True}

    def _body_state(self, handle):
        pose = self.dc.get_rigid_body_pose(handle)
        position = vector(pose.p, 3, 'target body position')
        quat = vector(pose.r, 4, 'target body quaternion')
        rotation = rotation_xyzw(quat)
        properties = self.dc.get_rigid_body_properties(handle)
        mass = float(properties.mass)
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError('actual target mass must be finite and positive')
        com_local = vector(properties.cMassLocalPose, 3, 'actual target center of mass')
        return {'position_world_m': position.tolist(), 'quaternion_xyzw': quat.tolist(),
                'com_world_m': (position + rotation @ com_local).tolist(),
                'com_body_m': com_local.tolist(), 'mass_kg': mass,
                'linear_velocity_world_m_s': vector(self.dc.get_rigid_body_linear_velocity(handle), 3, 'target velocity').tolist(),
                'angular_velocity_world_rad_s': vector(self.dc.get_rigid_body_angular_velocity(handle), 3, 'target angular velocity').tolist()}

    def _report_is_fresh(self, report):
        # A rate change preserves contact history. Its age is the elapsed
        # duration of the actual last N steps, not N times an old header dt.
        steps = self._step - report['physics_step']
        age = self._elapsed - report['physics_time_s']
        return (0 <= steps <= self.freshness_steps and 0 <= age
                <= math.fsum(self._actual_dt_history) + 1e-12)

    def on_step(self, dt, gripper_world_transform=None, *, robot_only=False):
        """Return evidence, not a grasp action. Every window uses actual dt.

        ready/native_valid distinguish initialization from physical evidence;
        contact_verified requires sustained bilateral original-finger forces.
        holding_verified additionally requires measured lift, bounded relative
        COM drift, and no other target support. grip_retained requires the same
        current contact/relative-pose evidence after the configured lift milestone
        has been reached, without requiring the current world height to remain
        above that milestone. lift_milestone_verified records that the complete
        holding qualification was reached at least once; later failures do not
        erase that history or authorize current grip retention.
        Failures after payload-reference
        freezing or verified lift latch.
        robot_only audits the aircraft from mission start without establishing
        a premature target lift baseline during initial gravity settling.
        """
        if not isinstance(robot_only, bool):
            raise ValueError('robot_only must be a boolean')
        if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0:
            raise ValueError('on_step requires the actual positive physics dt')
        with self._lock:
            if self._closed:
                raise RuntimeError('contact monitor is closed')
            self._step += 1
            self._elapsed += dt
            self._dt = float(dt)
            self._actual_dt_history.append(float(dt))
            error = self._error
            collisions = [copy.deepcopy(report) for report in self._robot_pairs.values()
                          if self._report_is_fresh(report)]
            collision_failures = copy.deepcopy(self._robot_collision_failures)
            relaxed_collisions = copy.deepcopy(self._relaxed_robot_collisions)
            pairs = [copy.deepcopy(report) for report in self._pairs.values()
                     if self._report_is_fresh(report)]
        result = {'physics_step': self._step, 'physics_time_s': self._elapsed,
                  'ready': False, 'native_valid': False, 'bilateral_contact': False,
                  'contact_verified': False, 'lift_verified': False, 'holding_verified': False,
                  'grip_retained': False, 'other_target_support_contact_count': None,
                  'lift_milestone_verified': bool(self._ever_verified_lift),
                  'bilateral_duration_s': self._hold, 'error': error,
                  'robot_collision_valid': False, 'robot_contacts': collisions,
                  'robot_collisions': collision_failures,
                  'relaxed_robot_collisions': relaxed_collisions}
        try:
            reporting_reason = self._robot_reporting_ready()
            result['robot_collision_valid'] = reporting_reason is None and not collision_failures and not error
            if reporting_reason is not None:
                result['robot_collision_not_ready_reason'] = reporting_reason
            if robot_only:
                result.update(ready=result['robot_collision_valid'],
                              native_valid=result['robot_collision_valid'])
                return result
            native = self._native_ready()
            if isinstance(native, str):
                result['not_ready_reason'] = native
                self._hold = 0.0
                return result
            target_handle, jaw_handle = native
            target = self._body_state(target_handle)
            result.update(ready=True, target=target)
            com = np.asarray(target['com_world_m'])
            if self._initial_com is None:
                self._initial_com = com.copy()
            pose = self.dc.get_rigid_body_pose(jaw_handle)
            jaw_rotation = rotation_xyzw(pose.r)
            jaw_position = vector(pose.p, 3, 'actual fixed jaw position')
            if gripper_world_transform is None:
                relative = jaw_rotation.T @ (com - jaw_position)
            else:
                matrix = np.asarray(gripper_world_transform, dtype=np.float64)
                if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                        or not np.allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3), atol=1e-5)
                        or abs(np.linalg.det(matrix[:3, :3]) - 1) > 1e-5
                        or not np.allclose(matrix[:, 3], [0, 0, 0, 1], atol=1e-8)):
                    raise ValueError('gripper world transform must be a measured rigid Gf row-vector matrix')
                if (not np.allclose(matrix[:3, :3].T, jaw_rotation, atol=1e-5, rtol=0)
                        or not np.allclose(matrix[3, :3], jaw_position, atol=1e-5, rtol=0)):
                    raise ValueError('provided gripper transform differs from the actual fixed-jaw body frame')
                relative = (np.r_[com, 1.] @ np.linalg.inv(matrix))[:3]
            relative_rotation = jaw_rotation.T @ rotation_xyzw(target['quaternion_xyzw'])
            # Existing X500 scenes use metres, world Z-up and earth gravity.
            if (self.UsdGeom.GetStageMetersPerUnit(self.stage) != 1.0
                    or self.UsdGeom.GetStageUpAxis(self.stage) != self.UsdGeom.Tokens.z):
                raise ValueError('X500 contact evidence requires metre units and world Z-up')
            lift = float(com[2] - self._initial_com[2])
            forces = {side: sum(pair['normal_force_n'] for pair in pairs
                                if pair['other_actor'] == self.jaw_paths[side]
                                and pair['other_collider'] in self.finger_colliders[side])
                      for side in self.jaw_paths}
            bilateral = all(force >= self.minimum_normal_force_n for force in forces.values())
            if self._payload_reference_frozen and (
                    self._capture_relative is None or self._capture_relative_rotation is None):
                raise ValueError('frozen payload reference was lost')
            if bilateral:
                if self._capture_relative is None:
                    self._capture_relative = relative.copy()
                    self._capture_relative_rotation = relative_rotation.copy()
                self._hold += dt
            else:
                self._hold = 0.0
                if not self._ever_verified_lift and not self._payload_reference_frozen:
                    self._capture_relative = None
                    self._capture_relative_rotation = None
            drift = float(np.linalg.norm(relative - self._capture_relative)) if self._capture_relative is not None else None
            rotation_error = (self._relative_rotation_error(relative_rotation)
                              if self._capture_relative_rotation is not None else None)
            allowed = set().union(*self.finger_colliders.values())
            support = [pair for pair in pairs if pair['other_collider'] not in allowed and pair['normal_force_n'] > 0]
            result.update(target_lift_m=lift, target_com_in_jaw_frame_m=relative.tolist(),
                          relative_drift_m=drift, relative_rotation_error_rad=rotation_error,
                          jaw_normal_forces_n=forces, contact_pairs=pairs,
                          other_target_support_contacts=support,
                          other_target_support_contact_count=len(support))
            contact_verified = bilateral and self._hold >= self.bilateral_hold_s
            lift_verified = lift >= self.minimum_lift_m
            release_support_colliders = getattr(self, '_release_support_colliders', None)
            releasing = release_support_colliders is not None
            if releasing and any(pair['other_collider'] not in release_support_colliders
                                 for pair in support):
                raise ValueError('released target contacted an unvalidated support collider')
            if not releasing and (lift_verified or self._ever_verified_lift) and support:
                raise ValueError('lifted target has support contact outside the two original finger surfaces')
            frozen_or_lifted = self._payload_reference_frozen or self._ever_verified_lift
            if not releasing and frozen_or_lifted and not bilateral:
                raise ValueError('captured target lost fresh bilateral original-finger contact')
            if not releasing and frozen_or_lifted and drift is not None and drift > self.maximum_relative_drift_m:
                raise ValueError('captured target exceeded the jaw-relative COM drift limit')
            if not releasing and frozen_or_lifted and rotation_error is not None and rotation_error > self.maximum_relative_rotation_rad:
                raise ValueError('captured target exceeded the jaw-relative rotation limit')
            bounded_grip = (contact_verified and drift is not None
                            and drift <= self.maximum_relative_drift_m
                            and rotation_error is not None and rotation_error <= self.maximum_relative_rotation_rad
                            and not support and not error)
            with self._lock:
                error = self._error
            result['robot_collision_valid'] = result['robot_collision_valid'] and not bool(error)
            bounded_grip = bounded_grip and not bool(error) and result['robot_collision_valid']
            holding = bounded_grip and lift_verified
            if holding:
                self._ever_verified_lift = True
            retained = bounded_grip and self._ever_verified_lift
            result.update(ready=True, native_valid=not bool(error), target=target,
                          initial_com_world_m=self._initial_com.tolist(), target_lift_m=lift,
                          target_com_in_jaw_frame_m=relative.tolist(), relative_drift_m=drift, relative_rotation_error_rad=rotation_error,
                          jaw_normal_forces_n=forces, contact_pairs=pairs,
                          other_target_support_contacts=support, bilateral_contact=bilateral,
                          bilateral_duration_s=self._hold, contact_verified=contact_verified and not bool(error),
                          lift_verified=lift_verified and not bool(error), holding_verified=holding,
                          grip_retained=retained,
                          lift_milestone_verified=bool(self._ever_verified_lift),
                          release_in_progress=releasing,
                          error=error,
                          accepted_finger_colliders={side: sorted(paths) for side, paths in self.finger_colliders.items()})
            return result
        except Exception as exception:
            with self._lock:
                self._error = str(exception)
            result['error'] = self._error
            result['robot_collision_valid'] = False
            return result

    def begin_release(self, support_collider_paths):
        """Explicitly end grasp retention after an accepted placement arm path.

        Only the complete, already validated static world may support the
        released object. Robot collision monitoring and all error latches stay
        active. This does not declare a successful place or erase lift history.
        """
        if (not isinstance(support_collider_paths, (list, tuple)) or not support_collider_paths
                or any(not isinstance(path, str) or not path.startswith('/')
                       for path in support_collider_paths)
                or len(set(support_collider_paths)) != len(support_collider_paths)):
            raise ValueError('release requires exact validated static collider paths')
        with self._lock:
            if self._closed or self._error or getattr(self, '_release_support_colliders', None) is not None:
                raise RuntimeError('contact monitor cannot begin release in its current state')
            if not self._payload_reference_frozen or not self._ever_verified_lift:
                raise RuntimeError('release requires a previously verified captured load')
            self._release_support_colliders = frozenset(support_collider_paths)

    def _relative_rotation_error(self, measured):
        cosine = (np.trace(self._capture_relative_rotation.T @ measured) - 1) / 2
        return math.acos(float(np.clip(cosine, -1, 1)))

    def freeze_payload_reference(self):
        """Freeze one measured native pose pair after payload cooking completes.

        Call synchronously from the same physics callback as on_step, without
        awaiting between these reads and transforming the payload cover. Both
        translation and rotation baselines use this exact returned pose pair;
        the initial lift COM, contact history, and failure latches are retained.
        """
        try:
            with self._lock:
                if self._closed or self._error or self._payload_reference_frozen:
                    raise RuntimeError('payload reference is closed, invalid, or already frozen')
                pairs = [copy.deepcopy(report) for report in self._pairs.values()
                         if self._report_is_fresh(report)]
            native = self._native_ready()
            if isinstance(native, str) or self._robot_reporting_ready() is not None:
                raise RuntimeError('payload reference requires valid native target and robot contact reporting')
            forces = {side: sum(pair['normal_force_n'] for pair in pairs
                                if pair['other_actor'] == self.jaw_paths[side]
                                and pair['other_collider'] in self.finger_colliders[side])
                      for side in self.jaw_paths}
            if (self._hold < self.bilateral_hold_s or
                    not all(force >= self.minimum_normal_force_n for force in forces.values()) or
                    self._capture_relative is None or self._capture_relative_rotation is None):
                raise RuntimeError('payload reference requires sustained fresh bilateral original-finger contact')
            target, jaw = self._body_state(native[0]), self._body_state(native[1])
            jaw_rotation = rotation_xyzw(jaw['quaternion_xyzw'])
            relative = jaw_rotation.T @ (np.asarray(target['com_world_m']) - np.asarray(jaw['position_world_m']))
            relative_rotation = jaw_rotation.T @ rotation_xyzw(target['quaternion_xyzw'])
            drift = float(np.linalg.norm(relative - self._capture_relative))
            angle = self._relative_rotation_error(relative_rotation)
            if drift > self.maximum_relative_drift_m or angle > self.maximum_relative_rotation_rad:
                raise RuntimeError('payload reference exceeds existing COM drift or rotation bounds')
            allowed = set().union(*self.finger_colliders.values())
            if ((self._ever_verified_lift or
                 target['com_world_m'][2] - self._initial_com[2] >= self.minimum_lift_m) and
                    any(pair['other_collider'] not in allowed and pair['normal_force_n'] > 0 for pair in pairs)):
                raise RuntimeError('payload reference has non-finger support after lift')
            with self._lock:
                if self._error:
                    raise RuntimeError(self._error)
                self._capture_relative = relative.copy()
                self._capture_relative_rotation = relative_rotation.copy()
                self._payload_reference_frozen = True
            return {'target': target, 'jaw': jaw,
                    'target_com_in_jaw_frame_m': relative.tolist(),
                    'target_rotation_in_jaw_frame': relative_rotation.tolist(),
                    'previous_relative_drift_m': drift, 'previous_relative_rotation_error_rad': angle,
                    'physics_step': self._step, 'physics_time_s': self._elapsed}
        except Exception as exception:
            with self._lock:
                self._error = str(exception)
            raise

    def close(self):
        with self._lock:
            self._closed = True
            subscription, self._subscription = self._subscription, None
            log_fd, self._log_fd = self._log_fd, None
        # Release the native subscription outside our callback mutex.
        subscription = None
        if log_fd is not None:
            os.close(log_fd)
