"""Finite, source-bound grasp seeds; CPU endpoints never certify a trajectory.

Only original joint coordinates, anchors and control references are searched.
Every returned seed retains all native robot/target geometry and requires the
existing native planner and physical contact/lift executor to accept it.
"""
from __future__ import annotations

import copy
import itertools
import math
import xml.etree.ElementTree as ET

import numpy as np

from x500_collision_model import scene_mesh_sha256
from x500_curobo_plan import _gripper_components, _original_link_transforms
from x500_grasp_geometry import SO100GraspGeometry, NoValidJawSection, NativeConvexTargetSection, _origin, quaternion_rotation_xyzw
from x500_so100_robot import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME
from x500_support_departure import closest_points_on_triangles, validated_world_colliders, _json_sha
from x500_target_collision import target_meshes


NOMINAL_GRASP_Q = (0., 1., -1.45, .10842, math.pi / 2)
FINGER_LINKS = frozenset(('x500_fixed_finger', 'so100_jaw'))
TARGET_TRANSLATION_BUDGET_M = .002
TARGET_ROTATION_BUDGET_RAD = .01


class FingerSectionPool(list):
    """Usable original surface sections, with failed ray qualifications."""
    def __init__(self):
        super().__init__()
        self.rejected_sections = []


def _finger_section_pool(geometry):
    """Search the original jaw surfaces within their existing 0..30mm domain.

    The previously selected section is first. Other sampled positions follow
    by distance from it; each original-mesh section is constructed once.
    No target name, dimensions or scene select a fixed contact position.
    """
    preferred = geometry.finger_section_offset_m
    offsets = sorted(set([preferred, *np.linspace(0., .03, 7)]),
                     key=lambda offset: (abs(offset-preferred), offset))
    sections = FingerSectionPool()
    for offset in offsets:
        try:
            section = (geometry if offset == preferred else
                       SO100GraspGeometry(geometry.urdf_path, finger_section_offset_m=float(offset)))
        except NoValidJawSection as error:
            sections.rejected_sections.append({'offset_m': float(offset), 'reason': str(error)})
            continue
        sections.append(section)
    return sections


def _vector(value, size, label):
    raw = np.asarray(value)
    if (any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat)
            or raw.dtype.kind not in 'fiu' or raw.shape != (size,) or not np.isfinite(raw).all()):
        raise ValueError(label + ' must contain finite numeric coordinates')
    return raw.astype(float)


def _candidate_joint_pool(limits, current, explicit=None):
    """Bounded URDF grid; nominal first, then proximity to actual joint pose."""
    nominal = np.asarray(NOMINAL_GRASP_Q)
    seeds = [nominal, current]
    if explicit is not None:
        seeds.extend(_vector(q, 5, 'explicit candidate arm q') for q in explicit)
        return seeds
    pan = np.unique(np.r_[0., current[0], np.linspace(*limits[0], 9)])
    lift = np.unique(np.r_[nominal[1], current[1], np.linspace(*limits[1], 7)])
    elbow = np.unique(np.r_[nominal[2], current[2], np.linspace(*limits[2], 8)])
    roll = np.unique(np.r_[nominal[4], current[4], -math.pi/2, 0., math.pi/2])
    for a, b, c, tilt, e in itertools.product(pan, lift, elbow, (0., -.15, .15), roll):
        # Original parallel pitch axes: orientation seed is derived entirely
        # from the original robot, independently of target name or case.
        d = float(nominal[1:4].sum()-b-c+tilt)
        if limits[3, 0] <= d <= limits[3, 1] and limits[4, 0] <= e <= limits[4, 1]:
            seeds.append(np.asarray([a,b,c,d,e]))
    seeds[2:] = sorted(seeds[2:], key=lambda q: (float(np.linalg.norm(q-current)), tuple(q)))
    return seeds


def _native_target_mesh_hulls(native_pieces, target_state, native_geometry_sha256):
    """Use the exact same padded original convex meshes emitted to CuRobo.

    Their cube Minkowski sum contains the required spherical motion tube but
    is larger at corners. A spherical CPU distance test must not accept a goal
    which these actual native meshes reject. Padding is already in vertices.
    """
    from scipy.spatial import ConvexHull
    pad = target_state.get('contact_padding_m')
    if pad is None or isinstance(pad, bool) or not math.isfinite(pad) or pad < 0:
        raise ValueError('Actual original target contact padding is required and must be valid')
    groups = native_pieces if isinstance(native_pieces, dict) else {'target': native_pieces}
    coverage = {'padding_m_by_link': {name: float(pad) for name in groups},
                'native_geometry_sha256': native_geometry_sha256}
    meshes = target_meshes(groups, coverage, target_state['position_world_m'],
        target_state['quaternion_xyzw'], np.zeros(3), [0,0,0,1],
        TARGET_TRANSLATION_BUDGET_M, TARGET_ROTATION_BUDGET_RAD)
    hulls = []
    for mesh in meshes:
        pose = mesh['pose']
        rotation = quaternion_rotation_xyzw([*pose[4:], pose[3]])
        world = np.asarray(mesh['vertices']) @ rotation.T + pose[:3]
        hull = ConvexHull(world)
        hulls.append((world[hull.simplices], hull.equations, world.min(0), world.max(0), 0.))
    return hulls


class _TriangleWorld:
    def __init__(self, vertices, faces):
        vertices = np.asarray(vertices)
        faces = np.asarray(faces)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype.kind not in 'fiu' or
                not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3 or
                faces.dtype.kind not in 'iu' or not len(faces) or
                np.any(faces < 0) or np.any(faces >= len(vertices))):
            raise ValueError('Complete world must contain finite vertices and original integer triangles')
        self.triangles = vertices[faces].astype(float)
        self.low = self.triangles.min(1)
        self.high = self.triangles.max(1)

    def point_distance(self, point):
        # A triangle cannot be nearer than its own AABB. Establish an actual
        # triangle upper bound, then retain every AABB which can beat it.
        delta = np.maximum(np.maximum(self.low-point, point-self.high), 0.)
        lower_squared = np.einsum('ij,ij->i', delta, delta)
        first = int(lower_squared.argmin())
        upper, _ = closest_points_on_triangles(point, self.triangles[first:first+1])
        squared, _ = closest_points_on_triangles(point, self.triangles[lower_squared <= upper[0]])
        return float(np.sqrt(squared.min()))

    def sphere_clearance(self, groups, *, stop_on_collision=True):
        """Reject early or return the full-domain minimum capped at .05m.

        Complete negative minima are required for constrained-search metrics;
        the default first-overlap witness remains sufficient for rejection.
        """
        best, critical = .05, None
        for name, (centers, radii) in groups.items():
            # The complete link AABB enlarged by maximum radius and current
            # bound excludes only triangles whose distance exceeds that bound.
            select = ((self.low <= centers.max(0) + radii.max() + best) &
                      (self.high >= centers.min(0) - radii.max() - best)).all(1)
            triangles = self.triangles[select]
            low, high = self.low[select], self.high[select]
            indices = np.flatnonzero(select)
            for center, radius in zip(centers, radii):
                if not len(triangles):
                    continue
                delta = np.maximum(np.maximum(low-center, center-high), 0.)
                possible = np.linalg.norm(delta, axis=1) - radius <= best
                if not possible.any():
                    continue
                distances, _ = closest_points_on_triangles(center, triangles[possible])
                index = int(distances.argmin())
                gap = float(math.sqrt(distances[index]) - radius)
                if gap < best:
                    best = gap
                    critical = {'link': name, 'triangle_index': int(indices[possible][index])}
                if best < 0 and stop_on_collision:
                    return best, critical
        return best, critical


class GraspCandidateContext:
    """Immutable CPU copy of the original complete collision/physical inputs."""
    def __init__(self, *, geometry, native_target_pieces, target_state,
                 collision_model, base_quaternion_xyzw, locked_joints,
                 collision_radius_m, robot_body_properties=None):
        self.geometry = geometry
        self.tree = ET.parse(geometry.urdf_path).getroot()
        self.base_rotation = quaternion_rotation_xyzw(base_quaternion_xyzw)
        self.target = copy.deepcopy(target_state)
        self.target_position = _vector(target_state['position_world_m'], 3, 'target position')
        self.target_rotation = quaternion_rotation_xyzw(target_state['quaternion_xyzw'])
        self.target_com = _vector(target_state['com_world_m'], 3, 'target COM')
        mass = target_state['mass_kg']
        if isinstance(mass, bool) or not math.isfinite(mass) or mass <= 0:
            raise ValueError('Actual cooked target mass must be finite and positive')
        self.target_mass = float(mass)
        if isinstance(collision_radius_m, bool) or not math.isfinite(collision_radius_m) or collision_radius_m < .348:
            raise ValueError('The original navigation collision radius is required')
        self.radius = float(collision_radius_m)
        mesh = copy.deepcopy(collision_model['world_mesh'])
        if 'pose' in mesh and mesh['pose'] != [0., 0., 0., 1., 0., 0., 0.]:
            raise ValueError('Candidate world geometry must use original world coordinates')
        self.world_sources = validated_world_colliders(mesh)
        self.world = _TriangleWorld(mesh['vertices'], mesh['faces'])
        self.world_hash = scene_mesh_sha256(mesh)
        self.coverage = copy.deepcopy(collision_model['collision_coverage'])
        self.collision = copy.deepcopy(collision_model['collision_spheres'])
        _gripper_components(collision_model, self.coverage, self.collision)
        self.arrays = {}
        for name, cover in self.collision.items():
            if not cover:
                raise ValueError('Every original collision link must retain its complete cover')
            centers = np.asarray([_vector(s['center'], 3, name+' sphere') for s in cover])
            radii = np.asarray([s['radius'] for s in cover], dtype=float)
            if not np.isfinite(radii).all() or np.any(radii <= 0):
                raise ValueError('Original collision radii must be finite and positive')
            self.arrays[name] = centers, radii
        self.joints = {j.get('name'): j for j in self.tree.findall('joint')}
        self.limits = np.asarray([[float(self.joints[n].find('limit').get(key))
                                   for key in ('lower', 'upper')] for n in ARM_JOINT_NAMES])
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in locked_joints.values()):
            raise ValueError('Frozen joint positions must be numeric, not boolean')
        self.locks = {name: float(value) for name, value in locked_joints.items()}
        required = {name for name, j in self.joints.items()
                    if j.get('type') != 'fixed' and name not in ARM_JOINT_NAMES}
        if set(self.locks) != required or any(not math.isfinite(x) for x in self.locks.values()):
            raise ValueError('All actual non-arm joint positions must be frozen explicitly')
        for name, value in self.locks.items():
            joint = self.joints[name]
            if joint.get('type') == 'revolute':
                limit = joint.find('limit')
                if not float(limit.get('lower')) <= value <= float(limit.get('upper')):
                    raise ValueError('Frozen joint exceeds its original URDF limits: '+name)
        self.ignores = {}
        for joint in self.joints.values():
            self.ignores.setdefault(joint.find('parent').get('link'), []).append(joint.find('child').get('link'))
        self.ignores['x500_fixed_finger'] = ['so100_gripper', 'so100_wrist', 'so100_jaw']
        self.section = NativeConvexTargetSection(native_target_pieces,
                                                self.target_position, target_state['quaternion_xyzw'])
        points = []
        self.target_hulls = _native_target_mesh_hulls(native_target_pieces, self.target,
                                                     self.section.native_geometry_sha256)
        groups = native_target_pieces.values() if isinstance(native_target_pieces, dict) else [native_target_pieces]
        for pieces in groups:
            for vertices in pieces:
                body = np.asarray(vertices, dtype=float)
                world = body @ self.target_rotation.T + self.target_position
                # Aperture/anchors use the unchanged physical target. Only
                # endpoint collision uses the native budget-expanded meshes.
                points.append(world)
        points = np.concatenate(points)
        self.low, self.high = points.min(0), points.max(0)
        self.properties, self.property_source = {}, 'actual_cooked_robot'
        if robot_body_properties is None:
            self.property_source = 'original_urdf_nominal_robot'
            for link in self.tree.findall('link'):
                inertial = link.find('inertial')
                if inertial is not None:
                    self.properties[link.get('name')] = (
                        float(inertial.find('mass').get('value')), _origin(inertial)[:3, 3])
        else:
            expected = set(collision_model['collision_spheres'])
            if set(robot_body_properties) != expected:
                raise ValueError('Actual mass/COM data must identify every original robot collision body')
            for name, item in robot_body_properties.items():
                mass = item['mass_kg']
                if isinstance(mass, bool) or not math.isfinite(mass) or mass <= 0:
                    raise ValueError('Original cooked robot mass must be finite and positive')
                self.properties[name] = float(mass), _vector(item['com_body_m'], 3, 'robot COM')
        self.target_state_hash = _json_sha(self.target)
        self.robot_properties_hash = _json_sha({name: {'mass_kg': mass, 'com_body_m': com.tolist()}
                                                for name, (mass, com) in self.properties.items()})
        self.locks_hash = _json_sha(self.locks)
        self.descendants = {}
        for name in ARM_JOINT_NAMES:
            members = {self.joints[name].find('child').get('link')}
            while True:
                added = {j.find('child').get('link') for j in self.joints.values()
                         if j.find('parent').get('link') in members} - members
                if not added:
                    break
                members.update(added)
            self.descendants[name] = members

    def transforms(self, arm_q, jaw_angle):
        q = _vector(arm_q, 5, 'arm q')
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            raise ValueError('Candidate exceeds original arm joint limits')
        if not self.geometry.angle_limits_rad[0] <= jaw_angle <= self.geometry.angle_limits_rad[1]:
            raise ValueError('Candidate exceeds original jaw joint limits')
        positions = {**self.locks, **dict(zip(ARM_JOINT_NAMES, q)), GRIPPER_JOINT_NAME: float(jaw_angle)}
        transforms = _original_link_transforms(self.tree, positions)
        transforms['x500_fixed_finger'] = transforms['so100_gripper']
        return transforms

    def _world_groups(self, transforms, base_position):
        return {name: ((centers @ transforms[name][:3, :3].T + transforms[name][:3, 3]) @
                       self.base_rotation.T + base_position, radii)
                for name, (centers, radii) in self.arrays.items()}

    def _self_clearance(self, groups, *, stop_on_collision=True):
        """Reject early, or compute the global minimum for constrained search.

        A first overlap suffices to reject an endpoint. It is not the minimum
        over the complete pair domain and must not be an optimizer's metric.
        """
        best, critical, pair_count = math.inf, None, 0
        names = list(groups)
        for index, first in enumerate(names):
            a, ar = groups[first]
            for second in names[index+1:]:
                if second in self.ignores.get(first, []) or first in self.ignores.get(second, []):
                    continue
                b, br = groups[second]
                pair_count += len(a)*len(b)
                # Retain the complete Cartesian domain. These exact AABB
                # lower bounds merely avoid evaluating pairs that cannot
                # improve the actual best clearance already found.
                aa, aar, bb, bbr = a, ar, b, br
                if math.isfinite(best):
                    delta_a = np.maximum(np.maximum(b.min(0)-a, a-b.max(0)), 0.)
                    keep_a = np.linalg.norm(delta_a, axis=1)-ar-br.max() <= best
                    delta_b = np.maximum(np.maximum(a.min(0)-b, b-a.max(0)), 0.)
                    keep_b = np.linalg.norm(delta_b, axis=1)-br-ar.max() <= best
                    aa, aar, bb, bbr = a[keep_a], ar[keep_a], b[keep_b], br[keep_b]
                    if not len(aa) or not len(bb):
                        continue
                for start in range(0, len(aa), 64):
                    delta = aa[start:start+64, None] - bb[None]
                    gap = np.sqrt(np.einsum('ijk,ijk->ij', delta, delta))-aar[start:start+64, None]-bbr[None]
                    value = float(gap.min())
                    if value < best:
                        best, critical = value, [first, second]
                    if best < 0 and stop_on_collision:
                        return best, critical, pair_count
        return best, critical, pair_count

    def _target_clearance(self, groups, closed):
        best, critical = .05, None
        for name, (centers, radii) in groups.items():
            if closed and name in FINGER_LINKS:
                continue
            for index, (triangles, equations, low, high, padding) in enumerate(self.target_hulls):
                delta = np.maximum(np.maximum(low-centers, centers-high), 0.)
                possible = np.linalg.norm(delta, axis=1)-radii-padding <= best
                for center, radius in zip(centers[possible], radii[possible]):
                    if np.all(equations[:, :3] @ center + equations[:, 3] <= 0):
                        return -float(radius+padding), {'link': name, 'native_piece': index, 'inside': True}
                    distance, _ = closest_points_on_triangles(center, triangles)
                    gap = float(np.sqrt(distance.min())-radius-padding)
                    if gap < best:
                        best, critical = gap, {'link': name, 'native_piece': index}
                    if best < 0:
                        return best, critical
        return best, critical

    def gravity_torques(self, transforms, base_position):
        torques = {}
        for name in ARM_JOINT_NAMES:
            joint = self.joints[name]
            frame = transforms[joint.find('parent').get('link')] @ _origin(joint)
            position = self.base_rotation @ frame[:3, 3] + base_position
            axis = self.base_rotation @ frame[:3, :3] @ np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            moment = np.cross(self.target_com-position, [0., 0., -self.target_mass*9.81])
            for link in self.descendants[name]:
                if link in self.properties:
                    mass, com = self.properties[link]
                    world = self.base_rotation @ (transforms[link][:3, :3] @ com + transforms[link][:3, 3])+base_position
                    moment += np.cross(world-position, [0., 0., -mass*9.81])
            torques[name] = float(axis @ moment)
        return torques

    def audit(self, arm_q, placement, *, closed_base_position_world_m=None, modes=('open', 'closed')):
        if modes not in (('open',), ('closed',), ('open', 'closed')):
            raise ValueError('CPU endpoint audit must name original OPEN/CLOSED endpoints')
        records = []
        for mode in modes:
            # Separate endpoints are valid only when the caller also requires
            # the complete intervening contact-approach certificate.
            base = _vector(closed_base_position_world_m if mode == 'closed' and
                           closed_base_position_world_m is not None else
                           placement['open_base_position_world_m'], 3, 'candidate base')
            transforms = self.transforms(arm_q, placement['gripper_'+mode+'_rad'])
            groups = self._world_groups(transforms, base)
            body_distance = self.world.point_distance(base)
            if body_distance < self.radius:
                return {'accepted': False, 'reason': mode+' navigation sphere collides', 'distance_m': body_distance}
            world_gap, world_critical = self.world.sphere_clearance(groups)
            if world_gap < 0:
                return {'accepted': False, 'reason': mode+' original robot/world collision',
                        'gap_m': world_gap, 'critical': world_critical}
            self_gap, self_critical, pairs = self._self_clearance(groups)
            if self_gap < 0:
                return {'accepted': False, 'reason': mode+' original self collision',
                        'gap_m': self_gap, 'critical': self_critical}
            target_gap, target_critical = self._target_clearance(groups, mode == 'closed')
            if target_gap < 0:
                return {'accepted': False, 'reason': mode+' original robot/target collision',
                        'gap_m': target_gap, 'critical': target_critical}
            torques = self.gravity_torques(transforms, base)
            records.append({'mode': mode, 'base_position_world_m': base.tolist(), 'body_world_distance_m': body_distance,
                            'robot_world_clearance_lower_bound_m': world_gap,
                            'original_self_clearance_m': self_gap, 'checked_self_pairs': pairs,
                            'target_clearance_lower_bound_m': target_gap,
                            'target_excluded_links': sorted(FINGER_LINKS) if mode == 'closed' else [],
                            'gravity_torque_nm': torques})
        return {'accepted': True, 'scope': 'nominal CPU endpoint seed, not native trajectory or physical grasp',
                'endpoints': records, 'world_mesh_sha256': self.world_hash,
                'world_source_colliders_sha256': _json_sha(self.world_sources),
                'native_target_sha256': self.section.native_geometry_sha256,
                'target_endpoint_model': 'same_original_native_convex_cube_meshes_as_curobo',
                'target_translation_budget_m': TARGET_TRANSLATION_BUDGET_M,
                'target_rotation_budget_rad': TARGET_ROTATION_BUDGET_RAD,
                'target_native_piece_count': self.section.native_piece_count,
                'robot_sphere_count': sum(len(a[1]) for a in self.arrays.values()),
                'world_triangle_count': len(self.world.triangles), 'gravity_mass_source': self.property_source,
                'gravity_torque_scope': 'actual-load static gravity information only; not endpoint qualification',
                'frozen_target_state_sha256': self.target_state_hash,
                'frozen_robot_mass_com_sha256': self.robot_properties_hash,
                'frozen_joint_locks_sha256': self.locks_hash,
                'base_rotation_world': self.base_rotation.tolist(),
                'robot_native_geometry_sha256': self.coverage['native_geometry_sha256'],
                'requested_endpoint_modes': list(modes),
                'limitations': ['No joint uncertainty tube, insertion or between-endpoint certificate.',
                                ('OPEN and CLOSED use explicit separate contact-approach endpoint references.'
                                 if closed_base_position_world_m is not None else
                                 'Closed centering is mathematical only; both checks use the actual open base reference.'),
                                'Original native planning and real bilateral contact/lift remain required.']}


def select_grasp_candidate(*, geometry, native_target_pieces, target_state, collision_model,
                           base_quaternion_xyzw, locked_joints, current_q, standard_position,
                           collision_radius_m, annotated_anchor_world_m=None,
                           robot_body_properties=None, open_clearance_m=.04,
                           candidate_arm_qs=None, allow_anchor_outside_target=False,
                           include_anchor_outside_target=True,
                           unconditional_bbox_half_m=.023, unconditional_max_seeds=8,
                           relax_open_collision_checks=False):
    """Run in a CPU worker. An empty finite pool raises; no geometric downgrade.

    The bounded default grid supplies generic seeds, not an exhaustive inverse
    kinematics proof. Native geometry and actuation checks are identical for
    nominal, current and generated seeds. Callers can supply a different finite
    set explicitly, without changing any endpoint acceptance requirement.
    """
    if not math.isfinite(unconditional_bbox_half_m) or unconditional_bbox_half_m <= 0:
        raise ValueError('Unconditional anchor bbox half-size must be finite and positive')
    if (isinstance(unconditional_max_seeds, bool) or not isinstance(unconditional_max_seeds, int)
            or unconditional_max_seeds <= 0):
        raise ValueError('Unconditional seed limit must be a positive integer')
    context = GraspCandidateContext(geometry=geometry, native_target_pieces=native_target_pieces,
        target_state=target_state, collision_model=collision_model,
        base_quaternion_xyzw=base_quaternion_xyzw, locked_joints=locked_joints,
        collision_radius_m=collision_radius_m, robot_body_properties=robot_body_properties)
    if allow_anchor_outside_target:
        # Evaluation-only unconditional TCP attempt: the conservative 0.348 m
        # base navigation sphere is not an execution authorization. Actual
        # flight/contact collision monitoring remains active in the executor.
        context.radius = 0.0
    from x500_contact_approach import prepare_contact_approach, certify_contact_approach
    if 'physics_step' not in target_state or 'physics_time_s' not in target_state:
        raise ValueError('Candidate contact approach requires actual native input physics step and time')
    actual_state = {'physics_step': target_state['physics_step'], 'physics_time_s': target_state['physics_time_s'],
                    'scope': 'frozen native candidate inputs; hypothetical control seed, not an arrived body state'}
    current = _vector(current_q, 5, 'current arm q')
    if np.any(current < context.limits[:, 0]) or np.any(current > context.limits[:, 1]):
        raise ValueError('Actual current arm q exceeds original URDF limits')
    standard = _vector(standard_position, 3, 'standard position')
    finger_sections = _finger_section_pool(geometry)
    if annotated_anchor_world_m is not None:
        anchors = [_vector(annotated_anchor_world_m, 3, 'annotated anchor')]
    else:
        # None selects this section's original marker-centered nominal point.
        # Actual COM/height anchors are shared by every jaw-surface section.
        anchors = [None, context.target_com.copy()]
        # Search original connected solids at nearby heights; this changes no
        # target geometry or physical pose. Every point is checked by all hulls.
        for fraction in (.1, -.1, .2, -.2, .3, -.3):
            anchor = context.target_com.copy()
            anchor[2] += fraction*(context.high[2]-context.low[2])
            anchors.append(anchor)
    seeds = _candidate_joint_pool(context.limits, current, candidate_arm_qs)
    if allow_anchor_outside_target:
        seeds = seeds[:unconditional_max_seeds]
    failures, tested, tested_standoffs, seen = {}, 0, 0, set()
    for q in seeds:
        key = tuple(q)
        if key in seen:
            continue
        seen.add(key)
        if np.any(q < context.limits[:, 0]) or np.any(q > context.limits[:, 1]):
            continue
        for anchor, geometry in itertools.product(anchors, finger_sections):
            if anchor is None:
                anchor = (context.low+context.high)/2
                anchor[2] -= geometry.finger_section_offset_m
            context.geometry = geometry
            anchor_outside_target = bool(np.any(anchor <= context.low) or np.any(anchor >= context.high))
            if anchor_outside_target:
                # The annotated task point itself belongs to the finite
                # candidate pool even when it lies outside the target AABB.
                # The synthetic planning box below only provides a local
                # jaw-section frame; it is not a claim that the TCP is on the
                # object. Endpoint/world/target collision audits still run.
                if not (allow_anchor_outside_target or include_anchor_outside_target):
                    continue
            if anchor_outside_target:
                plan_low = anchor - float(unconditional_bbox_half_m)
                plan_high = anchor + float(unconditional_bbox_half_m)
                plan_native_section = None
            else:
                plan_low, plan_high = context.low, context.high
                plan_native_section = context.section
            tested += 1
            try:
                placement = geometry.plan(q, plan_low, plan_high,
                    base_quat_xyzw=base_quaternion_xyzw, grasp_point_world=anchor,
                    open_clearance_m=open_clearance_m, native_target_section=plan_native_section)
            except ValueError:
                failures['no_original_native_line_section'] = failures.get('no_original_native_line_section', 0)+1
                continue
            closed_base = np.asarray(placement['closed_base_position_world_m'])
            closed_audit = context.audit(q, placement, closed_base_position_world_m=closed_base, modes=('closed',))
            if not closed_audit['accepted']:
                reason = closed_audit['reason']; failures[reason] = failures.get(reason, 0)+1
                continue
            # A single moving jaw cannot close a distant fixed finger gap.
            # Search control seeds along the unchanged closed-section axis.
            # Every seed owes complete endpoints and the continuous original
            # error-domain certificate; finite search is not an IK proof.
            # Keep the largest computed segment strictly within the .05 m
            # contract despite floating-point normalization of its axis.
            for distance in np.r_[np.linspace(.005, .05, 10)[:-1], .05 - 1e-7]:
                tested_standoffs += 1
                trial = copy.deepcopy(placement)
                trial['geometry_open_centering_base_position_world_m'] = trial['open_base_position_world_m']
                trial['open_base_position_world_m'] = (closed_base + distance*np.asarray(placement['closed_axis_world'])).tolist()
                trial['open_placement_model'] = 'closed_centering_axis_standoff_control_seed'
                trial['contact_approach_standoff_m'] = float(distance)
                candidate_relaxed = []
                open_audit = context.audit(q, trial, modes=('open',))
                if not open_audit['accepted']:
                    reason = open_audit['reason']; failures[reason] = failures.get(reason, 0)+1
                    if not relax_open_collision_checks:
                        continue
                    candidate_relaxed.append('open: '+reason)
                prepared = prepare_contact_approach(context, arm_q=q, jaw_open_rad=trial['gripper_open_rad'],
                    base_start_world_m=trial['open_base_position_world_m'], base_end_world_m=closed_base,
                    budgets={'joint_rad': .02, 'base_translation_m': .005, 'base_rotation_rad': .01},
                    actual_state=actual_state)
                certificate = certify_contact_approach(prepared)
                if not certificate['continuous_geometry_certified']:
                    domains = [name for name, value in certificate['audits'].items() if not value['certified']]
                    reason = 'contact approach tube: '+','.join(domains)
                    failures[reason] = failures.get(reason, 0)+1
                    if not relax_open_collision_checks:
                        continue
                    candidate_relaxed.append(reason)
                audit = open_audit
                audit.setdefault('endpoints', [])
                audit['endpoints'].extend(closed_audit.get('endpoints', []))
                audit['requested_endpoint_modes'] = ['open', 'closed']
                audit.update({'finite_seed_anchors_tested': tested, 'finite_standoff_seeds_tested': tested_standoffs,
                              'finger_section_candidate_offsets_m': [g.finger_section_offset_m for g in finger_sections],
                              'rejected_finger_sections': getattr(finger_sections, 'rejected_sections', []),
                              'selected_finger_section_offset_m': geometry.finger_section_offset_m,
                              'rejected_reasons': failures, 'contact_approach_cpu_certificate': certificate,
                              'anchor_world_m': anchor.tolist(), 'joint_move_norm_rad': float(np.linalg.norm(q-current)),
                              'base_move_norm_m': float(np.linalg.norm(np.asarray(trial['open_base_position_world_m'])-standard)),
                              'anchor_outside_target_bounds': anchor_outside_target,
                              'anchor_candidate_pool_included': True,
                              'anchor_planning_bbox_override': bool(anchor_outside_target),
                              'unconditional_bbox_half_m': float(unconditional_bbox_half_m),
                              'unconditional_base_clearance_disabled': bool(allow_anchor_outside_target),
                              'search_scope': 'finite original URDF/anchor/jaw-surface-section/axis-standoff seed pool; no global completeness guarantee',
                              'limitations': ['CPU candidate is not native trajectory or physical grasp authorization.',
                                              'Full native path to OPEN and fresh actual-endpoint contact certificate remain required.',
                                              'Real bilateral contact/lift remain required.']})
                if candidate_relaxed:
                    audit.update({'collision_checks_relaxed': True,
                                  'relaxed_reasons': list(dict.fromkeys(candidate_relaxed))})
                return {'arm_q': q.tolist(), 'placement': trial, 'audit': audit}
    raise ValueError('No original-geometry grasp candidate in finite pool: '+str(failures))
