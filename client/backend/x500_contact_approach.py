"""Continuous certificate for a fixed-arm, open-jaw base contact approach.

Only finger/target pairs are intentional contact during this named phase.
World geometry, every nonfinger/target pair and all original self pairs remain.
This module never moves a body, changes geometry, or certifies physical contact.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from x500_departure_distances import segment_triangle_distances
from x500_grasp_geometry import _origin
from x500_grasp_candidates import FINGER_LINKS
from x500_support_departure import _array, _json_sha, validate_support_budgets, PAYLOAD_LINK


PHASE = 'intentional_finger_target_contact_approach'
RESERVE_M = 1e-7


def _numeric_vector(value, size, label):
    if any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat):
        raise ValueError(label + ' must contain numeric coordinates, not booleans')
    return _array(value, (size,), label)


def _chain(tree_by_child, link):
    result = [link]
    while link != 'base_link':
        link = tree_by_child[link].find('parent').get('link')
        result.append(link)
    return result


def joint_center_margin(tree_by_child, transforms, link, centers, bounds, stop='base_link'):
    """Bound all simultaneous joint errors with nominal perpendicular levers.

    Perturb joints from the descendant toward its ancestors. At the next joint,
    the nominal perpendicular lever can grow by at most the accumulated center
    displacement. The exact rotation displacement bound is 2sin(e/2)*lever.
    Common-ancestor motion cancels for a self pair, so its recursion stops there.
    Spherical cover radii are invariant under rotation and are not center error.
    """
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all():
        raise ValueError('Original local sphere centers must be finite Nx3')
    nominal = centers @ transforms[link][:3, :3].T + transforms[link][:3, 3]
    result = np.zeros(len(centers))
    while link != stop:
        joint = tree_by_child[link]
        name = joint.get('name')
        if name in bounds:
            error = bounds[name]
            if isinstance(error, bool) or not math.isfinite(error) or not 0 < error <= .02:
                raise ValueError('Contact approach must retain original joint uncertainty')
            frame = transforms[joint.find('parent').get('link')] @ _origin(joint)
            axis = frame[:3, :3] @ np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
                raise ValueError('Original joint axis is invalid')
            axis /= np.linalg.norm(axis)
            lever = np.linalg.norm(np.cross(nominal - frame[:3, 3], axis), axis=1)
            result += 2 * math.sin(error / 2) * (lever + result)
        link = joint.find('parent').get('link')
    return result


def prepare_contact_approach(context, *, arm_q, jaw_open_rad, base_start_world_m,
                             base_end_world_m, budgets, actual_state):
    """Prepare original full covers and a fixed-q straight translation domain.

    ``context`` is the validated, complete GraspCandidateContext, not a reduced
    finger proxy. The caller still owes a full no-contact native arm path to the
    start pose, fresh physical endpoint checks and an explicit contact phase.
    """
    from x500_so100_robot import ARM_JOINT_NAMES
    q = _numeric_vector(arm_q, 5, 'contact approach arm q')
    start = _numeric_vector(base_start_world_m, 3, 'contact approach start')
    end = _numeric_vector(base_end_world_m, 3, 'contact approach end')
    delta = end - start
    if not 0 < np.linalg.norm(delta) <= .05 + 1e-12:
        raise ValueError('Contact approach translation must be positive and at most .05 m')
    if isinstance(jaw_open_rad, bool) or not math.isfinite(jaw_open_rad):
        raise ValueError('Contact approach OPEN angle must be finite numeric')
    bounds = validate_support_budgets(budgets, ARM_JOINT_NAMES, context.locks)
    if bounds is None:
        bounds = {name: .02 for name, joint in context.joints.items()
                  if joint.get('type') != 'fixed'}
    # No PAYLOAD exists yet. Sharing the support departure entry would silently
    # import its attached-payload and local table-support collision exceptions.
    if PAYLOAD_LINK in context.arrays or not FINGER_LINKS.issubset(context.arrays):
        raise ValueError('Contact approach requires both original fingers and no attached payload')
    if (not isinstance(actual_state, dict) or isinstance(actual_state.get('physics_step'), bool)
            or not isinstance(actual_state.get('physics_step'), int)
            or actual_state['physics_step'] < 0
            or isinstance(actual_state.get('physics_time_s'), bool)
            or not isinstance(actual_state.get('physics_time_s'), (int, float))
            or not math.isfinite(actual_state['physics_time_s']) or actual_state['physics_time_s'] < 0):
        raise ValueError('Fresh native physics step and time must identify contact approach inputs')
    transforms = context.transforms(q, jaw_open_rad)
    by_child = {joint.find('child').get('link'): joint for joint in context.tree.findall('joint')}
    groups, raw_groups, margins, indices = {}, {}, {}, {}
    count = 0
    for name, (centers, radii) in context.arrays.items():
        link = 'so100_gripper' if name == 'x500_fixed_finger' else name
        jm = joint_center_margin(by_child, transforms, link, centers, bounds)
        base_centers = centers @ transforms[name][:3, :3].T + transforms[name][:3, 3]
        # Keep the original base bound, including its original radius reserve.
        bm = .005 + 2 * math.sin(.01 / 2) * (np.linalg.norm(base_centers, axis=1) + radii + jm)
        positions = base_centers @ context.base_rotation.T + start
        groups[name] = (positions, radii + jm + bm)
        raw_groups[name] = (base_centers, radii)
        margins[name] = {'joint_margin_m': jm, 'base_margin_m': bm}
        indices[name] = [count, count + len(centers)]
        count += len(centers)
    world_spheres = np.concatenate([np.column_stack(group) for group in groups.values()])
    owners = [name for name, group in groups.items() for _ in group[0]]
    nonfinger = np.asarray([name not in FINGER_LINKS for name in owners])
    binding = {
        'phase': PHASE, 'arm_q': q.tolist(), 'jaw_open_rad': float(jaw_open_rad),
        'base_start_world_m': start.tolist(), 'base_end_world_m': end.tolist(),
        'base_rotation_world': context.base_rotation.tolist(), 'budgets': budgets,
        'actual_state': actual_state, 'target_state_sha256': context.target_state_hash,
        'world_mesh_sha256': context.world_hash,
        'world_triangle_cover_sha256': hashlib.sha256(np.asarray(context.world.triangles, dtype='<f8').tobytes()).hexdigest(),
        'world_source_colliders_sha256': _json_sha(context.world_sources),
        'target_native_geometry_sha256': context.section.native_geometry_sha256,
        'robot_collision_coverage_sha256': _json_sha(context.coverage),
        'source_urdf_sha256': hashlib.sha256(context.geometry.urdf_path.read_bytes()).hexdigest(),
        'locked_joint_positions_sha256': context.locks_hash,
        'self_collision_ignore_sha256': _json_sha(context.ignores),
        'nominal_self_cover_sha256': hashlib.sha256(np.asarray(np.concatenate(
            [np.column_stack(group) for group in raw_groups.values()]), dtype='<f8').tobytes()).hexdigest(),
        'world_sphere_cover_sha256': hashlib.sha256(np.asarray(world_spheres, dtype='<f8').tobytes()).hexdigest(),
        'sphere_link_ownership_sha256': _json_sha(owners),
        'nonfinger_mask_sha256': hashlib.sha256(nonfinger.tobytes()).hexdigest(),
        'target_cube_triangle_cover_sha256': hashlib.sha256(b''.join(
            np.asarray(hull[0], dtype='<f8').tobytes() for hull in context.target_hulls)).hexdigest(),
        'robot_sphere_count': count, 'nonfinger_sphere_count': int(nonfinger.sum()),
        'target_piece_count': len(context.target_hulls), 'world_triangle_count': len(context.world.triangles),
        'finger_target_exempt_links': sorted(FINGER_LINKS), 'finger_world_exempt_links': [],
    }
    return {'schema_version': 1, 'phase': PHASE, 'context': context, 'transforms': transforms,
            'tree_by_child': by_child, 'joint_bounds': bounds, 'groups': groups,
            'raw_groups': raw_groups, 'margins': margins, 'sphere_link_indices': indices,
            'world_spheres_start': world_spheres, 'sphere_link_names': owners,
            'nonfinger_mask': nonfinger, 'translation_world_m': delta,
            'binding': binding, 'geometry_binding_sha256': _json_sha(binding)}


def _world_certificate(prepared):
    context, delta = prepared['context'], prepared['translation_world_m']
    world = context.world
    total, exact, best, critical = 0, 0, math.inf, None
    for name, (centers, radii) in prepared['groups'].items():
        whole_low = np.minimum(centers, centers + delta).min(0) - radii.max() - RESERVE_M
        whole_high = np.maximum(centers, centers + delta).max(0) + radii.max() + RESERVE_M
        keep = ((world.low <= whole_high) & (world.high >= whole_low)).all(1)
        triangles, lows, highs, ids = world.triangles[keep], world.low[keep], world.high[keep], np.flatnonzero(keep)
        # Keep the original sphere/triangle order and every original pair.
        # Only combine independent narrow-phase queries into bounded batches;
        # repeated tiny NumPy calls otherwise dominate the complete audit.
        for offset in range(0, len(centers), 64):
            starts, ends, paired_triangles, records = [], [], [], []
            for index in range(offset, min(offset + 64, len(centers))):
                start, radius = centers[index], radii[index]
                end = start + delta
                lower = np.linalg.norm(np.maximum(np.maximum(lows - np.maximum(start, end),
                                                            np.minimum(start, end) - highs), 0.), axis=1)
                possible = lower <= radius + RESERVE_M
                total += len(world.triangles)
                if not possible.any():
                    continue
                count = int(possible.sum())
                starts.append(np.broadcast_to(start, (count, 3)))
                ends.append(np.broadcast_to(end, (count, 3)))
                paired_triangles.append(triangles[possible])
                records.append((index, radius, ids[possible]))
            if not starts:
                continue
            distances, *_ = segment_triangle_distances(np.concatenate(starts), np.concatenate(ends),
                                                       np.concatenate(paired_triangles))
            exact += len(distances)
            cursor = 0
            for index, radius, triangle_ids in records:
                # Select minimum distance before subtracting the radius, as
                # before: rounded equal gaps must not change the first witness.
                count = len(triangle_ids)
                local = distances[cursor:cursor + count]
                cursor += count
                arg = int(local.argmin())
                gap = float(local[arg] - radius - RESERVE_M)
                if gap < best:
                    best = gap
                    critical = {'link': name, 'sphere_index': index,
                                'world_triangle_index': int(triangle_ids[arg])}
    return {'certified': best > 0, 'complete_pair_count': total, 'exact_triangle_pair_count': exact,
            'minimum_narrow_phase_gap_m': None if math.isinf(best) else best, 'critical': critical,
            'all_remaining_pairs': 'strict capsule-AABB lower-bound separation',
            'exempt_links': []}


def _target_certificate(prepared):
    context, delta = prepared['context'], prepared['translation_world_m']
    total, exact, best, critical = 0, 0, math.inf, None
    for name, (centers, radii) in prepared['groups'].items():
        if name in FINGER_LINKS:
            continue
        for piece_index, (triangles, equations, low, high, padding) in enumerate(context.target_hulls):
            if padding != 0:
                raise ValueError('Contact approach requires the original native cube padding already in vertices')
            total += len(centers)
            ends = centers + delta
            lower = np.linalg.norm(np.maximum(np.maximum(low - np.maximum(centers, ends),
                                                        np.minimum(centers, ends) - high), 0.), axis=1)
            for index in np.flatnonzero(lower <= radii + RESERVE_M):
                start, radius = centers[index], radii[index]
                end = start + delta
                inside = bool(np.all(equations[:, :3] @ start + equations[:, 3] <= 0) or
                              np.all(equations[:, :3] @ end + equations[:, 3] <= 0))
                distances, *_ = segment_triangle_distances(start, end, triangles)
                exact += len(distances)
                gap = -float(radius) if inside else float(distances.min() - radius - RESERVE_M)
                if gap < best:
                    best = gap
                    critical = {'link': name, 'sphere_index': int(index), 'native_piece': int(piece_index),
                                'inside_endpoint': inside}
    return {'certified': best > 0, 'complete_sphere_piece_pair_count': total,
            'exact_triangle_pair_count': exact,
            'minimum_narrow_phase_gap_m': None if math.isinf(best) else best, 'critical': critical,
            'all_remaining_pairs': 'strict capsule-AABB lower-bound separation',
            'exempt_links': sorted(FINGER_LINKS),
            'model': 'complete original separate native padded convex cubes; holes retained'}


def _self_certificate(prepared):
    context = prepared['context']
    names = list(context.arrays)
    best, critical, total = math.inf, None, 0
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if second in context.ignores.get(first, []) or first in context.ignores.get(second, []):
                continue
            a, ar = context.arrays[first]
            b, br = context.arrays[second]
            alink = 'so100_gripper' if first == 'x500_fixed_finger' else first
            blink = 'so100_gripper' if second == 'x500_fixed_finger' else second
            bchain = _chain(prepared['tree_by_child'], blink)
            common = next(link for link in _chain(prepared['tree_by_child'], alink) if link in bchain)
            am = joint_center_margin(prepared['tree_by_child'], prepared['transforms'], alink,
                                     a, prepared['joint_bounds'], stop=common)
            bm = joint_center_margin(prepared['tree_by_child'], prepared['transforms'], blink,
                                     b, prepared['joint_bounds'], stop=common)
            aa, bb = prepared['raw_groups'][first][0], prepared['raw_groups'][second][0]
            total += len(a) * len(b)
            for offset in range(0, len(aa), 64):
                distances = np.linalg.norm(aa[offset:offset + 64, None] - bb[None], axis=2)
                gaps = distances - ar[offset:offset + 64, None] - br[None] - am[offset:offset + 64, None] - bm[None] - RESERVE_M
                arg = np.unravel_index(int(gaps.argmin()), gaps.shape)
                value = float(gaps[arg])
                if value < best:
                    ai, bi = offset + arg[0], arg[1]
                    best = value
                    critical = {'links': [first, second], 'sphere_indices': [int(ai), int(bi)],
                                'common_rigid_ancestor': common,
                                'nominal_gap_m': float(distances[arg] - ar[ai] - br[bi]),
                                'relative_center_margin_m': [float(am[ai]), float(bm[bi])]}
    if not total:
        raise ValueError('Original complete self model must retain checked pairs')
    return {'certified': best > 0, 'complete_pair_count': total, 'minimum_gap_m': best,
            'critical': critical, 'model': 'original symmetric filters; exact common-ancestor cancellation and rigorous residual joint balls'}


def _native_receipt(prepared, self_pairs, receipt):
    if receipt is None:
        return False, 'Full native world/target/self endpoint receipt is required'
    binding = prepared['binding']
    required = {key: binding[key] for key in ('world_mesh_sha256', 'world_triangle_cover_sha256',
                'world_sphere_cover_sha256', 'nominal_self_cover_sha256',
                'sphere_link_ownership_sha256', 'nonfinger_mask_sha256',
                'target_cube_triangle_cover_sha256', 'robot_sphere_count', 'nonfinger_sphere_count', 'target_piece_count')}
    required.update(geometry_binding_sha256=prepared['geometry_binding_sha256'], phase=PHASE,
                    complete_self_pair_count=self_pairs, finger_world_included=True,
                    finger_target_exempt_only_contact_phase=True, native_sweep_steps=3)
    if not isinstance(receipt, dict) or any(type(receipt.get(key)) is not type(value) or receipt.get(key) != value
                                           for key, value in required.items()):
        return False, 'Native receipt differs from complete frozen contact approach geometry'
    for endpoint in ('start', 'end'):
        if not isinstance(receipt.get(endpoint), dict) or any(receipt[endpoint].get(key) is not True for key in
               ('robot_world_valid', 'nonfinger_target_valid', 'self_collision_valid')):
            return False, 'Native contact approach endpoint collision query failed'
    if not isinstance(receipt.get('swept'), dict) or any(receipt['swept'].get(key) is not True for key in
           ('robot_world_valid', 'nonfinger_target_valid')):
        return False, 'Native contact approach swept collision query failed'
    return True, None


def certify_contact_approach(prepared, *, native_queries=None):
    """Certify straight translation × the full original tracking error tube.

    CPU continuity uses exact segment/triangle distances, not time samples.
    A native receipt for all source-bound endpoint domains is independently
    mandatory for ``certified``; CPU-only evidence never authorizes execution.
    """
    if prepared.get('phase') != PHASE or prepared.get('geometry_binding_sha256') != _json_sha(prepared['binding']):
        raise ValueError('Contact approach phase or frozen binding is invalid')
    binding = prepared['binding']
    # Re-derive from original sources. A caller cannot mutate a group, ignore
    # mask, endpoint or triangle array while retaining a prior valid receipt.
    canonical = prepare_contact_approach(prepared['context'], arm_q=binding['arm_q'],
        jaw_open_rad=binding['jaw_open_rad'], base_start_world_m=binding['base_start_world_m'],
        base_end_world_m=binding['base_end_world_m'], budgets=binding['budgets'],
        actual_state=binding['actual_state'])
    if canonical['geometry_binding_sha256'] != prepared['geometry_binding_sha256']:
        raise ValueError('Frozen original contact approach geometry changed')
    for key in ('world_spheres_start', 'translation_world_m', 'nonfinger_mask', 'sphere_link_names'):
        if not np.array_equal(prepared[key], canonical[key]):
            raise ValueError('Frozen complete contact approach cover or translation changed')
    prepared = canonical
    audits = {'world': _world_certificate(prepared), 'nonfinger_target': _target_certificate(prepared),
              'self': _self_certificate(prepared)}
    geometry_ok = all(audit['certified'] for audit in audits.values())
    native_ok, native_error = _native_receipt(prepared, audits['self']['complete_pair_count'], native_queries)
    return {'schema_version': 1, 'phase': PHASE, 'continuous_geometry_certified': geometry_ok,
            'native_endpoints_certified': native_ok, 'certified': geometry_ok and native_ok,
            'native_error': native_error, 'geometry_binding_sha256': prepared['geometry_binding_sha256'],
            'binding': prepared['binding'], 'audits': audits, 'native_queries': native_queries,
            'physical_contact_verified': False, 'physical_grasp_verified': False,
            'limitations': ['No force closure, contact order, motor authority or payload attachment is inferred.',
                            'Physical executor must continuously enforce the frozen original tracking budgets.']}
