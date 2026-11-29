"""Full fixed-orientation-arc x vertical-departure CPU certificate.

Reuses every original prepared/source/contact/connected-patch validator. This
is a geometric contact-mode audit, not a controller, performed lift or grasp
acceptance. Surface migration is explicit and requires raw-plane and complete
arc proofs; every other pair remains strict whole-domain clear.
"""
import hashlib
import math
from pathlib import Path

import numpy as np

import x500_departure_distances as distances
import x500_departure_orientation as orientation
import x500_support_departure as support

SCHEMA = 'x500.directional_support_departure.audit.v2'


def _hash_source(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def _contact_match(contact, triangle_index, upward, projection, radius):
    offset = projection-contact['point']
    transverse = offset-upward*float(offset @ upward)
    reach = contact['footprint_radius_m']+radius+contact['position_budget_m']
    return (int(triangle_index) in contact['table_patch_triangles'] and
            float(upward @ contact['normal']) >= .99 and
            np.linalg.norm(transverse) <= reach)


def _initial_support_anchors(spheres, payload, contacts, triangles, upward, tolerance):
    """Sphere/contact identities come only from realR0 original-radius overlap."""
    anchors = {}
    tri_low, tri_high = triangles.min(axis=1), triangles.max(axis=1)
    for sphere_index in np.flatnonzero(payload):
        p, radius = spheres[sphere_index, :3], float(spheres[sphere_index, 3])
        by_contact = {}
        for contact_index, contact in enumerate(contacts):
            ids = np.array(sorted(contact['table_patch_triangles']), dtype=np.int64)
            lower = np.linalg.norm(np.maximum(tri_low[ids]-p, 0)+np.maximum(p-tri_high[ids], 0), axis=1)
            ids = ids[lower <= radius+tolerance]
            if not len(ids):
                continue
            distance2, projection = support.closest_points_on_triangles(p, triangles[ids])
            finite = np.sqrt(distance2) <= radius+tolerance
            matched = [int(index) for j, index in enumerate(ids) if finite[j]
                       and upward[index, 2] >= .99
                       and _contact_match(contact, index, upward[index], projection[j], radius)]
            if matched:
                by_contact[contact_index] = matched
        if by_contact:
            anchors[int(sphere_index)] = by_contact
    return anchors


def certify_directional_support_departure(prepared):
    """Certify whole SO3 arc x independent positive-Z interval, never a plan.

    Input validation reuses the existing complete original source and contact
    validators. Initial overlap identities use only the original realR0 cover.
    A new local facet can participate only for an already supported sphere and
    same fresh contact patch, with full original raw vertices and sphere-center
    whole-arc plane slopes and original contact-position residual proven.
    """
    (spheres, payload, vertices, faces, delta, contacts,
     mesh_sha, sphere_sha, target_sha) = support._prepare(prepared)
    state = prepared['actual_state']
    domain = prepared['orientation_domain']
    parameters = orientation.validate_departure_domain(domain, state['base_quaternion_wxyz'])
    native_binding = prepared['native_query_metadata']
    if (support._integer(native_binding.get('native_orientation_corner_count'), 'native orientation corners') != 2 or
            support._integer(native_binding.get('native_vertical_corner_count'), 'native vertical corners') != 2 or
            native_binding.get('orientation_domain_sha256') != support._json_sha(domain)):
        raise ValueError('Native corner queries must bind the same complete fixed orientation domain')
    initial_rotation = support._rotation(state['base_quaternion_wxyz'])
    final_rotation = support._rotation(domain['final_quaternion_wxyz'])
    base = np.asarray(state['base_position_world_m'], dtype=np.float64)
    centers_body = (spheres[:, :3]-base) @ initial_rotation
    rotated_endpoint = centers_body @ final_rotation.T+base
    chord = rotated_endpoint-spheres[:, :3]
    arc_reserve = np.array([orientation.rotational_chord_radius_bound(c, parameters) for c in centers_body])
    if not np.isfinite(arc_reserve).all() or np.any(arc_reserve < 0):
        raise ValueError('Whole-arc chord reserve must be finite and nonnegative')
    effective_radius = spheres[:, 3]+arc_reserve
    corners = np.stack((spheres[:, :3], rotated_endpoint,
                        spheres[:, :3]+delta, rotated_endpoint+delta))
    domain_low, domain_high = corners.min(axis=0), corners.max(axis=0)
    tolerance = support.NUMERICAL_TOLERANCE_M
    triangles = vertices[faces]
    patch_proofs = support._local_table_patches(contacts, triangles, faces, float(spheres[payload, 3].max()))
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    length = np.linalg.norm(normal, axis=1)
    upward = np.divide(normal, length[:, None], out=np.zeros_like(normal), where=length[:, None] > 0)
    initial_anchors = _initial_support_anchors(spheres, payload, contacts, triangles, upward, tolerance)
    raw_local = np.concatenate([np.asarray(piece, dtype=np.float64) for piece in prepared['native_target_pieces']])
    raw_world = (raw_local @ support._rotation(state['target_quaternion_wxyz']).T +
                 np.asarray(state['target_position_world_m']))
    raw_body = (raw_world-base) @ initial_rotation
    raw_plane_cache = {}
    tri_low, tri_high = triangles.min(axis=1), triangles.max(axis=1)
    overall_low = (domain_low-effective_radius[:, None]).min(axis=0)
    overall_high = (domain_high+effective_radius[:, None]).max(axis=0)
    box_distance = np.linalg.norm(np.maximum(tri_low-overall_high, 0)+
                                  np.maximum(overall_low-tri_high, 0), axis=1)
    globally_far = box_distance > tolerance
    relevant = np.flatnonzero(~globally_far)
    statistics = {'total_sphere_triangle_pairs': len(spheres)*len(faces),
                  'global_aabb_rejected_pairs': int(globally_far.sum())*len(spheres),
                  'sphere_domain_aabb_rejected_pairs': 0,
                  'exact_parallelogram_triangle_pairs': 0,
                  'strictly_clear_exact_pairs': 0,
                  'strictly_clear_analytic_plane_pairs': 0,
                  'certified_support_surface_pairs': 0,
                  'certified_surface_migration_pairs': 0,
                  'failed_pairs': 0}
    failures, proofs, required_raw_planes = [], [], {}
    minimum_non_support, minimum_signed_endpoint = math.inf, math.inf
    minimum_analytic_plane = math.inf
    analytic_plane_proofs = []
    native = prepared['native_query_metadata']
    for location, key in (('start', 'robot_world_valid'), ('start', 'self_collision_valid'),
                          ('end', 'world_valid'), ('end', 'self_collision_valid')):
        if native[location][key] is not True:
            failures.append({'reason': 'native validity failed', 'location': location, 'field': key})
    for sphere_index, sphere in enumerate(spheres):
        p, original_radius = sphere[:3], float(sphere[3])
        radius = float(effective_radius[sphere_index])
        lower = np.linalg.norm(np.maximum(tri_low[relevant]-domain_high[sphere_index], 0)+
                               np.maximum(domain_low[sphere_index]-tri_high[relevant], 0), axis=1)
        near = lower <= radius+tolerance
        statistics['sphere_domain_aabb_rejected_pairs'] += int((~near).sum())
        ids = relevant[near]
        if not len(ids):
            continue
        exact = distances.parallelogram_triangle_distances(p, chord[sphere_index], delta, triangles[ids])
        initial2, initial_projection = support.closest_points_on_triangles(p, triangles[ids])
        initial_distance = np.sqrt(initial2)
        statistics['exact_parallelogram_triangle_pairs'] += len(ids)
        gaps = exact-radius-tolerance
        for j, triangle_index in enumerate(ids):
            if gaps[j] > 0:
                statistics['strictly_clear_exact_pairs'] += 1
                minimum_non_support = min(minimum_non_support, float(gaps[j]))
                continue
            # The chord tube may overlap while the true arc remains strictly
            # on one side of the entire triangle plane. Use the original full
            # radius, exact closed-arc extrema and unchanged numeric reserve.
            # This proof applies to any sphere and grants no support exception.
            n = upward[triangle_index]
            if length[triangle_index] > 0:
                plane = orientation.full_arc_vertical_plane_clearance(
                    centers_body[sphere_index], initial_rotation.T @ n,
                    float((base-triangles[triangle_index, 0]) @ n),
                    original_radius, parameters, float(delta @ n))
                lower = plane['minimum_signed_clearance_m']-tolerance
                if lower > 0:
                    statistics['strictly_clear_analytic_plane_pairs'] += 1
                    minimum_analytic_plane = min(minimum_analytic_plane, lower)
                    analytic_plane_proofs.append({
                        'sphere_index': sphere_index, 'triangle_index': int(triangle_index),
                        'proof_kind': 'strict_full_true_arc_x_Z_plane_separation_no_support_exemption',
                        'complete_original_world_radius_m': original_radius,
                        'normal_world': n.tolist(),
                        'plane_point_world_m': triangles[triangle_index, 0].tolist(),
                        'clearance_lower_after_original_reserve_m': lower, **plane})
                    continue
            reason = 'non-support pair is not strictly clear over the complete orientation x Z domain'
            proof = None
            n = upward[triangle_index]
            anchors = initial_anchors.get(sphere_index, {}) if payload[sphere_index] else {}
            if anchors and n[2] >= .99:
                for contact_index, anchor_faces in anchors.items():
                    contact = contacts[contact_index]
                    if not _contact_match(contact, triangle_index, n, initial_projection[j], original_radius):
                        continue
                    # Orthogonal projection onto a planar closed triangle is
                    # 1-Lipschitz in face-tangent coordinates. Its composition
                    # with the face-plane projection bounds the closest-point
                    # shift over the entire convex chord x Z domain, plus the
                    # full-arc chord remainder. Do not enlarge native reach.
                    offset = initial_projection[j]-contact['point']
                    initial_transverse = float(np.linalg.norm(offset-n*float(offset @ n)))
                    displacements = np.array([np.zeros(3), chord[sphere_index],
                                              delta, chord[sphere_index]+delta])
                    tangent = displacements-(displacements @ n)[:, None]*n
                    shift_bound = float(np.linalg.norm(tangent, axis=1).max())+float(arc_reserve[sphere_index])
                    unchanged_reach = contact['footprint_radius_m']+original_radius+contact['position_budget_m']
                    reach_margin = unchanged_reach-initial_transverse-shift_bound-tolerance
                    if reach_margin < 0:
                        reason = 'whole orientation x Z closest-point domain exceeds unchanged native local support reach'
                        continue
                    if int(triangle_index) not in raw_plane_cache:
                        normal_body = initial_rotation.T @ n
                        raw_initial = float(((raw_world-triangles[triangle_index, 0]) @ n).min())
                        raw_slopes = orientation.minimum_geodesic_plane_slope(raw_body, normal_body, parameters)
                        raw_plane_cache[int(triangle_index)] = (raw_initial, float(np.min(raw_slopes)), normal_body)
                    raw_initial, raw_min_slope, normal_body = raw_plane_cache[int(triangle_index)]
                    centre_min_slope = float(orientation.minimum_geodesic_plane_slope(
                        centers_body[sphere_index:sphere_index+1], normal_body, parameters)[0])
                    rotating = parameters['angle_rad'] > 0
                    slope_ok = ((raw_min_slope-tolerance > 0 and centre_min_slope-tolerance > 0)
                                if rotating else raw_min_slope == 0 and centre_min_slope == 0)
                    raw_limit = -contact['position_budget_m']-tolerance
                    signed_initial = float((p-triangles[triangle_index, 0]) @ n)-radius
                    signed_endpoint = (min(float((p-triangles[triangle_index, 0]) @ n),
                                           float((rotated_endpoint[sphere_index]-triangles[triangle_index, 0]) @ n))
                                       -radius+float(delta @ n)-tolerance)
                    z_increase = float(delta @ n)
                    if raw_initial < raw_limit:
                        reason = 'full original raw target exceeds the bound on its initial support-plane contact residual'
                    elif not slope_ok:
                        reason = 'full raw target or complete sphere center is not strictly nondecreasing over the whole rotation arc'
                    elif z_increase <= tolerance:
                        reason = 'support plane lacks strict positive Z clearance increase'
                    elif signed_endpoint <= 0:
                        reason = 'complete orientation-domain endpoint does not wholly clear the original support plane'
                    else:
                        migration = initial_distance[j] > original_radius+tolerance
                        proof = {'sphere_index': sphere_index, 'triangle_index': int(triangle_index),
                            'proof_kind': 'initial_supported_sphere_same_fresh_patch_directional_surface_exit',
                            'surface_migration': bool(migration),
                            'initial_finite_triangle_overlap': not bool(migration),
                            'initial_signed_plane_clearance_lower_bound_m': signed_initial-tolerance,
                            'endpoint_signed_plane_clearance_lower_bound_m': signed_endpoint,
                            'Z_signed_clearance_increase_m': z_increase,
                            'minimum_sphere_center_arc_plane_slope_m_per_fraction': centre_min_slope,
                            'minimum_all_raw_vertex_arc_plane_slope_m_per_fraction': raw_min_slope,
                            'minimum_initial_raw_vertex_signed_plane_m': raw_initial,
                            'original_raw_vertex_count': len(raw_local),
                            'required_runtime_min_raw_vertex_plane_m': raw_limit,
                            'actual_contact_position_budget_m': contact['position_budget_m'],
                            'normal_world_toward_payload': n.tolist(),
                            'plane_point_world_m': triangles[triangle_index, 0].tolist(),
                            'actual_support_pair_index': contact['pair_index'],
                            'actual_support_contact_index': contact['contact_index'],
                            'initial_actual_R0_original_radius_anchor_triangle_indices': anchor_faces,
                            'original_radius_with_all_tracking_budgets_m': original_radius,
                            'whole_arc_center_chord_reserve_m': float(arc_reserve[sphere_index]),
                            'domain_effective_radius_m': radius,
                            'initial_closest_point_transverse_distance_m': initial_transverse,
                            'whole_domain_projection_shift_upper_bound_m': shift_bound,
                            'whole_domain_closest_point_transverse_distance_upper_bound_m': initial_transverse+shift_bound,
                            'unchanged_native_local_reach_m': unchanged_reach,
                            'whole_domain_local_reach_margin_after_reserve_m': reach_margin,
                            'whole_domain_local_reach_proof': 'Projection onto a closed convex triangle is nonexpansive in its face plane. The maximum tangent displacement of the four chord-Z corners plus the arc reserve bounds all closest-point movement. Initial transverse distance plus this bound remains within unchanged native-footprint/original-radius/contact-budget reach.',
                            'proof': 'This complete sphere initially overlaps an original face of this exact fresh local connected support patch at realR0. Only same-patch facets with unchanged normal/reach may migrate. All original raw vertices obey the initial contact residual bound and have strictly positive whole-arc plane slopes (zero for a zero arc), as does this sphere center. The full independent orientation x Z domain has a strictly increasing Z signed plane lower bound and a globally separated end. No unsigned-distance or actual-time penetration monotonicity is claimed.'}
                        required_raw_planes[int(triangle_index)] = {'triangle_index': int(triangle_index),
                            'normal_world_toward_payload': n.tolist(),
                            'plane_point_world_m': triangles[triangle_index, 0].tolist(),
                            'minimum_raw_signed_plane_required_m': raw_limit,
                            'original_contact_position_budget_m': contact['position_budget_m'],
                            'original_raw_vertex_count': len(raw_local),
                            'native_target_geometry_sha256': target_sha}
                        break
            if proof is not None:
                proofs.append(proof)
                statistics['certified_support_surface_pairs'] += 1
                statistics['certified_surface_migration_pairs'] += int(proof['surface_migration'])
                minimum_signed_endpoint = min(minimum_signed_endpoint, proof['endpoint_signed_plane_clearance_lower_bound_m'])
                continue
            statistics['failed_pairs'] += 1
            if len(failures) < 32:
                failures.append({'reason': reason, 'sphere_index': sphere_index,
                                 'link': prepared['sphere_link_names'][sphere_index],
                                 'triangle_index': int(triangle_index),
                                 'whole_domain_clearance_lower_bound_m': float(gaps[j]),
                                 'actual_R0_original_radius_initial_clearance_m': float(initial_distance[j]-original_radius),
                                 'initial_supported_contact_anchor_count': len(anchors)})
    accounted = sum(statistics[k] for k in ('global_aabb_rejected_pairs', 'sphere_domain_aabb_rejected_pairs',
                                           'exact_parallelogram_triangle_pairs'))
    if accounted != statistics['total_sphere_triangle_pairs']:
        raise RuntimeError('Complete orientation-domain sphere/triangle accounting did not close')
    if statistics['exact_parallelogram_triangle_pairs'] != sum(statistics[k] for k in
            ('strictly_clear_exact_pairs', 'strictly_clear_analytic_plane_pairs',
             'certified_support_surface_pairs', 'failed_pairs')):
        raise RuntimeError('Exact orientation-domain pair accounting did not close')
    if not statistics['certified_support_surface_pairs']:
        failures.append({'reason': 'no initial-supported local payload sphere was discharged'})
    return {'schema': SCHEMA, 'audit_certified': not failures,
        'status': 'audit_certified' if not failures else 'audit_rejected',
        'motion_plan_success': False, 'fixed_actual_joints': True,
        'translation_world_m': delta.tolist(), 'numerical_tolerance_m': tolerance,
        'orientation_domain': support._serial(domain), 'arc_parameters': parameters,
        'domain_type': 'fixed_shortest_SO3_arc_x_independent_vertical_interval',
        'robot_spheres': int((~payload).sum()), 'payload_spheres': int(payload.sum()),
        'scene_vertices': len(vertices), 'scene_triangles': len(faces),
        'pair_accounting': statistics, 'support_surface_pair_proofs': proofs,
        'strict_full_true_arc_plane_proofs': analytic_plane_proofs,
        'minimum_analytic_plane_gap_lower_m': None if math.isinf(minimum_analytic_plane) else minimum_analytic_plane,
        'minimum_non_support_clearance_lower_bound_m': None if math.isinf(min(minimum_non_support, minimum_analytic_plane)) else min(minimum_non_support, minimum_analytic_plane),
        'actual_local_table_patch_proofs': patch_proofs,
        'initial_supported_payload_sphere_count': len(initial_anchors),
        'required_runtime_raw_support_plane_guards': list(required_raw_planes.values()),
        'supported_surface_planes': [{'triangle_index': plane['triangle_index'],
            'point_world_m': plane['plane_point_world_m'],
            'normal_world': plane['normal_world_toward_payload'],
            'maximum_raw_penetration_m': plane['original_contact_position_budget_m']}
            for plane in required_raw_planes.values()],
        'minimum_exact_non_support_clearance_lower_bound_m': None if math.isinf(minimum_non_support) else minimum_non_support,
        'minimum_signed_support_endpoint_clearance_lower_bound_m': None if math.isinf(minimum_signed_endpoint) else minimum_signed_endpoint,
        'failures': failures, 'actual_state': support._serial(state),
        'budget_metadata': support._serial(prepared['budget_metadata']),
        'geometry_provenance': support._serial(prepared['geometry_provenance']),
        'arc_reserves_sha256': hashlib.sha256(arc_reserve.astype('<f8').tobytes()).hexdigest(),
        'geometry_source_hashes': {'scene_mesh_sha256': mesh_sha,
            'world_source_colliders_sha256': support._json_sha(support.validated_world_colliders(prepared['world_mesh'])),
            'world_sphere_cover_sha256': sphere_sha, 'native_target_geometry_sha256': target_sha,
            'original_raw_native_vertices_sha256': hashlib.sha256(raw_local.astype('<f8').tobytes()).hexdigest(),
            'request_geometry_sha256': support._json_sha(prepared['request_geometry']),
            'fresh_support_contacts_sha256': support._json_sha(prepared['support_contacts']),
            'payload_transfer_sha256': support._json_sha(prepared['payload_transfer']),
            'native_endpoint_query_sha256': support._json_sha(native),
            'orientation_domain_sha256': support._json_sha(domain)},
        'certificate_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'helper_source_sha256': {'original_support': _hash_source(support),
            'complete_domain_distances': _hash_source(distances), 'fixed_arc_math': _hash_source(orientation)},
        'sampled_sweep_certifies_continuity': False,
        'proof_method': 'Complete 2D parallelogram/triangle distance with unchanged original budgets plus rigorous arc chord reserve, or strict plane separation using exact whole-arc extrema and independent Z endpoints with the original full radius and numerical reserve. Only initial-supported same-local-patch payload spheres may use raw-plane and whole-arc monotone surface migration proofs.',
        'scope': 'Geometry only. Actual executor must enforce fixed-arc residual0.01, position0.005, named/original joint budgets, payload0.005or0.01/0.03 and every original-raw-vertex support-plane guard each callback. Fresh true bilateral and physical80mm lift/release/hold are required separately. No orientation-writing or time-penetration monotonicity acceptance.'}
