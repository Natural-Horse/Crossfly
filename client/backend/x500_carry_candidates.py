"""Source-bound finite carry goals; CPU endpoints never certify arm motion."""
import copy
import itertools
import math
import xml.etree.ElementTree as ET

import numpy as np

from x500_carry_envelope import CarryEnvelope, flight_payload_cover, assisted_payload_cover
from x500_curobo_plan import validate_request, _original_link_transforms
from x500_grasp_candidates import _TriangleWorld, GraspCandidateContext, _vector
from x500_grasp_geometry import quaternion_rotation_xyzw, _origin
from x500_so100_robot import ARM_JOINT_NAMES, CARRY_FOLDED
from x500_support_departure import _json_sha


PAYLOAD = 'x500_carried_payload'


def candidate_pool(limits, current, explicit=None):
    """A bounded original-limit grid, plus current and robot nominal poses."""
    pool = [current, np.asarray(CARRY_FOLDED)]
    pool.extend((_vector(q, 5, 'carry candidate') for q in explicit) if explicit is not None
                else (np.asarray(q) for q in itertools.product(
                    *(np.linspace(low, high, 3) for low, high in limits))))
    unique = {}
    for q in pool:
        q = _vector(q, 5, 'carry candidate')
        if np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1]):
            unique[tuple(q)] = q
    return sorted(unique.values(), key=lambda q: (float(np.linalg.norm(q-current)), tuple(q)))


class _SearchBudgetExhausted(Exception):
    pass


def _bounded_constrained_search(limits, current, evaluate, *, maximum_evaluations=1600,
                                maximum_starts=8):
    """One finite two-stage signed max-min proposal schedule, never a gate.

    Half of the post-seed budget explores every original-limit start. The
    remaining budget restarts the same solver at the two strongest distinct
    visited endpoints. Cache hits participate in that selection. No solver
    state is resumed; only independently evaluated q is reused as a proposal.
    """
    from scipy.optimize import minimize
    if (isinstance(maximum_evaluations, bool) or not isinstance(maximum_evaluations, int)
            or not 245 <= maximum_evaluations <= 1600):
        raise ValueError('Finite constrained search requires 245..1600 evaluations')
    if (isinstance(maximum_starts, bool) or not isinstance(maximum_starts, int)
            or not 1 <= maximum_starts <= 8):
        raise ValueError('Finite constrained search requires 1..8 starts')
    raw_limits = np.asarray(limits, dtype=object)
    if raw_limits.shape != (5, 2):
        raise ValueError('Original carry joint limits must have shape (5,2)')
    limits = _vector(raw_limits.reshape(-1).tolist(), 10,
                     'original carry joint limits').reshape(5, 2)
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError('Original carry joint limits must have positive spans')
    current = _vector(current, 5, 'actual current carry joints')
    if np.any(current < limits[:, 0]) or np.any(current > limits[:, 1]):
        raise ValueError('Actual current carry joints exceed original limits')
    cache, records, reports = {}, [], []
    phase_limit = maximum_evaluations
    pool = candidate_pool(limits, current)
    active_run = None
    exploration_budget = exploration_used = refinement_budget = 0

    def score(key):
        return cache[key]['constraint_violation_m'], key

    def get(q):
        q = _vector(q, 5, 'optimized carry candidate')
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError('Optimized carry candidate exceeds original limits')
        key = tuple(float(v) for v in q)
        hit = key in cache
        if not hit:
            if len(cache) >= phase_limit:
                raise _SearchBudgetExhausted()
            record = evaluate(q)
            slacks = record['constraint_slacks_m']
            if not isinstance(slacks, (list, tuple, np.ndarray)) or not len(slacks):
                raise ValueError('Complete original endpoint constraint slacks are required')
            slacks = _vector(slacks, len(slacks), 'complete carry constraint slacks')
            # Epigraph t is absent from endpoint qualification and cache key.
            record['constraint_violation_m'] = float(-slacks.min())
            cache[key] = record
            records.append(record)
        if active_run is not None:
            active_run['visited'].add(key)
            active_run['cache_hit_calls'] += int(hit)
            if active_run['best'] is None or score(key) < score(active_run['best']):
                active_run['best'] = key
        return cache[key]

    def audit(seed_early=False):
        exploration = [r for r in reports if r['stage'] == 'exploration']
        refinement = [r for r in reports if r['stage'] == 'refinement']
        def completed(rows):
            return sum(not r.get('local_unique_budget_exhausted', False) for r in rows)
        return {'strategy': 'unified original-limit half-explore top-two-restart signed max-min search',
            'maximum_endpoint_evaluations': maximum_evaluations,
            'endpoint_evaluations': len(cache), 'maximum_local_starts': maximum_starts,
            'started_local_starts': len(exploration), 'attempted_local_starts': len(exploration),
            'distinct_local_start_count': len(exploration),
            'completed_local_starts': completed(exploration),
            'budget_exhausted_start_count': len(exploration)-completed(exploration),
            'attempted_refinement_runs': len(refinement),
            'completed_refinement_runs': completed(refinement),
            'budget_exhausted_refinement_count': len(refinement)-completed(refinement),
            'total_optimizer_runs': len(reports),
            'exploration_budget_unique_endpoints': exploration_budget,
            'exploration_unique_endpoints': exploration_used,
            'refinement_budget_unique_endpoints': refinement_budget,
            'refinement_unique_endpoints': sum(r['used_unique_endpoints'] for r in refinement),
            'budget_exhausted': len(cache) >= maximum_evaluations,
            'seed_feasible_early_stop': seed_early, 'solver_reports': reports,
            'seed_pool_count': len(pool),
            'constraint_units': 'metres; flight radius, complete self and world clearance only',
            'epigraph_scope': 'signed proposal variable only; original endpoint slacks qualify goals',
            'goal_objective': 'maximize the minimum complete original endpoint constraint slack',
            'refinement_scope': 'same solver restarted at actual visited q, including cache hits; no resumed solver state',
            'callback_extension': 'objective and constraints evaluate the same Euclidean original-box projection; raw final solver q remains strictly checked',
            'failure_scope': 'finite constrained search only, never global unreachability'}

    initial = [current, np.asarray(CARRY_FOLDED, dtype=float)]
    for q in initial:
        if np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1]):
            get(q)
    if any(record['constraint_violation_m'] <= 0 for record in records):
        return records, audit(seed_early=True)
    for q in pool:
        get(q)
    span = limits[:, 1]-limits[:, 0]
    starts = [current]
    nominal = np.asarray(CARRY_FOLDED, dtype=float)
    if (maximum_starts > 1 and np.all(nominal >= limits[:, 0])
            and np.all(nominal <= limits[:, 1]) and not np.array_equal(nominal, current)):
        starts.append(nominal)
    ranked = sorted(pool, key=lambda q: (get(q)['constraint_violation_m'],
                                        float(np.linalg.norm(q-current)), tuple(q)))
    for q in ranked:
        if len(starts) >= maximum_starts:
            break
        if all(np.linalg.norm((q-other)/span) >= .25 for other in starts):
            starts.append(q)

    def run(q, allocation, stage, source_index):
        nonlocal phase_limit, active_run
        before = len(cache)
        phase_limit = before+allocation
        active_run = {'visited': set(), 'best': None, 'cache_hit_calls': 0}
        report = {'stage': stage, 'source_start_index': source_index,
                  'start_q': q.tolist(), 'allocated_unique_endpoints': allocation,
                  'projected_callback_calls': 0, 'maximum_callback_bound_excess_rad': 0.0}
        def proposal(point):
            return _vector(point, 6, 'signed carry epigraph proposal')
        def callback_proposal(point):
            point = proposal(point)
            # SLSQP's constraint callback may receive an iterate outside its
            # bounds by an ULP although its objective is internally clipped.
            # Extend BOTH callbacks by the same explicit box projection. The
            # strict oracle evaluates only this independently bounded proposal;
            # it never evaluates or qualifies the out-of-bounds raw iterate.
            bounded = np.clip(point[:5], limits[:, 0], limits[:, 1])
            excess = float(np.max(np.abs(point[:5]-bounded)))
            if excess:
                report['projected_callback_calls'] += 1
                report['maximum_callback_bound_excess_rad'] = max(
                    report['maximum_callback_bound_excess_rad'], excess)
            return bounded, float(point[5])
        def objective(point):
            bounded, epigraph = callback_proposal(point)
            get(bounded)
            return epigraph
        def constraints(point):
            bounded, epigraph = callback_proposal(point)
            return np.asarray(get(bounded)['constraint_slacks_m'])+epigraph
        try:
            initial_proposal = np.r_[q, get(q)['constraint_violation_m']]
            result = minimize(objective, initial_proposal, method='SLSQP',
                bounds=np.vstack([limits, [-np.inf, np.inf]]),
                constraints={'type': 'ineq', 'fun': constraints},
                options={'maxiter': 100, 'ftol': 1e-10, 'eps': 1e-5})
            final = proposal(result.x)
            final_bounded = bool(np.all(final[:5] >= limits[:, 0])
                                 and np.all(final[:5] <= limits[:, 1]))
            if final_bounded:
                get(final[:5])
            else:
                # Do not project or authorize a solver result. Previously
                # visited, strictly evaluated proposals remain eligible under
                # their original complete endpoint gates.
                report.update(raw_final_goal_q=final[:5].tolist(),
                              raw_final_rejected_reason='raw solver result exceeds original limits')
            report.update(solver_success=bool(result.success) and final_bounded,
                          raw_final_within_original_limits=final_bounded, message=str(result.message),
                          iterations=int(result.nit))
        except _SearchBudgetExhausted:
            report['local_unique_budget_exhausted'] = True
        best = active_run['best']
        report.update(used_unique_endpoints=len(cache)-before,
                      visited_distinct_endpoint_count=len(active_run['visited']),
                      cache_hit_calls=active_run['cache_hit_calls'],
                      best_visited_goal_q=list(best),
                      best_visited_minimum_constraint_slack_m=-cache[best]['constraint_violation_m'])
        active_run = None
        reports.append(report)
        return best

    seed_count = len(cache)
    exploration_budget = (maximum_evaluations-seed_count)//2
    exploration_end = seed_count+exploration_budget
    visited_best = []
    for index, q in enumerate(starts):
        allocation = (exploration_end-len(cache))//(len(starts)-index)
        visited_best.append((run(q, allocation, 'exploration', index), index))
    exploration_used = len(cache)-seed_count
    refinement_budget = maximum_evaluations-len(cache)
    refinement_seeds = []
    for key, index in sorted(visited_best, key=lambda item: (*score(item[0]), item[1])):
        if all(key != other[0] for other in refinement_seeds):
            refinement_seeds.append((key, index))
        if len(refinement_seeds) == 2:
            break
    for index, (key, source_index) in enumerate(refinement_seeds):
        allocation = (maximum_evaluations-len(cache))//(len(refinement_seeds)-index)
        run(np.asarray(key), allocation, 'refinement', source_index)
    return records, audit()


def _payload_com_in_tool(reference):
    target, jaw = reference['target'], reference['jaw']
    return quaternion_rotation_xyzw(jaw['quaternion_xyzw']).T @ (
        quaternion_rotation_xyzw(target['quaternion_xyzw']) @
        _vector(target['com_body_m'], 3, 'payload COM') +
        _vector(target['position_world_m'], 3, 'payload position') -
        _vector(jaw['position_world_m'], 3, 'jaw position'))


def gravity_torques(tree, transforms, properties, payload_mass, payload_com_tool,
                    base_rotation, tool_frame):
    """Actual cooked mass/COM; the same captured payload follows candidate FK."""
    payload_com = base_rotation @ (transforms[tool_frame][:3, :3] @ payload_com_tool +
                                  transforms[tool_frame][:3, 3])
    result = {}
    joints = tree.findall('joint')
    by_name = {joint.get('name'): joint for joint in joints}
    for name in ARM_JOINT_NAMES:
        joint = by_name[name]
        members = {joint.find('child').get('link')}
        while True:
            added = {j.find('child').get('link') for j in joints
                     if j.find('parent').get('link') in members}-members
            if not added:
                break
            members.update(added)
        frame = transforms[joint.find('parent').get('link')] @ _origin(joint)
        origin = base_rotation @ frame[:3, 3]
        axis = base_rotation @ frame[:3, :3] @ np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        moment = np.cross(payload_com-origin, [0., 0., -payload_mass*9.81])
        for link in members:
            if link in properties:
                mass, com = properties[link]
                world = base_rotation @ (transforms[link][:3, :3] @ com + transforms[link][:3, 3])
                moment += np.cross(world-origin, [0., 0., -mass*9.81])
        result[name] = float(axis @ moment)
    return result


def select_carry_candidates(request, *, base_position_world_m, base_quaternion_xyzw,
                            robot_body_properties, raw_payload_spheres, collision_radius_m,
                            candidate_arm_qs=None, maximum_candidates=8):
    """Return ordered CPU goals requiring original native and physical acceptance.

    Request must be an ordinary source-complete carrying request. No input is
    mutated. Search uses a bounded unique endpoint budget; qualified current
    or nominal seeds can stop early. Failure is finite search failure only,
    never global unreachability.
    """
    if isinstance(maximum_candidates, bool) or not isinstance(maximum_candidates, int) or not 1 <= maximum_candidates <= 8:
        raise ValueError('Carry goal count must be an integer in [1,8]')
    if isinstance(collision_radius_m, bool) or not math.isfinite(collision_radius_m) or collision_radius_m < .348:
        raise ValueError('Original navigation collision radius is required')
    model = validate_request(copy.deepcopy(request), require_segments=False)
    if PAYLOAD not in model['collision']:
        raise ValueError('Carry candidates require the actual captured payload')
    base = _vector(base_position_world_m, 3, 'actual base position')
    rotation = quaternion_rotation_xyzw(base_quaternion_xyzw)
    pose = request['world_mesh']['pose']
    if not (np.allclose(pose[:3], -rotation.T @ base, rtol=0, atol=1e-8) and
            np.allclose(quaternion_rotation_xyzw([*pose[4:], pose[3]]), rotation.T, rtol=0, atol=1e-8)):
        raise ValueError('Carry candidate frame differs from complete native world frame')
    tree = ET.parse(model['source_urdf']).getroot()
    margin = object.__new__(CarryEnvelope)
    margin.uncertainty = .02
    margin.by_child = {j.find('child').get('link'): j for j in tree.findall('joint')}
    reference = request['payload_spheres']['payload_transfer']['reference']
    target = reference['target']
    payload_mass = target['mass_kg']
    if isinstance(payload_mass, bool) or not math.isfinite(payload_mass) or payload_mass <= 0:
        raise ValueError('Actual captured payload mass is required')
    if len(raw_payload_spheres) != request['payload_spheres']['target_coverage']['total_spheres']:
        raise ValueError('All original payload spheres are required')
    # Verify that the supplied raw geometry reproduces the captured strict cover.
    transfer = request['payload_spheres']['payload_transfer']
    target_rotation = quaternion_rotation_xyzw(target['quaternion_xyzw'])
    jaw_rotation = quaternion_rotation_xyzw(reference['jaw']['quaternion_xyzw']).T
    translation = np.asarray(target['position_world_m'])-np.asarray(reference['jaw']['position_world_m'])
    com = _vector(target['com_body_m'], 3, 'payload body COM')
    strict = []
    for sphere in raw_payload_spheres:
        center = _vector(sphere['center'], 3, 'original payload center')
        radius = sphere['radius']
        if isinstance(radius, bool) or not math.isfinite(radius) or radius <= 0:
            raise ValueError('Original payload radius must be positive')
        reserve = transfer['maximum_relative_drift_m'] + 2*math.sin(transfer['maximum_relative_rotation_rad']/2)*(np.linalg.norm(center-com)+radius)
        strict.append([*(jaw_rotation @ (target_rotation @ center+translation)), radius+reserve])
    actual = [[*s['center'], s['radius']] for s in request['payload_spheres']['spheres']]
    if not np.allclose(strict, actual, rtol=0, atol=1e-12):
        raise ValueError('Raw payload does not reproduce the same frozen strict cover')
    # Explicit visual attachment keeps the same fixed-hand cover for arm motion
    # and flight; physical force closure retains its larger flight motion tube.
    flight = (assisted_payload_cover(raw_payload_spheres, reference)
              if transfer.get('assisted_attachment') is True
              else flight_payload_cover(raw_payload_spheres, reference))
    properties = {}
    if set(robot_body_properties) != set(request['collision_spheres']):
        raise ValueError('Actual cooked mass/COM must cover all original robot bodies')
    for link, item in robot_body_properties.items():
        mass = item['mass_kg']
        if isinstance(mass, bool) or not math.isfinite(mass) or mass <= 0:
            raise ValueError('Actual cooked robot mass is invalid')
        properties[link] = float(mass), _vector(item['com_body_m'], 3, 'robot COM')
    arrays = {name: (np.asarray([s['center'] for s in cover]), np.asarray([s['radius'] for s in cover]))
              for name, cover in model['collision'].items()}
    flight_array = (np.asarray([s['center'] for s in flight]), np.asarray([s['radius'] for s in flight]))
    joint_margins = {name: margin._joint_margin(request['tool_frame'] if name in ('x500_fixed_finger', PAYLOAD) else name, *array)
                     for name, array in arrays.items()}
    flight_margin = margin._joint_margin(request['tool_frame'], *flight_array)
    world = _TriangleWorld(request['world_mesh']['vertices'], request['world_mesh']['faces'])
    base_world_distance = world.point_distance(base)
    self_context = object.__new__(GraspCandidateContext)
    self_context.ignores = model['ignores']
    payload_com_tool = _payload_com_in_tool(reference)
    def evaluate(q):
        transforms = _original_link_transforms(tree, {**request['lock_joints'], **dict(zip(ARM_JOINT_NAMES, q))})
        transforms['x500_fixed_finger'] = transforms[request['tool_frame']]
        transforms[PAYLOAD] = transforms[request['tool_frame']]
        base_groups = {name: (centers @ transforms[name][:3, :3].T+transforms[name][:3, 3], radii)
                       for name, (centers, radii) in arrays.items()}
        fc, fr = flight_array
        flight_centers = fc @ transforms[PAYLOAD][:3, :3].T+transforms[PAYLOAD][:3, 3]
        bounds = {name: float((np.linalg.norm(centers, axis=1)+radii+joint_margins[name]).max())
                  for name, (centers, radii) in base_groups.items() if name != PAYLOAD}
        bounds[PAYLOAD] = float((np.linalg.norm(flight_centers, axis=1)+fr+flight_margin).max())
        critical = max(bounds, key=bounds.get)
        torque = gravity_torques(tree, transforms, properties, payload_mass,
                                payload_com_tool, rotation, request['tool_frame'])
        groups = {name: (centers @ rotation.T+base, radii) for name, (centers, radii) in base_groups.items()}
        # Early overlap witnesses cannot drive optimization: a later original
        # pair may be more deeply intersecting. Retain the full Cartesian min.
        self_gap, self_critical, pairs = self_context._self_clearance(groups, stop_on_collision=False)
        # Reverse triangle inequality: every original strict sphere lies in
        # the larger original flight envelope about this frozen actual base.
        # D(base, complete original mesh)-R is a rigorous all-pair bound.
        analytic_world_bound = base_world_distance-bounds[critical]
        if analytic_world_bound > 0:
            world_gap, world_critical = min(.05, analytic_world_bound), None
            world_method = 'complete mesh base-distance minus full flight radius'
        else:
            world_gap, world_critical = world.sphere_clearance(groups, stop_on_collision=False)
            world_method = 'complete original sphere-triangle minimum capped at .05m'

        violation = max(bounds[critical]-collision_radius_m, -self_gap, -world_gap)
        reason = None
        if bounds[critical] > collision_radius_m:
            reason = 'final flight envelope exceeds original navigation radius'
        elif self_gap < 0:
            reason = 'complete carried robot self collision'
        elif world_gap < 0:
            reason = 'complete carried robot world collision'
        return {'goal_q': q.tolist(), 'joint_move_norm_rad': float(np.linalg.norm(q-model['current_q'])),
                'required_flight_radius_m': bounds[critical], 'critical_envelope_link': critical,
                'self_clearance_lower_bound_m': self_gap, 'self_critical': self_critical,
                'self_pairs_tested': pairs, 'world_clearance_lower_bound_m': world_gap,
                'world_critical': world_critical, 'world_clearance_method': world_method, 'gravity_torque_nm': torque,
                'constraint_violation_m': float(violation),
                'constraint_slacks_m': [collision_radius_m-bounds[critical], self_gap, world_gap],
                'rejection_reason': reason}
    if candidate_arm_qs is None:
        records, search = _bounded_constrained_search(model['limits'][:, :2], model['current_q'], evaluate)
    else:
        pool = candidate_pool(model['limits'][:, :2], model['current_q'], candidate_arm_qs)
        records = [evaluate(q) for q in pool]
        search = {'strategy': 'explicit finite source-bound diagnostic pool',
                  'seed_pool_count': len(pool), 'endpoint_evaluations': len(records), 'budget_exhausted': False}
    failures, accepted = {}, []
    feasible = []
    for record in records:
        reason = record['rejection_reason']
        if reason:
            failures[reason] = failures.get(reason, 0)+1
        else:
            feasible.append(record)
    def goal_order(item):
        return (item['joint_move_norm_rad'], -min(item['constraint_slacks_m']), tuple(item['goal_q']))
    # Qualification retains all original geometric domains. Prefer shorter
    # joint motion before clearance for native path proposals; endpoint
    # distance alone never certifies the intervening trajectory.
    ordered = sorted(feasible, key=goal_order)
    for record in ordered:
        if any(np.linalg.norm(np.asarray(record['goal_q'])-other['goal_q']) < .01 for other in accepted):
            continue
        if len(accepted) < maximum_candidates:
            accepted.append({key: value for key, value in record.items() if key != 'rejection_reason'})
    best = min(records, key=lambda item: item['constraint_violation_m'])
    return {'candidates': accepted, 'audit': {
        'scope': 'finite nominal CPU endpoints; native continuous planning and actual physical carry required',
        'candidate_pool_count': search['seed_pool_count'], 'tested_candidate_count': len(records),
        'search_exhausted': not search.get('seed_feasible_early_stop', False), 'rejected_reasons': failures, 'constrained_search': search,
        'strictly_feasible_endpoint_evaluations': sum(record['rejection_reason'] is None for record in records),
        'native_goal_count': len(accepted), 'qualified_endpoint_count': len(feasible),
        'goal_order': 'shortest joint motion first, then greatest complete minimum constraint slack, then joint tuple',
        'goal_separation_search_only_rad': .01,
        'complete_world_mesh_distance_from_frozen_base_m': base_world_distance,
        'best_constraint_violation_m': best['constraint_violation_m'],
        'best_endpoint_required_flight_radius_m': best['required_flight_radius_m'],
        'best_endpoint_self_clearance_m': best['self_clearance_lower_bound_m'],
        'best_endpoint_goal_q': best['goal_q'], 'best_endpoint_self_critical': best['self_critical'],
        'best_endpoint_minimum_constraint_slack_m': min(best['constraint_slacks_m']),
        'collision_radius_m': float(collision_radius_m), 'joint_uncertainty_rad': .02,
        'joint_uncertainty_scope': 'final flight radius only; self/world use original nominal native planning domain',
        'gravity_torque_scope': 'actual-load static gravity information only; not endpoint qualification or search slack',
        'original_robot_sphere_count': model['original_sphere_count'],
        'payload_sphere_count': len(flight), 'world_triangle_count': len(world.triangles),
        'request_sha256': _json_sha(request), 'robot_properties_sha256': _json_sha(robot_body_properties),
        'raw_payload_sha256': _json_sha(raw_payload_spheres),
        'frozen_reference_sha256': _json_sha(reference),
        'self_collision_ignore': model['ignores']}}
