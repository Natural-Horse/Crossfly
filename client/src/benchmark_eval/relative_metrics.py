"""Evaluator-only spatial diagnostics for relative manipulation.

World transforms and object geometry belong in the evaluator's evidence file,
never in the tested policy request. Operation acknowledgements are not task SR.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def _vector(value, name, size=3):
    if (not isinstance(value, (list, tuple)) or len(value) != size
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        raise ValueError(f'{name} requires {size} finite numbers')
    return [float(x) for x in value]


def _world_point(matrix, point):
    if not isinstance(matrix, list) or len(matrix) != 4:
        raise ValueError('world_from_base requires a 4x4 rigid transform')
    rows = [_vector(row, 'world_from_base row', 4) for row in matrix]
    if any(abs(a-b) > 1e-6 for a, b in zip(rows[3], [0, 0, 0, 1])):
        raise ValueError('Invalid homogeneous transform last row')
    for i in range(3):
        for j in range(3):
            dot = sum(rows[k][i] * rows[k][j] for k in range(3))
            if abs(dot - float(i == j)) > 1e-5:
                raise ValueError('world_from_base rotation is not orthonormal')
    a, b, c = rows[:3]
    determinant = (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
                   + a[2]*(b[0]*c[1]-b[1]*c[0]))
    if abs(determinant - 1.) > 1e-5:
        raise ValueError('world_from_base rotation must be proper')
    p = _vector(point, 'predicted point')
    return [sum(row[i]*p[i] for i in range(3)) + row[3] for row in rows[:3]]


def _error(actual, target, actual_semantics, target_semantics):
    actual, target = _vector(actual, actual_semantics), _vector(target, target_semantics)
    delta = [a-b for a, b in zip(actual, target)]
    return {'actual_world_m': actual, 'target_world_m': target,
            'actual_semantics': actual_semantics, 'target_semantics': target_semantics,
            'delta_world_m': delta, 'l2_m': math.sqrt(sum(x*x for x in delta)),
            'xy_m': math.hypot(delta[0], delta[1]), 'z_signed_m': delta[2]}


def compute_relative_metrics(trajectory, client_result, evidence, *,
                             place_threshold_m=None, place_threshold_source=None,
                             navigation_diagnostics=None, released_xy_threshold_m=.5):
    """Compute diagnostics from explicit evaluator events, without origin aliases.

    ``evidence`` uses schema_version=1 and events with operation, stage,
    request_id, world_from_base and object fields. A completed object's
    placement_anchor_world_m, geometry_center_world_m and bottom_center_world_m
    remain distinct. Task success uses the user-defined assisted protocol:
    closed TCP within 3.5 cm of mesh center, both navigation legs completed,
    and released mesh center within 50 cm horizontally of the place annotation.
    The optional legacy anchor threshold remains an additional diagnostic.
    """
    if place_threshold_m is not None:
        if (isinstance(place_threshold_m, bool) or not isinstance(place_threshold_m, (int, float))
                or not math.isfinite(place_threshold_m) or place_threshold_m < 0
                or not isinstance(place_threshold_source, str) or not place_threshold_source.strip()):
            raise ValueError('A finite nonnegative place threshold requires its explicit source')
    elif place_threshold_source is not None:
        raise ValueError('Threshold source was supplied without a threshold')
    if not math.isfinite(released_xy_threshold_m) or released_xy_threshold_m<=0:
        raise ValueError('Positive finite released XY threshold required')
    result = {'schema_version': 1, 'evaluation_mode': 'relative_aerialmanipulation',
              'trajectory_id': trajectory.get('trajectory_id'),
              'ground_truth_access': 'evaluator_only',
              'history_mode': client_result.get('history_mode'),
              'privileged_history': client_result.get('privileged_history', False),
              'task_success': False,
              'task_success_reason': 'Requires 3.5 cm assisted grasp, completed navigation and 50 cm horizontal placement',
              'success_protocol': 'assisted_attached_tcp_le_3p5cm_released_xy_lt_50cm_v2',
              'navigation_scoring_version': 'first_MANIP_native_pose_v1',
              'success_thresholds_m': {'grasp_tcp_to_mesh_center_3d': .035,
                                       'released_mesh_center_to_place_gt_xy': .5},
              'grasp_success': False, 'navigation_success': False, 'placement_success': False,
              'physical_grasp_verified': False,
              'operation_completed': {'pick': False, 'place': False},
              'client_status': client_result.get('status'),
              'client_sequence_completed': client_result.get('manipulation_sequence_completed') is True,
              'pick': {}, 'place': {}, 'missing_evidence': []}
    result['success_thresholds_m']['released_mesh_center_to_place_gt_xy']=released_xy_threshold_m
    result['success_protocol']=f'assisted_3p5cm_released_xy_lt_{released_xy_threshold_m:g}m'
    result['task_success_reason']='Requires assisted grasp, navigation completion and released XY threshold'
    result['navigation_readiness'] = navigation_diagnostics
    result['pick_nav_sr'] = bool(navigation_diagnostics and navigation_diagnostics.get('pick_nav_sr') is True)
    result['pick_nav_irr'] = navigation_diagnostics.get('pick_nav_irr') if navigation_diagnostics else None
    result['place_nav_sr'] = bool(navigation_diagnostics and navigation_diagnostics.get('place_nav_sr') is True)
    result['navigation_geometry_success'] = bool(navigation_diagnostics and navigation_diagnostics.get('success') is True)
    if navigation_diagnostics is None:
        result['missing_evidence'].append('first_MANIP_navigation_snapshot')
    else:
        result['missing_evidence'].extend(navigation_diagnostics.get('missing_evidence', []))
    if client_result.get('scope') == 'nav':
        result['evaluation_mode'] = 'relative_navigation'
        result['success_protocol'] = 'first_MANIP_native_pose_v1'
        result['task_success_reason'] = 'Both navigation phases complete and pass first-MANIP position/height gates'
        result['client_sequence_completed'] = client_result.get('status') == 'navigation_routes_completed_without_manipulation'
        result['navigation_success'] = result['client_sequence_completed'] and result['navigation_geometry_success']
        result['task_success'] = result['navigation_success']
        result['grasp_success'] = None
        result['placement_success'] = None
        return result
    if evidence is None:
        result['missing_evidence'].append('runtime/aerialmanip_evidence.json')
        return result
    if evidence.get('schema_version') != 1 or not isinstance(evidence.get('events'), list):
        raise ValueError('Unsupported aerialmanip evaluator evidence schema')
    events = evidence['events']
    place_target = trajectory.get('targets', {}).get('place_target_position')
    if place_target is not None:
        place_target = _vector(place_target, 'trajectory.targets.place_target_position')
    else:
        result['missing_evidence'].append('trajectory.targets.place_target_position')
    for phase in ('pick', 'place'):
        operation = phase + '_base'
        receipt = client_result.get(phase, {})
        expected_id = receipt.get('request_id')
        matching = [e for e in events if e.get('operation') == operation]
        if expected_id is not None:
            matching = [e for e in matching if e.get('request_id') == expected_id]
        request_ids = {e.get('request_id') for e in matching}
        if len(request_ids) > 1:
            raise ValueError(f'Ambiguous {phase} attempts without a matching client receipt')
        requested = [e for e in matching if e.get('stage') == 'requested']
        completed = [e for e in matching if e.get('stage') == 'completed']
        if len(requested) > 1 or len(completed) > 1:
            raise ValueError(f'Duplicate evaluator {phase} event')
        result['operation_completed'][phase] = bool(completed)
        destination = result[phase]
        if requested:
            event = requested[0]
            destination['request_id'] = event.get('request_id')
            point = event.get('requested_tcp_base_m')
            client_point = client_result.get(phase + '_perception', {}).get('target_center_base_m')
            if point is not None and client_point is not None:
                if any(abs(a-b) > 1e-8 for a, b in zip(_vector(point, 'requested_tcp_base_m'),
                                                      _vector(client_point, 'client predicted point'))):
                    raise ValueError(f'{phase} evaluator request differs from the policy prediction')
            if point is None:
                result['missing_evidence'].append(f'{phase}.requested.requested_tcp_base_m')
            elif event.get('world_from_base') is None:
                result['missing_evidence'].append(f'{phase}.requested.world_from_base')
            else:
                predicted = _world_point(event['world_from_base'], point)
                destination['predicted_point_world_m'] = predicted
                obj = event.get('object', {})
                target = obj.get('geometry_center_world_m') if phase == 'pick' else place_target
                semantics = ('actual object geometry center at pick request' if phase == 'pick'
                             else 'trajectory.targets.place_target_position annotation anchor')
                if target is not None:
                    destination['prediction_error'] = _error(predicted, target,
                        'model predicted point transformed with measured request-time base pose', semantics)
                else:
                    result['missing_evidence'].append(f'{phase}.prediction_reference:{semantics}')
                if phase == 'pick' and event.get('tcp_world_m') is not None and target is not None:
                    destination['tcp_to_geometry_center_at_request'] = _error(event['tcp_world_m'], target,
                        'actual calibrated gripper TCP at pick request', semantics)
        else:
            result['missing_evidence'].append(f'{phase}.requested event')
        execution_stage = 'before_attachment' if phase == 'pick' else 'before_release'
        execution = [e for e in matching if e.get('stage') == execution_stage]
        if len(execution) > 1:
            raise ValueError(f'Duplicate evaluator {phase}.{execution_stage} event')
        if execution:
            execution_event = execution[0]
            actual_tcp = execution_event.get('tcp_world_m')
            original_prediction = destination.get('predicted_point_world_m')
            if actual_tcp is not None and original_prediction is not None:
                destination['tcp_execution_error'] = _error(actual_tcp, original_prediction,
                    f'actual calibrated gripper TCP at {execution_stage}',
                    'original model predicted point in world at request, before base approach')
            elif completed:
                result['missing_evidence'].append(
                    f'{phase}.{execution_stage} actual TCP and original requested prediction')
            if phase == 'pick':
                center = execution_event.get('object', {}).get('geometry_center_world_m')
                if actual_tcp is not None and center is not None:
                    destination['tcp_to_geometry_center_before_attachment'] = _error(
                        actual_tcp, center, 'actual calibrated gripper TCP before attachment',
                        'actual object geometry center before attachment')
                elif completed:
                    result['missing_evidence'].append(
                        'pick.before_attachment actual TCP and object geometry center')
        elif completed:
            result['missing_evidence'].append(f'{phase}.{execution_stage} event')
        if completed:
            event = completed[0]
            obj = event.get('object', {})
            if phase == 'pick':
                if obj.get('geometry_center_world_m') is not None and event.get('tcp_world_m') is not None:
                    destination['tcp_to_geometry_center_at_completion'] = _error(event['tcp_world_m'],
                        obj['geometry_center_world_m'], 'actual calibrated gripper TCP at pick completion',
                        'actual object geometry center at pick completion')
                else:
                    result['missing_evidence'].append('pick.completed actual TCP and object geometry center')
            elif place_target is not None:
                refs = {'placement_anchor_world_m': 'actual object placement anchor',
                        'geometry_center_world_m': 'actual object geometry center',
                        'bottom_center_world_m': 'actual object bottom center',
                        'rigid_body_origin_world_m': 'actual rigid body origin',
                        'root_origin_world_m': 'actual USD object root origin'}
                for field, meaning in refs.items():
                    if obj.get(field) is not None:
                        destination[field[:-len('_world_m')] + '_error'] = _error(obj[field],
                            place_target, meaning, 'trajectory.targets.place_target_position annotation anchor')
                if not any(obj.get(field) is not None for field in refs):
                    result['missing_evidence'].append('place.completed actual object position reference')
                anchor_error = destination.get('placement_anchor_error')
                if place_threshold_m is not None and anchor_error is not None:
                    destination['explicit_anchor_distance_condition'] = {
                        'threshold_m': float(place_threshold_m), 'source': place_threshold_source,
                        'within_threshold': anchor_error['l2_m'] <= place_threshold_m,
                        'is_task_success': False}
        else:
            result['missing_evidence'].append(f'{phase}.completed event')
    grasp_error = result['pick'].get('tcp_to_geometry_center_before_attachment')
    pick_id = client_result.get('pick', {}).get('request_id')
    attachments = [e for e in events if e.get('operation') == 'pick_base'
                   and e.get('stage') == 'after_attachment'
                   and (pick_id is None or e.get('request_id') == pick_id)]
    if len(attachments) > 1:
        raise ValueError('Ambiguous pick after_attachment events')
    attached = bool(attachments and attachments[0].get('object', {}).get('attached') is True)
    result['grasp_success'] = bool(grasp_error and grasp_error['l2_m'] <= .035 and attached)
    # The client reaches its terminal sequence only after both navigation legs
    # transition to MANIP and the pick/place operations complete.
    result['navigation_success'] = result['client_sequence_completed'] and result['navigation_geometry_success']
    result['navigation_success_source'] = 'first MANIP per-phase position/height gate AND client.manipulation_sequence_completed'
    place_id = client_result.get('place', {}).get('request_id')
    releases = [e for e in events if e.get('operation') == 'place_base'
                and e.get('stage') == 'after_release'
                and (place_id is None or e.get('request_id') == place_id)]
    if len(releases) > 1:
        raise ValueError('Ambiguous place after_release events')
    if releases and place_target is not None:
        obj = releases[0].get('object', {})
        center = obj.get('geometry_center_world_m')
        if center is not None and obj.get('attached') is False:
            error = _error(center, place_target, 'actual released object mesh AABB center',
                           'trajectory.targets.place_target_position annotation anchor')
            result['place']['released_geometry_center_error'] = error
            result['placement_success'] = error['xy_m'] < released_xy_threshold_m
    result['task_success'] = (result['grasp_success'] and result['navigation_success']
                              and result['placement_success'])
    return result


def score_relative_episode(episode_dir, trajectory_path, *, place_threshold_m=None,
                           place_threshold_source=None, released_xy_threshold_m=.5):
    """Read evaluator artifacts and write ``episode_dir/relative_metrics.json``."""
    root = Path(episode_dir)
    trajectory = json.loads(Path(trajectory_path).read_text())
    client_path = root / 'client/result.json'
    evidence_path = root / 'runtime/aerialmanip_evidence.json'
    client = json.loads(client_path.read_text()) if client_path.exists() else {}
    evidence = json.loads(evidence_path.read_text()) if evidence_path.exists() else None
    from benchmark_eval.relative_navigation_metrics import navigation_readiness, navigation_token_scores
    launch_path = root / 'launch_manifest.json'
    launch = json.loads(launch_path.read_text()) if launch_path.exists() else {}
    pose_path = root / 'runtime/supervision/poses.jsonl'
    if pose_path.exists():
        with pose_path.open() as stream:
            navigation = navigation_readiness(trajectory, evidence, launch.get('T_base_training_body'),
                                              (json.loads(line) for line in stream if line.strip()))
    else:
        navigation = navigation_readiness(trajectory, evidence, launch.get('T_base_training_body'), None)
    snapshot_path = root / 'runtime/navigation_token_snapshots.json'
    snapshots = json.loads(snapshot_path.read_text()) if snapshot_path.exists() else None
    token_navigation = navigation_token_scores(trajectory, snapshots)
    result = compute_relative_metrics(trajectory, client, evidence,
        place_threshold_m=place_threshold_m, place_threshold_source=place_threshold_source,
        navigation_diagnostics=token_navigation,released_xy_threshold_m=released_xy_threshold_m)
    result['history_navigation_readiness_diagnostic'] = navigation
    if not client_path.exists():
        result['missing_evidence'].append('client/result.json')
    result['sources'] = {'trajectory': str(Path(trajectory_path)), 'client': str(client_path),
                         'evaluator_evidence': str(evidence_path), 'launch_manifest': str(launch_path),
                         'private_navigation_poses': str(pose_path), 'navigation_token_snapshots': str(snapshot_path)}
    target = root / 'relative_metrics.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
    temporary.replace(target)
    return result
