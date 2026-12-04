"""Navigation readiness from recorded native body poses."""
import math
SOURCE = 'first_MANIP_native_pose_v1'
THRESHOLDS = {'xy_threshold_m': 1.0, 'z_offset_min_m': -0.2, 'z_offset_max_m': 0.4, 'yaw_threshold_rad': 3.14, 'use_3d_distance': False}

def matrix(value, name):
    if not isinstance(value, list) or len(value) != 4 or any((not isinstance(r, list) or len(r) != 4 for r in value)):
        raise ValueError(name + ' requires 4x4 matrix')
    if any((isinstance(x, bool) or not isinstance(x, (int, float)) or (not math.isfinite(x)) for r in value for x in r)):
        raise ValueError(name + ' contains nonfinite matrix')
    if any((abs(x - y) > 1e-06 for (x, y) in zip(value[3], [0, 0, 0, 1]))):
        raise ValueError(name + ' invalid homogeneous matrix')
    return value

def readiness(pose, target):
    position = [pose[i][3] for i in range(3)]
    (dx, dy) = (target[0] - position[0], target[1] - position[1])
    xy = math.hypot(dx, dy)
    z = position[2] - target[2]
    yaw = math.atan2(pose[1][0], pose[0][0])
    desired = math.atan2(dy, dx) if xy > 1e-06 else yaw
    error = abs(math.atan2(math.sin(yaw - desired), math.cos(yaw - desired)))
    return {'xy_m': xy, 'z_offset_m': z, 'yaw_error_rad': error, 'passed': xy <= 1.0 and -0.2 <= z <= 0.4 and (error <= 3.14)}

def navigation_token_scores(trajectory, snapshots):
    """Score the first navigation stop snapshot in each stage.

    The user-defined pick SR is position/height only. IRR conditions on that
    successful position gate and tests yaw <=45 degrees; no grasp completion
    or historical-near-target latch can change either metric.
    """
    result = {'protocol': 'first_MANIP_native_pose_v1', 'source': SOURCE, 'thresholds': {'xy_threshold_m': 1.0, 'z_offset_min_m': -0.2, 'z_offset_max_m': 0.4, 'irr_yaw_threshold_rad': 0.7853981634}, 'pick_nav_sr': False, 'pick_nav_irr': None, 'place_nav_sr': False, 'success': False, 'pick': {}, 'place': {}, 'missing_evidence': []}
    if snapshots is None:
        result['missing_evidence'].append('runtime/navigation_token_snapshots.json')
        return result
    if snapshots.get('schema_version') != 1 or not isinstance(snapshots.get('tokens'), list):
        raise ValueError('Invalid navigation token snapshot schema')
    for (phase, key) in [('pick', 'grasp_object_position'), ('place', 'place_target_position')]:
        tokens = [t for t in snapshots['tokens'] if t.get('phase') == phase]
        if len(tokens) > 1:
            raise ValueError('Duplicate first MANIP snapshot for ' + phase)
        if not tokens:
            result['missing_evidence'].append(phase + '.first_MANIP_snapshot')
            continue
        token = tokens[0]
        if token.get('source') not in ('first_MANIP_native_pose', 'historical_pre_MANIP_RGB_native_pose'):
            raise ValueError('Navigation scoring requires explicitly captured pre-manipulation pose')
        base = matrix(token.get('world_from_actual_base'), 'world_from_actual_base')
        transform = matrix(token.get('T_base_training_body'), 'T_base_training_body')
        pose = [[sum((base[i][k] * transform[k][j] for k in range(4))) for j in range(4)] for i in range(4)]
        target = trajectory.get('targets', {}).get(key)
        if target is None:
            result['missing_evidence'].append('trajectory.targets.' + key)
            continue
        check = readiness(pose, target)
        position_pass = check['xy_m'] <= 1.0 and -0.2 <= check['z_offset_m'] <= 0.4
        result[phase] = dict(check, success=position_pass, position_height_pass=position_pass, timestamp_s=token.get('timestamp_s'), source=token['source'])
        result[phase].pop('passed')
        result[phase + '_nav_sr'] = position_pass
        if phase == 'pick' and position_pass:
            result['pick_nav_irr'] = check['yaw_error_rad'] <= 0.7853981634
    result['success'] = result['pick_nav_sr'] and result['place_nav_sr']
    return result
