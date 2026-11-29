"""Private legacy patch50k navigation readiness from recorded native body poses."""
import math

SOURCE = ('crossfly_patch50k_unseen73_20261029/patch_local/unseen/yingzhouyuan_delete_float/'
          'mixed52_patch50k_joint_vl/runs/20261029_152708_b9edc0aa/trajectories/'
          'yingzhouyuan_delete_float_mtr_02__traj_000109/effective_eval.yaml:metrics.task_success')
THRESHOLDS = {'xy_threshold_m': 1., 'z_offset_min_m': -.2, 'z_offset_max_m': .4,
              'yaw_threshold_rad': 3.14, 'use_3d_distance': False}


def matrix(value, name):
    if not isinstance(value, list) or len(value) != 4 or any(not isinstance(r, list) or len(r) != 4 for r in value):
        raise ValueError(name + ' requires 4x4 matrix')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for r in value for x in r):
        raise ValueError(name + ' contains nonfinite matrix')
    if any(abs(x-y) > 1e-6 for x,y in zip(value[3],[0,0,0,1])):
        raise ValueError(name + ' invalid homogeneous matrix')
    return value


def readiness(pose, target):
    position = [pose[i][3] for i in range(3)]
    dx,dy = target[0]-position[0],target[1]-position[1]
    xy = math.hypot(dx,dy)
    z = position[2]-target[2]
    yaw = math.atan2(pose[1][0],pose[0][0])
    desired = math.atan2(dy,dx) if xy > 1e-6 else yaw
    error = abs(math.atan2(math.sin(yaw-desired), math.cos(yaw-desired)))
    return {'xy_m':xy, 'z_offset_m':z, 'yaw_error_rad':error,
            'passed': xy <= 1. and -.2 <= z <= .4 and error <= 3.14}


def navigation_readiness(trajectory, evidence, calibration, poses):
    """Latch each stage on any same-frame pass, before manipulation approach.

    Phase windows are initial poses through pick request, and pick completion
    through place request. An unreached request uses the terminal log end.
    Timestamps are the common host wall clock.
    """
    result = {'source':SOURCE, 'thresholds':dict(THRESHOLDS),
              'pose_origin':'world_from_actual_base @ launch_manifest.T_base_training_body',
              'window_semantics':'pick: start to pick requested; place: pick completed to place requested; unreached request uses terminal log end; excludes manipulation approach',
              'pick':{'success':False,'sample_count':0,'passing_sample_count':0},
              'place':{'success':False,'sample_count':0,'passing_sample_count':0},
              'success':False, 'missing_evidence':[]}
    if calibration is None:
        result['missing_evidence'].append('launch_manifest.T_base_training_body')
        return result
    transform = matrix(calibration, 'T_base_training_body')
    events = evidence.get('events', []) if evidence else []
    def timestamp(operation, stage):
        found = [e for e in events if e.get('operation') == operation and e.get('stage') == stage]
        if len(found) > 1:
            raise ValueError('Ambiguous navigation boundary ' + operation + '.' + stage)
        value = found[0].get('wall_time') if found else None
        if value is not None and (isinstance(value, bool) or not isinstance(value,(int,float)) or not math.isfinite(value)):
            raise ValueError('Invalid navigation boundary timestamp')
        return value
    windows = {'pick':(None,timestamp('pick_base','requested')),
               'place':(timestamp('pick_base','completed'),timestamp('place_base','requested'))}
    targets = trajectory.get('targets',{})
    for phase,key in [('pick','grasp_object_position'),('place','place_target_position')]:
        dest = result[phase]
        dest['phase_reached'] = phase == 'pick' or windows[phase][0] is not None
        dest['window_end_source'] = 'operation_requested' if windows[phase][1] is not None else 'terminal_pose_log_end'
        dest['target_world_m'] = targets.get(key)
        dest['window_wall_time_s'] = list(windows[phase])
        target = dest['target_world_m']
        if target is None:
            result['missing_evidence'].append('trajectory.targets.' + key)
        elif not isinstance(target,list) or len(target)!=3 or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in target):
            raise ValueError('Invalid navigation target ' + key)
        if phase=='place' and windows[phase][0] is None:
            dest['not_evaluated_reason'] = 'pick did not complete; place navigation not started'
    if poses is None:
        result['missing_evidence'].append('runtime/supervision/poses.jsonl')
        return result
    for sample in poses:
        stamp = sample.get('wall_timestamp_s')
        if not isinstance(stamp,(int,float)) or not math.isfinite(stamp):
            raise ValueError('Invalid supervision timestamp')
        for phase,(start,end) in windows.items():
            dest = result[phase]
            if (phase=='place' and start is None) or dest['target_world_m'] is None:
                continue
            if (end is not None and stamp > end) or (start is not None and stamp < start):
                continue
            if end is None:
                dest['window_wall_time_s'][1] = stamp
            if sample.get('base_body_name') != 'base_link':
                raise ValueError('Navigation supervision must use actual base_link')
            base = matrix(sample.get('world_from_actual_base'), 'world_from_actual_base')
            pose = [[sum(base[i][k]*transform[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
            check = readiness(pose,dest['target_world_m'])
            dest['sample_count'] += 1
            if dest.get('minimum_xy_m') is None or check['xy_m'] < dest['minimum_xy_m']:
                dest['minimum_xy_m'] = check['xy_m']
                dest['minimum_xy_sample'] = dict(check, wall_timestamp_s=stamp)
            if check['passed']:
                dest['success'] = True
                dest['passing_sample_count'] += 1
                if 'first_passing_sample' not in dest:
                    dest['first_passing_sample'] = dict(check, wall_timestamp_s=stamp)
    for phase in ('pick','place'):
        if result[phase]['sample_count'] == 0 and result[phase]['phase_reached']:
            result['missing_evidence'].append(phase + '.navigation_pose_samples')
    result['success'] = result['pick']['success'] and result['place']['success']
    return result


def navigation_token_scores(trajectory, snapshots):
    """Score FIRST MANIP snapshots only, before freeze/correction/arm approach.

    The user-defined pick SR is position/height only. IRR conditions on that
    successful position gate and tests yaw <=45 degrees; no grasp completion
    or historical-near-target latch can change either metric.
    """
    result={'protocol':'first_MANIP_native_pose_v1','source':SOURCE,
            'thresholds':{'xy_threshold_m':1.,'z_offset_min_m':-.2,'z_offset_max_m':.4,
                          'irr_yaw_threshold_rad':.7853981634},
            'pick_nav_sr':False,'pick_nav_irr':None,'place_nav_sr':False,
            'success':False,'pick':{},'place':{},'missing_evidence':[]}
    if snapshots is None:
        result['missing_evidence'].append('runtime/navigation_token_snapshots.json')
        return result
    if snapshots.get('schema_version')!=1 or not isinstance(snapshots.get('tokens'),list):
        raise ValueError('Invalid navigation token snapshot schema')
    for phase,key in [('pick','grasp_object_position'),('place','place_target_position')]:
        tokens=[t for t in snapshots['tokens'] if t.get('phase')==phase]
        if len(tokens)>1:raise ValueError('Duplicate first MANIP snapshot for '+phase)
        if not tokens:
            result['missing_evidence'].append(phase+'.first_MANIP_snapshot')
            continue
        token=tokens[0]
        if token.get('source') not in ('first_MANIP_native_pose','historical_pre_MANIP_RGB_native_pose'):
            raise ValueError('Navigation scoring requires explicitly captured pre-manipulation pose')
        base=matrix(token.get('world_from_actual_base'),'world_from_actual_base')
        transform=matrix(token.get('T_base_training_body'),'T_base_training_body')
        pose=[[sum(base[i][k]*transform[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        target=trajectory.get('targets',{}).get(key)
        if target is None:
            result['missing_evidence'].append('trajectory.targets.'+key)
            continue
        check=readiness(pose,target)
        position_pass=check['xy_m']<=1. and -.2<=check['z_offset_m']<=.4
        result[phase]=dict(check,success=position_pass,position_height_pass=position_pass,
                           timestamp_s=token.get('timestamp_s'),source=token['source'])
        # 'passed' in readiness includes the old 3.14 yaw gate; deliberately
        # remove it so the new position-only SR cannot be confused with it.
        result[phase].pop('passed')
        result[phase+'_nav_sr']=position_pass
        if phase=='pick' and position_pass:
            result['pick_nav_irr']=check['yaw_error_rad']<=.7853981634
    result['success']=result['pick_nav_sr'] and result['place_nav_sr']
    return result
