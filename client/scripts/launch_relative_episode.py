import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parents[1]/"src"))
#!/usr/bin/env python3
"""Evaluator-only launch harness. Scene/initial state never enter the policy process."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid
import urllib.request
import urllib.parse


def require_place_surface_grounding(health):
    version = health.get('place_surface_prompt_version')
    if isinstance(version, bool) or not isinstance(version, (int, float)) or not math.isfinite(version) or version < 1:
        raise ValueError('Grounding service requires place_surface_prompt_version >= 1 for phase-aware requests')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--task', choices=('nav', 'aerialmanip'), default='nav')
    parser.add_argument('--place-target', help='Exact semantic place class/text; required for placeholder trajectory place_name')
    parser.add_argument('--place-grounding-target', help='Optional visual description of the placement support surface')
    parser.add_argument('--pick-class', help='Verified correction category; scene object identity remains evaluator-only')
    parser.add_argument('--split-scope', default='engineering_smoke_split_unverified')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manipulation-approach', choices=('fixed_base', 'calibrated_teleport'), default='fixed_base')
    parser.add_argument('--history-mode', choices=('segment_history',), default='segment_history')
    parser.add_argument('--vla', default='ws://127.0.0.1:8117')
    parser.add_argument('--correction', help='Defaults to depth residual v4 API8138, or legacy RGB API8123 in explicit legacy mode')
    parser.add_argument('--grounding', default='http://127.0.0.1:8137/predict')
    parser.add_argument('--perception-mode', choices=('bbox_mesh_depth','rgb_correction'), default='bbox_mesh_depth')
    parser.add_argument('--perception-timeout', type=float, default=90)
    parser.add_argument('--kit-port', type=int, default=8228)
    parser.add_argument('--max-steps', type=int, default=100)
    parser.add_argument('--placement-threshold', type=float, default=.75)
    parser.add_argument('--depth-mode', choices=('off', 'aligned_rgb'), default='off')
    parser.add_argument('--record-first-person', action='store_true', default=True,
                        help='Continuously record actual ROS ego RGB at up to 5 Hz through all phases')
    parser.add_argument('--no-record-first-person', dest='record_first_person', action='store_false',
                        help='Explicitly disable continuous first-person recording (enabled by default)')
    parser.add_argument('--first-person-output', type=Path,
                        help='Video directory (default: episode/first_person)')
    parser.set_defaults(record_supervision=False)
    parser.add_argument('--client-timeout', type=float, default=1800,
                        help='Wall-clock client budget; simulator cleanup still runs on timeout')
    parser.add_argument('--prepare-scene-only', action='store_true',
                        help='Validate persistent reset without starting a policy or scoring a trajectory')
    args = parser.parse_args()
    if not math.isfinite(args.perception_timeout) or args.perception_timeout <= 0:
        raise ValueError('--perception-timeout must be finite and positive')
    if args.task == 'aerialmanip' and args.perception_mode == 'bbox_mesh_depth':
        args.depth_mode = 'aligned_rgb'
    args.correction = args.correction or ('http://127.0.0.1:8138/predict' if args.perception_mode == 'bbox_mesh_depth' else 'http://127.0.0.1:8123/predict')
    correction_url = urllib.parse.urlsplit(args.correction)
    if correction_url.scheme not in ('http', 'https') or not correction_url.netloc:
        raise ValueError('--correction requires an HTTP(S) URL')
    correction_health_url = urllib.parse.urlunsplit((correction_url.scheme, correction_url.netloc, '/health', '', ''))
    source = json.loads(args.source_manifest.read_text())
    trajectory_path = args.trajectory or Path(source['trajectory'])
    trajectory = json.loads(trajectory_path.read_text())
    place_target = args.place_target or trajectory['targets']['place_name']
    pick_class = args.pick_class or trajectory['targets']['grasp_scene_object_name']
    if args.task == 'aerialmanip' and (not args.calibration or place_target in ('target', 'object', '')):
        raise ValueError('aerialmanip requires --calibration and a concrete --place-target correction class')
    unsupported_classes = []
    grounding_health = None
    if args.task == 'aerialmanip':
        with urllib.request.urlopen(correction_health_url, timeout=10) as response:
            correction_health = json.load(response)
        if args.perception_mode == 'bbox_mesh_depth':
            grounding_url = urllib.parse.urlsplit(args.grounding)
            if grounding_url.scheme not in ('http', 'https') or not grounding_url.netloc:
                raise ValueError('--grounding requires an HTTP(S) URL')
            grounding_health_url = urllib.parse.urlunsplit((grounding_url.scheme, grounding_url.netloc, '/health', '', ''))
            with urllib.request.urlopen(grounding_health_url, timeout=10) as response:
                grounding_health = json.load(response)
            require_place_surface_grounding(grounding_health)
            if (correction_health.get('schema_version') != 3 or correction_health.get('frame') != 'camera_optical'
                    or correction_health.get('pick_ready') is not True or correction_health.get('place_ready') is not True):
                raise ValueError('Depth perception API v3 with trained pick model and direct place backprojection required')
        else:
            for phase, name in [('pick', pick_class), ('place', place_target)]:
                if name not in correction_health['models'][phase]['classes']:
                    unsupported_classes.append({'phase': phase, 'name': name})
                    if not args.record_supervision:
                        raise ValueError(f'Unknown correction {phase} class: {name!r}')
    initial = trajectory['waypoints'][0]
    source['environment'] = {k: os.path.expandvars(v) for k,v in source['environment'].items()}
    environment = dict(os.environ, **source['environment'])
    project = Path(environment['BENCHMARK_PROJECT_ROOT'])
    sys.path.insert(0, str(project/'src'))
    from benchmark_eval.client.relative_grounding_policy_client import load_calibration
    calibration = load_calibration(args.calibration)
    navigation_calibration = calibration.tolist()
    calibration_document = json.loads(args.calibration.read_text())
    # Waypoint origins belong to the training body, not the X500 base.
    # W_T = W_B @ B_T; the runtime converts training heading to base yaw.
    import numpy as np
    base_yaw = initial['yaw_rad'] + math.pi
    c, sn = math.cos(base_yaw), math.sin(base_yaw)
    base_rotation = np.array([[c, -sn, 0.], [sn, c, 0.], [0., 0., 1.]])
    initial_base_position = (np.asarray(initial['position'], dtype=float)
                             - base_rotation @ calibration[:3, 3]).tolist()
    scene_name = Path(environment['BENCHMARK_PLY_PATH']).parent.name
    from benchmark_common.scene_catalog import resolve_scene_gauss_rotate
    rotation = resolve_scene_gauss_rotate(scene_name, environment.get('SCENE_GAUSS_ROTATE'))
    if rotation is not None:
        environment['SCENE_GAUSS_ROTATE'] = rotation
    if source.get('scene') and trajectory.get('scene') and source['scene'] != trajectory['scene']:
        raise ValueError('Trajectory scene differs from source manifest')
    output = args.output.resolve()
    output.relative_to(project)
    output.mkdir(parents=True, exist_ok=False)
    runtime = output/'runtime'
    runtime.mkdir()
    old_root = environment['BENCHMARK_EVAL_STACK_ROOT']
    for key, value in list(environment.items()):
        if key != 'SCENE_USDA_OVERRIDE' and value.startswith(old_root):
            environment[key] = value.replace(old_root, str(output), 1)
    environment.update({
        'X500_DEPTH_MODE': args.depth_mode,
        'X500_DEPTH_BASE_CAMERA_USD_JSON': json.dumps(calibration_document['T_base_camera_usd']),
        'X500_RECORD_SUPERVISION': '1' if args.record_supervision else '0',
        'X500_T_TRAINING_BODY_CAMERA_JSON': json.dumps(calibration_document['T_training_body_camera_usd']),
        'BENCHMARK_EVAL_PLACE_POSITION': ','.join(map(str, trajectory['targets']['place_target_position'])),
        'EGO_EXPLORE_PARA_PATH': str(trajectory_path.parent/'ego_explore_para.yaml'),
        'BENCHMARK_EVAL_INITIAL_POSE': ','.join(map(str, [*initial_base_position, initial['yaw_rad']])),
        'STARVLA_GRASP_SCENE_OBJECT_NAME': trajectory['targets']['grasp_scene_object_name'],
        'X500_CUROBO_URL': environment.get('X500_CUROBO_URL', ''),
        'X500_RELATIVE_NAVIGATION_CALIBRATION_JSON': json.dumps(navigation_calibration),
        'X500_RELATIVE_APPROACH_MODE': args.manipulation_approach,
        'X500_FIXED_BASE_GRASP': '1', 'X500_RELATIVE_NAVIGATION': '1',
        'BENCHMARK_EVAL_MANIPULATION_EXECUTION_MODE': 'assisted',
        'X500_NAVIGATION_REQUEST_FILE': str(runtime/'navigation_request.json'),
        'X500_NAVIGATION_RESPONSE_FILE': str(runtime/'navigation_response.json'),
        'BENCHMARK_EVAL_USE_EGO': '0', 'EGO_MAP_ONLY': '0', 'X500_EGO_BRANCH': '0',
        'X500_GRASP_RELAX_COLLISION': '0', 'X500_GRASP_UNCONDITIONAL_TCP': '0',
        'BENCHMARK_ROS1_BRIDGE_CONTAINER': 'x500-relative-'+uuid.uuid4().hex[:10],
    })
    container = environment['BENCHMARK_ISAACSIM_CONTAINER']
    # Campaign opt-in preserves the frozen per-trajectory argv and protocol.
    session_config_path = output.parent.parent/'scene_session_config.json'
    session_config = json.loads(session_config_path.read_text()) if session_config_path.exists() else None
    if args.prepare_scene_only and session_config is None:
        raise ValueError('--prepare-scene-only requires a campaign session configuration')
    active = subprocess.run(['docker', 'exec', container, 'pgrep', '-f', '^/isaac-sim/kit/kit'], capture_output=True)
    if active.returncode == 0 and session_config is None:
        raise RuntimeError('An existing Kit process owns the container; refusing to replace it')
    if active.returncode not in (0, 1):
        raise RuntimeError(active.stderr.decode())
    manifest = {'trajectory': str(trajectory_path), 'initial_waypoint_index': 0,
                'initial_pose': initial, 'initial_base_position_m': initial_base_position,
                'initial_origin_contract': 'W_B=W_training_body*inverse(T_base_training_body)',
                'navigation': 'VLA_relative_kinematic_teleport_no_EGO',
                'task': args.task, 'robot': 'X500_SO100',
                'pick_class': pick_class, 'place_target': place_target,
                'place_grounding_target': args.place_grounding_target,
                'manipulation_approach': args.manipulation_approach,
                'navigation_body_extrinsic_compensation': 'S*d+t-Rz(dyaw)*t',
                'T_base_training_body': navigation_calibration,
                'calibration_source': str(args.calibration),
                'history_mode': args.history_mode, 'privileged_history': args.history_mode == 'annotation',
                'policy_scene_state': False, 'vla_endpoint': args.vla,
                'perception_mode': args.perception_mode, 'perception_timeout_s': args.perception_timeout,
                'grounding_endpoint': args.grounding, 'correction_endpoint': args.correction, 'correction_health_endpoint': correction_health_url,
                'grounding_health': grounding_health,
                'split_scope': args.split_scope, 'task_isolated_scene': True,
                'record_supervision': args.record_supervision,
                'depth_mode': args.depth_mode,
                'depth_recording': {'continuous': args.depth_mode == 'aligned_rgb', 'max_hz': 5, 'pairing': 'exact_header_stamp'},
                'depth_calibration': {'T_base_camera_optical': (np.asarray(calibration_document['T_base_camera_usd']) @ np.diag([1.,-1.,-1.,1.])).tolist(),
                    'extrinsics_source': str(args.calibration),
                    'runtime_rig_validation': 'stage_status.json/aligned_rgb_depth; strict matrix max abs tolerance 1e-5',
                    'intrinsics_source': 'same-stamp RGB render-product CameraInfo; depth_pairs/pair_000000/calibration.json'},
                'first_person_recording': {'enabled': args.record_first_person,
                    'output': str(args.first_person_output.resolve() if args.first_person_output else output/'first_person'),
                    'sampling': 'independent_ROS_RGB_wall_clock_max_5Hz', 'playback_fps': 5},
                'unsupported_correction_classes': unsupported_classes,
                'client_timeout_s': args.client_timeout,
                'max_policy_steps': args.max_steps,
                'kit_wall_fps_limit': None, 'physics_dt_changed': False,
                'environment': environment}
    if session_config is not None:
        manifest['scene_session_config'] = session_config
    # Environment is evaluator-side only and contains no credentials from the parent.
    manifest['environment'] = {k: v for k, v in environment.items()
                               if k in source['environment'] or k.startswith('X500_')}
    (output/'launch_manifest.json').write_text(json.dumps(manifest, indent=2))
    command = 'source '+shlex.quote(str(project/'backend/ros1_env.sh'))+'; exec '+shlex.join([
        sys.executable, '-u', '-m', 'benchmark_eval.runtime.simulator_launcher'])
    log = (output/'simulator.log').open('w')
    if session_config is None:
        process = subprocess.Popen(['bash', '-lc', command], env=environment,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    else:
        from scene_session import acquire
        process = acquire(environment, output, session_config)
    if args.prepare_scene_only:
        log.close()
        return 0
    history_process = None
    history_log = None
    depth_process = None
    depth_log = None
    depth_error = None
    depth_stop = runtime/'aligned_depth.stop.json'
    depth_ready = runtime/'aligned_depth.ready.json'
    video_process = None
    video_log = None
    video_error = None
    video_stop = runtime/'first_person.stop.json'
    video_ready = runtime/'first_person.ready.json'
    try:
        deadline = time.monotonic()+600
        ready = Path(environment['BENCHMARK_SIM_READY_FILE'])
        while not ready.exists():
            if process.poll() is not None:
                raise RuntimeError(f'Simulator exited {process.returncode}; see {log.name}')
            if time.monotonic() > deadline:
                raise TimeoutError('Simulator readiness timeout')
            time.sleep(1)
        # Only the visual task contract is passed to the tested client.
        instruction = trajectory.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('Trajectory requires its textual instruction')
        targets = trajectory['targets']
        client = [sys.executable, '-u', str(Path(__file__).with_name('relative_closedloop.py')),
                  '--instruction', instruction, '--object-name', pick_class,
                  '--place-target', place_target, '--task', args.task,
                  '--history-mode', args.history_mode, '--vla', args.vla,
                  '--correction', args.correction, '--grounding', args.grounding,
                  '--perception-mode', args.perception_mode, '--perception-timeout', str(args.perception_timeout),
                  '--kit-port', str(args.kit_port),
                  '--output', str(output/'client'), '--max-steps', str(args.max_steps),
                  '--navigation-request', str(runtime/'navigation_request.json'),
                  '--navigation-response', str(runtime/'navigation_response.json'),
                  '--manipulation-request', environment['BENCHMARK_EVAL_MANIPULATION_REQUEST_FILE'],
                  '--manipulation-response', environment['BENCHMARK_EVAL_MANIPULATION_RESPONSE_FILE']]
        if args.calibration:
            client.extend(['--calibration', str(args.calibration)])
        if args.place_grounding_target:
            client.extend(['--place-grounding-target', args.place_grounding_target])
        # Strip all evaluator GT/path settings from the agent environment.
        client_env = {k: v for k, v in os.environ.items()
                      if not k.startswith(('BENCHMARK_', 'STARVLA_', 'VISUALFM_', 'X500_'))}
        client_env.update(PYTHONPATH=environment['PYTHONPATH']+':'+os.environ.get('PYTHONPATH', ''), ROS_MASTER_URI=environment['ROS_MASTER_URI'],
                          ROS_IP='127.0.0.1')
        if args.depth_mode == 'aligned_rgb':
            depth_log = (output/'aligned_depth_recorder.log').open('w')
            depth_process = subprocess.Popen([sys.executable, '-u', '-m', 'benchmark_eval.runtime.capture_aligned_depth',
                '--output', str(output/'depth_pairs'), '--calibration', str(args.calibration),
                '--continuous', '--max-hz', '5', '--stop-file', str(depth_stop),
                '--ready-file', str(depth_ready), '--timeout', '45'],
                env=client_env, stdout=depth_log, stderr=subprocess.STDOUT)
            depth_deadline = time.monotonic()+50
            while not depth_ready.exists():
                if depth_process.poll() is not None:
                    raise RuntimeError('Aligned RGBD recorder exited before first pair; see aligned_depth_recorder.log')
                if time.monotonic()>depth_deadline:
                    raise TimeoutError('Aligned RGBD recorder received no exact pair within 50s')
                time.sleep(.1)
            paired = json.loads((output/'depth_pairs/pair_000000/calibration.json').read_text())
            manifest['depth_calibration']['K'] = paired['K']
            manifest['depth_calibration']['frame_id'] = paired['frame_id']
            (output/'launch_manifest.json').write_text(json.dumps(manifest, indent=2))
        if args.record_first_person:
            video_output = args.first_person_output.resolve() if args.first_person_output else output/'first_person'
            video_script = Path(__file__).with_name('record_ego.py')
            video_log = (output/'first_person_recorder.log').open('w')
            video_command = [sys.executable, '-u', str(video_script),
                '--episode-output', str(video_output), '--pid', str(os.getpid()),
                '--result', str(output/'client/result.json'),
                '--topic', environment.get('STARVLA_RGB_TOPIC', '/x500_camera/image/rgb/raw'),
                '--ready-file', str(video_ready), '--stop-file', str(video_stop),
                '--phase-request', str(runtime/'navigation_request.json'),
                '--phase-request', environment['BENCHMARK_EVAL_MANIPULATION_REQUEST_FILE']]
            video_process = subprocess.Popen(video_command, env=client_env, stdout=video_log, stderr=subprocess.STDOUT)
            video_deadline = time.monotonic()+45
            while not video_ready.exists():
                if video_process.poll() is not None:
                    raise RuntimeError('First-person recorder exited before first frame; see first_person_recorder.log')
                if time.monotonic()>video_deadline:
                    raise TimeoutError('First-person recorder received no RGB within 45s')
                time.sleep(.1)
        if args.history_mode in ('annotation', 'segment_history'):
            history_log = (output/'annotation_history.log').open('w')
            history_ready = runtime/'annotation_history.ready'
            history_command = [sys.executable, '-u', '-m',
                ('benchmark_eval.runtime.relative_subtask_progress' if args.history_mode == 'segment_history'
                 else 'benchmark_eval.runtime.relative_annotation_history'),
                '--trajectory', str(trajectory_path), '--calibration', str(args.calibration),
                '--state-file', str(runtime/'model_state.json'),
                '--audit-file', str(runtime/'annotation_history_audit.json'),
                '--ready-file', str(history_ready)]
            if args.history_mode == 'annotation':
                history_command.extend(['--rgb-topic', '/x500_camera/image/rgb/raw'])
            history_process = subprocess.Popen(history_command,
                env=client_env, stdout=history_log, stderr=subprocess.STDOUT)
            history_deadline = time.monotonic()+60
            while not history_ready.exists():
                if history_process.poll() is not None:
                    raise RuntimeError('Annotation history evaluator exited; see annotation_history.log')
                if time.monotonic() > history_deadline:
                    raise TimeoutError('Annotation history evaluator readiness timed out')
                time.sleep(.1)
        with (output/'client.log').open('w') as client_log:
            try:
                result = subprocess.run(client, env=client_env, stdout=client_log,
                                        stderr=subprocess.STDOUT, timeout=args.client_timeout)
            except subprocess.TimeoutExpired:
                result_path = output/'client/result.json'
                partial = json.loads(result_path.read_text()) if result_path.exists() else {}
                partial.update(status='failed', evaluator_terminated=True,
                               error=f'Evaluator client wall-clock budget exceeded: {args.client_timeout}s')
                result_path.parent.mkdir(parents=True, exist_ok=True)
                result_path.write_text(json.dumps(partial, indent=2))
                result = subprocess.CompletedProcess(client, 124)
        client_record_path = output/'client/result.json'
        if not client_record_path.exists():
            raise RuntimeError(f'Client exited {result.returncode} without an evaluation result; see client.log')
        client_record = json.loads(client_record_path.read_text())
        terminal_states = {'failed', 'navigation_routes_completed_without_manipulation',
                           'assisted_pick_place_completed'}
        if client_record.get('status') not in terminal_states:
            raise RuntimeError(f'Client exited {result.returncode} without a terminal evaluation status')
        if result.returncode and client_record['status'] != 'failed':
            raise RuntimeError(f'Client process failed ({result.returncode}) despite a completed task record')
        # A scored task failure is a completed evaluation, so campaigns continue.
        # Exceptions from startup, recording or cleanup still propagate.
        return 0
    finally:
        if depth_process is not None:
            depth_stop.write_text('{}')
            try:
                depth_rc = depth_process.wait(timeout=20)
                if depth_rc != 0:depth_error = f'Aligned RGBD recorder failed ({depth_rc}); see aligned_depth_recorder.log'
            except subprocess.TimeoutExpired:
                depth_process.kill();depth_process.wait()
                depth_error = 'Aligned RGBD recorder finalization timed out'
        if depth_log is not None:depth_log.close()
        # Flush the independent ROS recorder before stopping the simulator/ROS bridge.
        if video_process is not None:
            video_stop.write_text('{}')
            try:
                video_rc = video_process.wait(timeout=70)
                if video_rc != 0:
                    video_error = f'First-person recorder failed ({video_rc}); see first_person_recorder.log'
            except subprocess.TimeoutExpired:
                video_process.kill(); video_process.wait()
                video_error = 'First-person recorder finalization timed out'
        if video_log is not None:
            video_log.close()
        if history_process is not None and history_process.poll() is None:
            history_process.terminate()
            try:
                history_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                history_process.kill()
                history_process.wait()
        if history_log is not None:
            history_log.close()
        if (runtime/'model_state.json').exists():
            (output/'evaluator_final_state.json').write_bytes((runtime/'model_state.json').read_bytes())
        for path in environment['PYTHONPATH'].split(':'):
            sys.path.insert(0, path)
        if session_config is None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        log.close()
        for path in environment['PYTHONPATH'].split(':'):
            sys.path.insert(0, path)
        from benchmark_eval.infrastructure.annotation_launcher import stop_isaac_sim_app
        from benchmark_eval.infrastructure.process_manager import cleanup_owned_processes
        if session_config is None:
            try:
                cleanup_owned_processes(runtime/'process_manifest.json', timeout_s=3)
            finally:
                stop_isaac_sim_app(container, timeout_s=8)
        else:
            from scene_session import release
            release(output, session_config)
        from benchmark_eval.relative_metrics import score_relative_episode
        score_relative_episode(output, trajectory_path, released_xy_threshold_m=args.placement_threshold)
        if depth_error:
            raise RuntimeError(depth_error)
        if video_error:
            raise RuntimeError(video_error)


if __name__ == '__main__':
    raise SystemExit(main())
