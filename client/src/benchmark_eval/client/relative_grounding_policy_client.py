"""RGB-only teleport navigation with optional assisted CuRobo pick/carry/place.

This client never opens scene/model state or ground-truth trajectory files.
Robot configuration contains a measured constant sensor calibration only.
Navigation-only mode never calls the arm. Aerial manipulation explicitly uses
assisted object carry. An evaluator outside this policy assigns task success;
action acknowledgements are not treated as task or physical grasp verification.
"""
from __future__ import annotations
import argparse
import base64
from collections import deque
from contextlib import ExitStack
from io import BytesIO
import json
import os
from pathlib import Path
import threading
import time
import urllib.request
import urllib.error
import uuid
import numpy as np
from PIL import Image

def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    temporary.write_text(json.dumps(payload, allow_nan=False, indent=2))
    os.replace(temporary, path)

class Mailbox:

    def __init__(self, request, response, schema, timeout=35):
        self.request, self.response = (Path(request), Path(response))
        self.schema, self.timeout = (schema, timeout)

    def execute(self, operation, **kwargs):
        request = dict(schema_version=self.schema, request_id=uuid.uuid4().hex, operation=operation, **kwargs)
        atomic_json(self.request, request)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.response.exists():
                response = json.loads(self.response.read_text())
                if response.get('request_id') == request['request_id']:
                    if response.get('schema_version') != self.schema or response.get('operation') != operation:
                        raise RuntimeError('Mailbox response identity/schema mismatch')
                    if response.get('status') == 'error':
                        raise RuntimeError(response.get('error', 'Actuation failed'))
                    if response.get('status') == 'success':
                        return response
                    if response.get('status') != 'running':
                        raise RuntimeError('Invalid mailbox acknowledgement status')
            time.sleep(0.05)
        raise TimeoutError(f'{operation} has no terminal acknowledgement; do not start another operation')

class LiveRGB:

    def __init__(self, topic):
        import rospy
        from sensor_msgs.msg import Image as ROSImage
        self.condition = threading.Condition()
        self.sequence, self.latest = (0, None)
        rospy.init_node('rgb_only_relative_closedloop', anonymous=True, disable_signals=True)
        self.subscriber = rospy.Subscriber(topic, ROSImage, self.callback, queue_size=1, buff_size=2 ** 24)

    def callback(self, msg):
        if msg.encoding not in ('rgb8', 'bgr8', 'rgba8', 'bgra8'):
            raise ValueError('Expected explicit RGB/BGR ROS image encoding')
        channels = 4 if 'a8' in msg.encoding else 3
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        rgb = raw[:, :msg.width * channels].reshape(msg.height, msg.width, channels)[:, :, :3]
        if msg.encoding.startswith('bgr'):
            rgb = rgb[:, :, ::-1]
        with self.condition:
            self.sequence += 1
            self.latest = (self.sequence, rgb.copy(), time.monotonic(), msg.header.stamp.to_sec())
            self.condition.notify_all()

    def fresh(self, after, timeout=20):
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.latest is None or self.latest[2] <= after:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('No fresh RGB after control acknowledgement')
                self.condition.wait(remaining)
            seq, rgb, received, stamp = self.latest
            if rgb.shape != (480, 640, 3):
                raise ValueError(f'Trained correction requires 640x480 RGB, got {rgb.shape}')
            return (seq, rgb.copy(), stamp)

def image_base64(rgb):
    output = BytesIO()
    Image.fromarray(rgb).save(output, format='PNG')
    return base64.b64encode(output.getvalue()).decode('ascii')

def post(url, payload, timeout=120):
    request = urllib.request.Request(url, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)

def load_calibration(path):
    calibration = json.loads(Path(path).read_text())
    if calibration.get('schema_version') != 1 or calibration.get('units') != 'm' or calibration.get('matrix_convention') != 'column_vector' or (calibration.get('source_frame') != 'training_uav_body') or (calibration.get('target_frame') != 'base_link') or (not (calibration.get('source') and calibration.get('assets'))):
        raise ValueError('Require measured training_uav_body → base_link calibration and evidence')
    matrix = np.asarray(calibration['T_base_training_body'], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or (not np.allclose(matrix[3], [0, 0, 0, 1])) or (not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-06)) or (not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError('Invalid calibrated rigid transform')
    return matrix

def phase_instructions(instruction):
    from benchmark_eval.client.keyframe_history import split_training_subtasks, GRASP_RE
    clauses = split_training_subtasks(instruction)
    split = next((i + 1 for i, text in enumerate(clauses) if GRASP_RE.search(text)), None)
    if split is None or split >= len(clauses):
        raise ValueError('Full closed loop requires textual pickup and subsequent placement clauses')
    return {'pick': ' '.join(clauses[:split]), 'place': ' '.join(clauses[split:])}

def annotation_dedup_indices(horizon):
    from benchmark_eval.client.keyframe_history import _distinct_action_indices
    return _distinct_action_indices(horizon, np.full(6, 0.005))

def evaluator_history(url, operation, phase):
    result = post(url, {'operation': operation, 'phase': phase}, timeout=20)
    if set(result) != {'history_png_base64'}:
        raise ValueError('Evaluator history wire must contain only history RGB')
    return [np.asarray(Image.open(BytesIO(base64.b64decode(value))).convert('RGB')) for value in result['history_png_base64']]

def evaluator_subtask(url, operation, phase):
    result = post(url, {'operation': operation, 'phase': phase})
    if set(result) != {'current_subtask'} or not isinstance(result['current_subtask'], str):
        raise ValueError('Old-agent progress endpoint must return subtask text only')
    return result['current_subtask']

def require_grounding_box(box, width, height):
    """A failed or malformed 2D detection must never reach correction/actuation."""
    if box.get('status') != 'ok':
        raise RuntimeError(f'Grounding failed: {box}')
    coords = np.asarray(box.get('box_xyxy_px'), dtype=float)
    if coords.shape != (4,) or not np.isfinite(coords).all() or (not 0 <= coords[0] < coords[2] <= width) or (not 0 <= coords[1] < coords[3] <= height):
        raise RuntimeError(f'Grounding failed: invalid 2D bounding box: {box}')
    return coords.tolist()

def grounding_request(url, payload, timeout):
    try:
        return post(url, payload, timeout=timeout)
    except TimeoutError:
        raise RuntimeError(f'Grounding failed: bbox budget exhausted after {timeout:g} s') from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise RuntimeError(f'Grounding failed: bbox budget exhausted after {timeout:g} s') from None
        raise

def camera_point_to_base(response, calibration):
    if response.get('status') != 'ok' or response.get('frame') != 'camera_optical' or response.get('units') != 'm':
        raise ValueError('Depth server must return status=ok camera_optical meters')
    point = np.asarray(response.get('point_camera_m'), dtype=float)
    transform = np.asarray(calibration['T_base_camera_usd']) @ np.diag([1.0, -1.0, -1.0, 1.0])
    if point.shape != (3,) or not np.isfinite(point).all() or point[2] <= 0:
        raise ValueError('Invalid depth server camera point')
    return (transform @ np.r_[point, 1])[:3]

def run(args):
    import msgpack
    import msgpack_numpy
    from websockets.sync.client import connect
    from benchmark_eval.client.horizon import select_horizon_indices
    msgpack_numpy.patch()
    if not np.isfinite(getattr(args, 'grounding_timeout', 30)) or getattr(args, 'grounding_timeout', 30) <= 0:
        raise ValueError('grounding_timeout must be finite and positive')
    if not np.isfinite(getattr(args, 'perception_timeout', 90)) or getattr(args, 'perception_timeout', 90) <= 0:
        raise ValueError('perception_timeout must be finite and positive')
    if args.task == 'aerialmanip' and (not args.calibration):
        raise ValueError('aerialmanip requires explicit robot/camera calibration')
    annotation_history = False
    baseline_history = True
    progress_enabled = annotation_history or baseline_history
    history_control = evaluator_subtask if baseline_history else evaluator_history
    if progress_enabled and (not getattr(args, 'history_url', None)):
        raise ValueError('Annotation history requires evaluator endpoint')
    calibration = load_calibration(args.calibration) if args.calibration else None
    depth_protocol = getattr(args, 'perception_mode', 'rgb_correction') == 'bbox_mesh_depth'
    calibration_document = json.loads(Path(args.calibration).read_text()) if args.calibration else None
    instructions = phase_instructions(args.instruction)
    from benchmark_eval.client.two_segment_input import split_two_segment_instruction
    pick_instruction, place_instruction = split_two_segment_instruction(args.instruction)
    instructions = {'pick': pick_instruction, 'place': place_instruction}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    nav = Mailbox(args.navigation_request, args.navigation_response, 'benchmark.relative_navigation.v1', args.navigation_timeout)
    arm = Mailbox(args.manipulation_request, args.manipulation_response, 'benchmark.manipulation.v1', args.manipulation_timeout)
    sensor = None
    record = {'scope': args.task, 'privileged_history': annotation_history, 'navigation_stop_protocol': 'first_MANIP_native_pose_v1', 'grounding_budget': {'max_attempts': 1, 'timeout_s': getattr(args, 'grounding_timeout', 30)}, 'phase_instructions': instructions, 'policy_inputs': ['RGB', 'instruction', 'object_names', 'segment_RGB_history'], 'scene_state_sent': False, 'ego_used': False, 'teleport_used': True, 'manipulation_semantics': 'assisted' if args.task == 'aerialmanip' else 'none', 'history_contract': 'No GT waypoint boundaries; history empty unless VLA supplies subtask changes', 'historical_capture_extrinsics_verified': json.loads(Path(args.calibration).read_text()).get('historical_capture_extrinsics_verified', False) if args.calibration else None, 'horizon_points': args.horizon_points, 'memory_capture_policy': 'one_fresh_rgb_per_executed_waypoint_plus_initial_and_post_manipulation_observation', 'physical_grasp_verified': False, 'task_success': None, 'events': []}
    try:
        with ExitStack() as stack:
            websocket = stack.enter_context(connect(args.vla, proxy=None, max_size=64 * 1024 * 1024, open_timeout=120, ping_timeout=None))
            metadata = msgpack.unpackb(websocket.recv(timeout=120), raw=False)
            expected_protocol = metadata.get('protocol')
            if expected_protocol not in {'crossfly_qwenoft_router_v1', 'crossfly_qwenpi_router_v1', 'qwenfast_deal_router_v1'}:
                raise ValueError('Expected a plain starVLA CrossFly baseline server')
            from benchmark_eval.client.segment_rgb_history import SegmentRGBHistory
            frames = metadata['rgb_frames']
            if frames['num_frames'] != 3 or frames['history_steps'] != 10 or frames['rgb_frame_identity'] != ['init_frame', 'history_frame', 'current_frame']:
                raise ValueError('Expected segment initial/t-10/current RGB contract')
            memory = stack.enter_context(SegmentRGBHistory(output / 'baseline_rgb_history.jsonl'))
            record.update(spatial_memory_used=False, keyframes_used=False, privileged_subtask_progress=True, policy_inputs=['initial_RGB', 't_minus_10_RGB', 'current_RGB', 'phase_instruction', 'client_subtask_text', 'object_names'], history_contract='Initial/t-10/current counted per executed retained action waypoint')
            atomic_json(output / 'server_metadata.json', metadata)
            joint_subtasks = metadata.get('joint_subtask_decoding_enabled', False)
            record['history_mode'] = 'segment_history_10'
            sensor = LiveRGB(args.rgb_topic)
            stack.callback(sensor.subscriber.unregister)
            mesh_sampler = None
            if depth_protocol and args.task == 'aerialmanip':
                from benchmark_eval.runtime.temporary_mesh_sampler import TemporaryMeshSampler
                mesh_sampler = TemporaryMeshSampler(calibration_document, getattr(args, 'kit_port', 8228))
                stack.callback(mesh_sampler.close)
            record['perception_mode'] = 'bbox_mesh_depth' if depth_protocol else 'rgb_correction'
            history = deque(maxlen=int(metadata.get('max_history_keyframes', 3)))
            segment_start = None
            cached_observation = None
            phase = 'pick'
            for step in range(args.max_steps):
                if cached_observation is None:
                    origin = nav.execute('capture_origin')['request_id']
                    seq, rgb, stamp = sensor.fresh(time.monotonic())
                    memory.capture(seq, rgb, ros_stamp=stamp, capture_kind='policy_snapshot')
                else:
                    origin, seq, rgb, stamp = cached_observation
                    cached_observation = None
                Image.fromarray(rgb).save(output / 'latest_rgb.png')
                if segment_start is None:
                    segment_start = rgb.copy()
                    Image.fromarray(rgb).save(output / (phase + '_initial_rgb.png'))
                    if not (output / 'initial_rgb.png').exists():
                        Image.fromarray(rgb).save(output / 'initial_rgb.png')
                request = {'protocol': expected_protocol, 'request_id': step, 'obs': memory.observation(rgb), 'task': {'instruction': instructions[phase], 'subtask': evaluator_subtask(args.history_url, 'snapshot', phase), 'catch_target': args.object_name.replace('_', ' '), 'place_target': args.place_target, 'operation': 'grasp' if phase == 'pick' else 'put', 'x500_state': phase == 'place'}}
                record.setdefault('native_policy_requests', []).append({'step': step, 'phase': phase, 'rgb_frame_identity': request['obs']['rgb_frame_identity'], 'executed_action_steps': memory.count, 'subtask': request['task']['subtask'], 'spatial_memory_used': False, 'keyframes_used': False})
                websocket.send(msgpack.packb(request, use_bin_type=True))
                response = msgpack.unpackb(websocket.recv(timeout=120), raw=False)
                response_wall_time = time.time()
                if response.get('error'):
                    raise RuntimeError(response['error'])
                if response.get('request_id') != step:
                    raise ValueError('VLA response request identity mismatch')
                route = response.get('route', {}).get('route')
                record['events'].append({'step': step, 'phase': phase, 'route': route, 'rgb_seq': seq, 'policy_rgb_timestamp_s': stamp, 'response_wall_time_s': response_wall_time, 'subtask': response.get('route', {}).get('subtask_text'), 'subtask_source': response.get('source', {}).get('subtask_source')})
                atomic_json(output / 'result.json', record)
                if route == 'action':
                    action = response['action']
                    horizon = np.asarray(action['horizon'], dtype=float)
                    contract = metadata.get('action', {})
                    if action.get('frame') not in ('ego', 'ego_delta') or action.get('normalized', contract.get('normalized')) is not False or action.get('use_delta_action', contract.get('use_delta_action')) is not False or (horizon.shape != (36, 6)) or (not np.isfinite(horizon).all()):
                        raise ValueError('Require metric 36x6 ego_delta horizon with a shared observation origin')
                    np.save(output / f'action_{step:04d}.npy', horizon)
                    retained = annotation_dedup_indices(horizon) if progress_enabled else list(range(len(horizon)))
                    selected = [retained[i] for i in select_horizon_indices(len(retained), args.horizon_points)]
                    record['events'][-1]['retained_action_indices'] = selected
                    for action_index in selected:
                        point = horizon[action_index]
                        acknowledgement = nav.execute('navigate_body', origin_id=origin, action=point.tolist())
                        record['last_navigation'] = dict(step=step, action_index=action_index, acknowledgement=acknowledgement)
                        atomic_json(output / 'result.json', record)
                        if action_index == selected[-1]:
                            next_origin = nav.execute('capture_origin')['request_id']
                        frame_seq, frame, frame_stamp = sensor.fresh(time.monotonic())
                        memory.capture(frame_seq, frame, ros_stamp=frame_stamp, capture_kind='action_waypoint')
                        if action_index == selected[-1]:
                            cached_observation = (next_origin, frame_seq, frame, frame_stamp)
                    subtask = response.get('route', {}).get('subtask_text')
                    if not progress_enabled and subtask and (subtask != record.get('last_subtask')):
                        if record.get('last_subtask') is not None:
                            history.append(segment_start)
                        segment_start, record['last_subtask'] = (rgb.copy(), subtask)
                    continue
                if route != 'manipulation':
                    raise ValueError(f'Unsupported VLA route: {route!r}')
                marker = nav.execute('mark_manipulation', phase=phase)
                record.setdefault('first_manipulation', {})[phase] = {'step': step, 'rgb_seq': seq, 'policy_rgb_timestamp_s': stamp, 'response_wall_time_s': response_wall_time, 'snapshot_ack_wall_time_s': time.time(), 'snapshot_request_id': marker['request_id']}
                atomic_json(output / 'result.json', record)
                if progress_enabled:
                    history_control(args.history_url, 'pause', phase)
                if args.task == 'nav':
                    record.setdefault('navigation_manipulation_markers', []).append(phase)
                    if phase == 'place':
                        record['status'] = 'navigation_routes_completed_without_manipulation'
                        record['operations_completed'] = ['nav_pick_route', 'nav_place_route']
                        return record
                    phase = 'place'
                    if progress_enabled:
                        history_control(args.history_url, 'resume', phase)
                    memory.reset_segment()
                    history.clear()
                    segment_start = None
                    record.pop('last_subtask', None)
                    continue
                record['active_stage'] = 'freeze_base'
                record[phase + '_freeze'] = arm.execute('freeze_base')
                record['active_stage'] = 'perception_rgb'
                perception_deadline = time.monotonic() + getattr(args, 'perception_timeout', 90)
                if mesh_sampler is not None:
                    original = mesh_sampler.begin(perception_deadline)
                    rgb, stamp = (original['rgb'], original['wall_stamp'])
                    seq = sensor.sequence
                else:
                    seq, rgb, stamp = sensor.fresh(time.monotonic())
                Image.fromarray(rgb).save(output / (phase + '_rgb.png'))
                encoded = image_base64(rgb)
                target_name = args.object_name if phase == 'pick' else args.place_target
                default_target_text = target_name.replace('_', ' ')
                target_text = (args.grounding_target if phase == 'pick' else args.place_grounding_target) or default_target_text
                record.setdefault('grounding_target_text', {})[phase] = target_text
                record['active_stage'] = 'grounding'
                atomic_json(output / 'result.json', record)
                box = grounding_request(args.grounding, {'image_base64': encoded, 'target': target_text, 'phase': phase, 'request_id': f'{phase}-{seq}'}, timeout=min(getattr(args, 'grounding_timeout', 30), max(0.001, perception_deadline - time.monotonic())))
                bbox = require_grounding_box(box, rgb.shape[1], rgb.shape[0])
                payload = {'image_base64': encoded, 'bbox_xyxy': bbox, 'object_name': target_name, 'phase': phase}
                if mesh_sampler is not None:
                    record['active_stage'] = 'temporary_mesh_depth'
                    measured, capture = mesh_sampler.capture(output / (phase + '_mesh_depth'), perception_deadline)
                    if not np.allclose(measured['K'], original['K'], rtol=0, atol=1e-06):
                        raise RuntimeError('Camera intrinsics changed between original RGB and mesh depth')
                    buffer = BytesIO()
                    np.savez_compressed(buffer, depth_m=measured['depth'])
                    payload.update(schema_version=3, request_id=f'{phase}-{seq}', depth_npz_base64=base64.b64encode(buffer.getvalue()).decode('ascii'), depth_camera_intrinsics=measured['K'].tolist(), depth_registration='rgb_optical_registered', depth_semantics='axial_z_m', deadline_unix_s=time.time() + max(0, perception_deadline - time.monotonic()), alignment={k: capture['alignment'][k] for k in ('stationary_exposure_bracket_verified', 'camera_matrix_max_abs_difference', 'original_rgb_motion_epoch', 'mesh_depth_motion_epoch')})
                    record[phase + '_mesh_capture'] = capture
                record['active_stage'] = 'correction_server'
                remaining = perception_deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('Perception budget exhausted before correction')
                correction = post(args.correction, payload, timeout=remaining)
                if mesh_sampler is not None:
                    if time.monotonic() > perception_deadline:
                        raise RuntimeError('Perception budget exhausted after server response')
                    if correction.get('schema_version') != 3 or correction.get('request_id') != payload['request_id'] or correction.get('phase') != phase:
                        raise ValueError('Depth server response identity/schema mismatch')
                    center_base = camera_point_to_base(correction, calibration_document)
                else:
                    if correction.get('frame') != 'training_uav_body':
                        raise ValueError('Correction output frame mismatch')
                    point = np.asarray(correction['point_body_m'], dtype=float)
                    if point.shape != (3,) or not np.isfinite(point).all():
                        raise ValueError('Invalid correction point')
                    center_base = (calibration @ np.r_[point, 1])[:3]
                record[phase + '_perception'] = dict(grounding=box, grounding_target_text=target_text, correction=correction, target_center_base_m=center_base.tolist())
                atomic_json(output / 'result.json', record)
                record['active_stage'] = 'arm_' + phase
                receipt = arm.execute(phase + '_base', tcp_position=center_base.tolist())
                record[phase] = receipt
                if phase == 'place':
                    record['status'] = 'assisted_pick_place_completed'
                    record['manipulation_sequence_completed'] = True
                    record['operations_completed'] = ['pick', 'carry_navigation', 'place']
                    record['task_success'] = None
                    record['physical_grasp_verified'] = False
                    return record
                if receipt.get('grasp_verified') is not True:
                    raise RuntimeError('Pickup receipt lacks assisted grasp verification; cannot start carry')
                record['assisted_grasp_verified'] = True
                record['release_after_pick'] = arm.execute('release_base')
                phase = 'place'
                if progress_enabled:
                    history_control(args.history_url, 'resume', phase)
                memory.reset_segment()
                history.clear()
                segment_start = None
                record.pop('last_subtask', None)
            raise RuntimeError('VLA navigation step limit reached without MANIP')
    except Exception as exc:
        record.update(status='failed', failed_phase=locals().get('phase'), failed_stage=record.get('active_stage'), error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if sensor is not None:
            sensor.subscriber.unregister()
        atomic_json(output / 'result.json', record)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('instruction', 'object-name', 'place-target', 'output', 'navigation-request', 'navigation-response', 'manipulation-request', 'manipulation-response'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--history-mode', choices=('segment_history',), default='segment_history')
    parser.add_argument('--history-url', default='http://127.0.0.1:8130')
    parser.add_argument('--calibration')
    parser.add_argument('--vla', default='ws://127.0.0.1:8117')
    parser.add_argument('--grounding', default='http://127.0.0.1:8124/predict')
    parser.add_argument('--correction', default='http://127.0.0.1:8123/predict')
    parser.add_argument('--rgb-topic', default='/x500_camera/image/rgb/raw')
    parser.add_argument('--max-steps', type=int, default=100)
    parser.add_argument('--navigation-timeout', type=float, default=35)
    parser.add_argument('--manipulation-timeout', type=float, default=120)
    parser.add_argument('--grounding-timeout', type=float, default=30, help='Single bounded bbox inference; no box or timeout aborts this trajectory')
    parser.add_argument('--grounding-target')
    parser.add_argument('--perception-mode', choices=('rgb_correction', 'bbox_mesh_depth'), default='rgb_correction')
    parser.add_argument('--perception-timeout', type=float, default=90)
    parser.add_argument('--kit-port', type=int, default=8228)
    parser.add_argument('--place-grounding-target')
    parser.add_argument('--task', choices=('nav', 'aerialmanip'), default='nav')
    parser.add_argument('--horizon-points', type=int, default=0, help='Patch50k evaluated contract: 0 executes all 36 points')
    print(json.dumps(run(parser.parse_args()), indent=2))
if __name__ == '__main__':
    main()
