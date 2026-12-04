"""RGB-only two-stage navigation. MANIP is a stop marker; no robot operation is executed."""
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
        (self.request, self.response) = (Path(request), Path(response))
        (self.schema, self.timeout) = (schema, timeout)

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
        (self.sequence, self.latest) = (0, None)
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
            (seq, rgb, received, stamp) = self.latest
            if rgb.shape != (480, 640, 3):
                raise ValueError(f'Navigation model requires 640x480 RGB, got {rgb.shape}')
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

def run(args):
    import msgpack
    import msgpack_numpy
    from websockets.sync.client import connect
    from benchmark_eval.client.horizon import select_horizon_indices
    msgpack_numpy.patch()
    annotation_history = False
    baseline_history = True
    progress_enabled = annotation_history or baseline_history
    history_control = evaluator_subtask if baseline_history else evaluator_history
    if progress_enabled and (not getattr(args, 'history_url', None)):
        raise ValueError('Annotation history requires evaluator endpoint')
    calibration = load_calibration(args.calibration) if args.calibration else None
    from benchmark_eval.client.two_segment_input import split_two_segment_instruction
    (pick_instruction, place_instruction) = split_two_segment_instruction(args.instruction)
    instructions = {'pick': pick_instruction, 'place': place_instruction}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    nav = Mailbox(args.navigation_request, args.navigation_response, 'benchmark.relative_navigation.v1', args.navigation_timeout)
    sensor = None
    record = dict(scope='nav', navigation_stop_protocol='first_MANIP_native_pose_v1', phase_instructions=instructions, policy_inputs=['RGB', 'instruction', 'object_names', 'segment_RGB_history'], scene_state_sent=False, ego_used=False, teleport_used=True, events=[])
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
            history = deque(maxlen=int(metadata.get('max_history_keyframes', 3)))
            segment_start = None
            cached_observation = None
            phase = 'pick'
            for step in range(args.max_steps):
                if cached_observation is None:
                    origin = nav.execute('capture_origin')['request_id']
                    (seq, rgb, stamp) = sensor.fresh(time.monotonic())
                    memory.capture(seq, rgb, ros_stamp=stamp, capture_kind='policy_snapshot')
                else:
                    (origin, seq, rgb, stamp) = cached_observation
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
                        (frame_seq, frame, frame_stamp) = sensor.fresh(time.monotonic())
                        memory.capture(frame_seq, frame, ros_stamp=frame_stamp, capture_kind='action_waypoint')
                        if action_index == selected[-1]:
                            cached_observation = (next_origin, frame_seq, frame, frame_stamp)
                    subtask = response.get('route', {}).get('subtask_text')
                    if not progress_enabled and subtask and (subtask != record.get('last_subtask')):
                        if record.get('last_subtask') is not None:
                            history.append(segment_start)
                        (segment_start, record['last_subtask']) = (rgb.copy(), subtask)
                    continue
                if route != 'manipulation':
                    raise ValueError(f'Unsupported VLA route: {route!r}')
                marker = nav.execute('mark_manipulation', phase=phase)
                record.setdefault('first_manipulation', {})[phase] = {'step': step, 'rgb_seq': seq, 'policy_rgb_timestamp_s': stamp, 'response_wall_time_s': response_wall_time, 'snapshot_ack_wall_time_s': time.time(), 'snapshot_request_id': marker['request_id']}
                atomic_json(output / 'result.json', record)
                if progress_enabled:
                    history_control(args.history_url, 'pause', phase)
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
    for name in ('instruction', 'object-name', 'place-target', 'output', 'navigation-request', 'navigation-response'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--history-mode', choices=('segment_history',), default='segment_history')
    parser.add_argument('--history-url', default='http://127.0.0.1:8130')
    parser.add_argument('--calibration')
    parser.add_argument('--vla', default='ws://127.0.0.1:8117')
    parser.add_argument('--rgb-topic', default='/x500_camera/image/rgb/raw')
    parser.add_argument('--max-steps', type=int, default=100)
    parser.add_argument('--navigation-timeout', type=float, default=35)
    parser.add_argument('--task', choices=('nav',), default='nav')
    parser.add_argument('--horizon-points', type=int, default=0, help='Patch50k evaluated contract: 0 executes all 36 points')
    print(json.dumps(run(parser.parse_args()), indent=2))
if __name__ == '__main__':
    main()
