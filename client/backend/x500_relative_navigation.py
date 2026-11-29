"""Relative VLA action mailbox using explicitly authorized teleport navigation.

The policy sees only acknowledgements. Native body state is kept inside this
actuator adapter. All points of one action horizon share its captured origin.
"""
import json
import math
import os
from pathlib import Path
import time

import numpy as np


def rotation_xyzw(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-3:
        raise ValueError('Invalid native body quaternion')
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def target_from_training_delta(start, start_rotation, action, calibration):
    """Conjugate the training-body motion through its fixed base extrinsic."""
    yaw = float(action[5])
    c, s = math.cos(yaw), math.sin(yaw)
    yaw_rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    rotation, offset = calibration[:3, :3], calibration[:3, 3]
    return start + start_rotation @ (rotation @ action[:3] + offset - yaw_rotation @ offset)


class RelativeNavigation:
    def __init__(self, config):
        self.request_file = Path(config['request_file'])
        if config.get('mode') != 'teleport':
            raise ValueError('Relative navigation requires explicit mode=teleport')
        self.calibration = np.asarray(config['T_base_training_body'], dtype=float)
        if (self.calibration.shape != (4, 4) or not np.isfinite(self.calibration).all()
                or not np.allclose(self.calibration[3], [0, 0, 0, 1])
                or not np.allclose(self.calibration[:3, :3], np.diag([-1., -1., 1.]), atol=1e-6)):
            raise ValueError('Navigation requires measured yaw-pi base/training-body extrinsic')
        self.response_file = Path(config['response_file'])
        self.token_snapshot_file = self.request_file.parent/'navigation_token_snapshots.json'
        if self.request_file == self.response_file:
            raise ValueError('Navigation mailbox paths must differ')
        self.position_tolerance = float(config.get('position_tolerance_m', .10))
        self.yaw_tolerance = float(config.get('yaw_tolerance_rad', .10))
        self.speed_tolerance = float(config.get('speed_tolerance_mps', .10))
        self.timeout = float(config.get('timeout_s', 30))
        self.last_id = self.active = self.origin = None
        self.settled = 0.

    def reply(self, request, status, **extra):
        value = {'schema_version': 'benchmark.relative_navigation.v1',
                 'request_id': request['request_id'], 'operation': request['operation'],
                 'status': status, **extra}
        self.response_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.response_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, allow_nan=False))
        os.replace(temporary, self.response_file)

    def mark_manipulation(self, request, position, rotation, read_started, read_finished):
        if set(request) != {'schema_version', 'request_id', 'operation', 'phase'}:
            raise ValueError('mark_manipulation requires only phase; state and targets are evaluator-only')
        phase = request['phase']
        if phase not in ('pick', 'place'):
            raise ValueError('mark_manipulation phase must be pick or place')
        document = {'schema_version': 1, 'tokens': []}
        if self.token_snapshot_file.exists():
            document = json.loads(self.token_snapshot_file.read_text())
            if (not isinstance(document, dict) or document.get('schema_version') != 1
                    or not isinstance(document.get('tokens'), list)):
                raise ValueError('Invalid existing navigation token snapshots')
        if any(token['phase'] == phase for token in document['tokens']):
            raise ValueError('First MANIP snapshot already exists for phase: ' + phase)
        base = np.eye(4)
        base[:3, :3], base[:3, 3] = rotation, position
        document['tokens'].append({
            'phase': phase, 'request_id': request['request_id'],
            'timestamp_s': read_started, 'source': 'first_MANIP_native_pose',
            'native_state_read_started_wall_time_s': read_started,
            'native_state_read_finished_wall_time_s': read_finished,
            'request_observed_wall_time_s': time.time(),
            'timing_semantics': 'First runtime callback handling mark_manipulation; not the VLA response instant',
            'world_from_actual_base': base.tolist(),
            'T_base_training_body': self.calibration.tolist(),
            'world_from_training_body': (base @ self.calibration).tolist(),
            'matrix_convention': 'column_vector', 'base_frame': 'actual_native_base_link',
            'position_units': 'm', 'ground_truth_access': 'evaluator_only',
        })
        self.token_snapshot_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.token_snapshot_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(document, allow_nan=False, indent=2))
        os.replace(temporary, self.token_snapshot_file)
        # The ACK contains no pose, scene target, calibration, or score.
        self.reply(request, 'success', timestamp_s=read_started)

    def step(self, controller, dt):
        if not controller._resolve_handles():
            return
        read_started = time.time()
        position, quaternion, velocity, _ = controller._read_state()
        read_finished = time.time()
        rotation = rotation_xyzw(quaternion)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        if self.request_file.exists():
            request = json.loads(self.request_file.read_text())
            if request.get('request_id') != self.last_id:
                self.last_id = request.get('request_id')
                try:
                    if not self.last_id or request.get('schema_version') != 'benchmark.relative_navigation.v1':
                        raise ValueError('Invalid navigation request identity/schema')
                    if self.active is not None:
                        raise RuntimeError('Previous navigation operation is still running')
                    if controller._eval_manipulation_owner != 'navigation':
                        raise RuntimeError('Navigation does not own the robot')
                    if request['operation'] == 'mark_manipulation':
                        self.mark_manipulation(request, position, rotation, read_started, read_finished)
                        return
                    if request['operation'] == 'capture_origin':
                        if set(request) != {'schema_version', 'request_id', 'operation'}:
                            raise ValueError('capture_origin takes no state or targets')
                        self.origin = (self.last_id, position.copy(), rotation.copy(), yaw)
                        target, target_yaw = position.copy(), yaw
                    elif request['operation'] == 'navigate_body':
                        if set(request) != {'schema_version', 'request_id', 'operation', 'origin_id', 'action'}:
                            raise ValueError('navigate_body requires only origin_id and relative action')
                        if self.origin is None or request['origin_id'] != self.origin[0]:
                            raise ValueError('Navigation origin is stale or missing')
                        action = np.asarray(request['action'], dtype=float)
                        if action.shape != (6,) or not np.isfinite(action).all():
                            raise ValueError('Action must contain six finite metric/radian values')
                        _, start, start_rotation, start_yaw = self.origin
                        target = target_from_training_delta(start, start_rotation, action, self.calibration)
                        target_yaw = start_yaw + action[5]
                    else:
                        raise ValueError('Unsupported relative navigation operation')
                    controller._teleport_relative_navigation(target, target_yaw)
                    self.target, self.target_yaw = target, target_yaw
                    self.active, self.started, self.settled = request, time.monotonic(), 0.
                    self.reply(request, 'running')
                except Exception as exc:
                    self.reply(request, 'error', error=str(exc))
                    raise
        if self.active is not None:
            yaw_error = math.atan2(math.sin(self.target_yaw-yaw), math.cos(self.target_yaw-yaw))
            reached = (np.linalg.norm(self.target-position) <= 1e-4 and abs(yaw_error) <= 1e-4)
            if reached:
                if self.active['operation'] == 'capture_origin':
                    self.origin = (self.active['request_id'], position.copy(), rotation.copy(), yaw)
                self.reply(self.active, 'success', actuator='kinematic_teleport',
                           simulated_flight=False)
                self.active = None
            elif time.monotonic()-self.started > self.timeout:
                self.reply(self.active, 'error', error='Relative teleport acknowledgement timed out')
                self.active = None
                raise TimeoutError('Relative teleport acknowledgement timed out')
