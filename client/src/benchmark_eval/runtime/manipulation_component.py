"""Source-backed X500 component test, with no VLA or runtime teleport.

Preparation records explicit pre-Play diagnostic robot/target offsets in an
isolated effective config. Execution connects to an already launched stack, verifies
native stability, then requests physical pickup, EGO carry and placement.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import time
import uuid
from typing import Any

from benchmark_eval.client.manipulation_service import ManipulationService, tcp_coordinates
from benchmark_eval.config import dump_yaml, load_rendered_config
from benchmark_eval.manipulation import apply_manipulation_mode, bind_manipulation_runtime


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(field+' must be a finite number')
    return float(value)


def waypoint_pose(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(field+' must be a waypoint mapping')
    position = tcp_coordinates(value.get('position'))
    if value.get('yaw_rad') is not None and value.get('yaw_deg') is not None:
        raise ValueError(field+' cannot contain both yaw_rad and yaw_deg')
    if value.get('yaw_rad') is not None:
        yaw = _number(value['yaw_rad'], field+'.yaw_rad')
    elif value.get('yaw_deg') is not None:
        yaw = math.radians(_number(value['yaw_deg'], field+'.yaw_deg'))
    else:
        raise ValueError(field+' requires an explicit source yaw')
    return {'role': str(value.get('role', '')), 'position': position, 'yaw_rad': yaw}


def source_route(config: dict[str, Any], *, grasp_waypoint_index: int | None = None,
                 place_waypoint_index: int | None = None) -> tuple[dict[str, Any], list[dict[str, Any]], list[float]]:
    trajectory = config.get('trajectory')
    if not isinstance(trajectory, dict) or not str(trajectory.get('trajectory_id', '')).strip():
        raise ValueError('component requires a real effective trajectory with trajectory_id')
    waypoints = trajectory.get('waypoints')
    if not isinstance(waypoints, list):
        raise ValueError('effective trajectory has no source waypoints')
    if any(not isinstance(item, dict) for item in waypoints):
        raise ValueError('every effective source waypoint must be a mapping')
    if grasp_waypoint_index is not None or place_waypoint_index is not None:
        indices = (grasp_waypoint_index, place_waypoint_index)
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(waypoints) for i in indices):
            raise ValueError('explicit grasp/place indices must both identify real source waypoints')
        pick_indices, place_indices = [grasp_waypoint_index], [place_waypoint_index]
    else:
        pick_indices = [i for i, item in enumerate(waypoints) if item.get('role') == 'grasp']
        place_indices = [i for i, item in enumerate(waypoints) if item.get('role') == 'place']
    if len(pick_indices) != 1 or len(place_indices) != 1 or pick_indices[0] >= place_indices[0]:
        raise ValueError('component requires one explicit grasp waypoint followed by one explicit place waypoint')
    grasp = waypoint_pose(waypoints[pick_indices[0]], 'grasp waypoint')
    carry = [waypoint_pose(item, f'carry waypoint {index}')
             for index, item in enumerate(waypoints[pick_indices[0]+1:place_indices[0]+1])]
    # Effective configs produced by config_builder flatten this reference;
    # standalone source configs retain the explicitly named targets mapping.
    targets = trajectory.get('targets', {})
    if not isinstance(targets, dict):
        raise ValueError('trajectory targets must be a mapping')
    flat = trajectory.get('place_target_position')
    nested = targets.get('place_target_position')
    if flat is None and nested is None:
        raise ValueError('component requires the trajectory place_target_position reference')
    if flat is not None and nested is not None and tcp_coordinates(flat) != tcp_coordinates(nested):
        raise ValueError('effective and source Place Position references disagree')
    return grasp, carry, tcp_coordinates(flat if flat is not None else nested)


def prepare_component(source: Path, output: Path, *, pick_only: bool = False,
                      grasp_waypoint_index: int | None = None,
                      place_waypoint_index: int | None = None,
                      initial_offset_world_m: list[float] | None = None,
                      carry_offset_world_m: list[float] | None = None,
                      target_initial_offset_world_m: list[float] | None = None) -> dict[str, Any]:
    source, output = source.expanduser().resolve(), output.expanduser().resolve()
    manifest_file = output / 'component_manifest.json'
    effective_file = output / 'component.eval_config.yaml'
    if manifest_file.exists() or effective_file.exists():
        raise FileExistsError('component output already contains prepared state; use a new isolated output directory')
    config, _ = load_rendered_config(source)
    grasp, carry, place = source_route(config, grasp_waypoint_index=grasp_waypoint_index,
                                      place_waypoint_index=place_waypoint_index)
    source_grasp = copy.deepcopy(grasp)
    source_carry = copy.deepcopy(carry)
    offset = tcp_coordinates([0., 0., 0.] if initial_offset_world_m is None else initial_offset_world_m)
    carry_offset = tcp_coordinates([0., 0., 0.] if carry_offset_world_m is None else carry_offset_world_m)
    target_offset = tcp_coordinates([0., 0., 0.] if target_initial_offset_world_m is None else target_initial_offset_world_m)
    grasp = copy.deepcopy(grasp)
    grasp['position'] = [value + delta for value, delta in zip(grasp['position'], offset)]
    carry = copy.deepcopy(carry)
    for pose in carry:
        pose['position'] = [value + delta for value, delta in zip(pose['position'], carry_offset)]
    carry_diagnostics = {'source_carry_waypoints': source_carry,
                         'carry_offset_world_m': carry_offset, 'route_modified': any(carry_offset)}
    config = copy.deepcopy(config)
    apply_manipulation_mode(config, 'pick' if pick_only else 'manip')
    bounds_paths = set()
    for source_environment in (config.get('common_env', {}), *(
            config.get(name, {}).get('env', {}) for name in ('simulator', 'planner', 'pose_init', 'loop'))):
        value = source_environment.get('EGO_EXPLORE_PARA_PATH')
        if value not in (None, ''):
            candidate = Path(str(value)).expanduser()
            bounds_paths.add(candidate.resolve() if candidate.is_absolute() else (source.parent / candidate).resolve())
    if len(bounds_paths) > 1:
        raise ValueError('source config contains inconsistent EGO bounds parameter paths')
    bounds_source = next(iter(bounds_paths), None)
    if bounds_source is not None and not bounds_source.is_file():
        raise FileNotFoundError('source EGO bounds parameter file does not exist: '+str(bounds_source))
    output.mkdir(parents=True, exist_ok=True)
    runtime = output / 'runtime'
    initial = [*grasp['position'], grasp['yaw_rad']]
    environment = {
        'BENCHMARK_EVAL_INITIAL_POSE': ','.join(map(str, initial)),
        'BENCHMARK_EVAL_STACK_ROOT': str(output),
        'BENCHMARK_SIM_READY_FILE': str(runtime / 'simulator.ready.json'),
        'BENCHMARK_PLANNER_RUNTIME_ROOT': str(runtime / 'planner'),
        'BENCHMARK_PLANNER_READY_FILE': str(runtime / 'planner' / 'planner.ready.json'),
        'VISUALFM_MODEL_STATE_FILE': str(runtime / 'model_state.json'),
        'BENCHMARK_EVAL_POSE_INIT_MODEL_STATE_FILE': str(runtime / 'model_state.json'),
        'VISUALFM_GOAL_EVENT_FILE': str(runtime / 'goal_event.json'),
        'VISUALFM_SCENE_OBJECT_COMMAND_FILE': str(runtime / 'scene_object_command.json'),
        'VISUALFM_SCENE_OBJECT_COMMAND_STATE_FILE': str(runtime / 'scene_object_command_state.json'),
        'STARVLA_POLICY_EGO_PARAMS': ' '.join(map(str, [*grasp['position'], 0., 0., 0., grasp['yaw_rad']])),
        'STARVLA_SAVE_OBS': '0', 'STARVLA_OBS_SAVE_DIR': '',
        'BENCHMARK_EVAL_USE_EGO': '1', 'BENCHMARK_EVAL_TRANSPORT_TO_WAYPOINT': '0',
        'BENCHMARK_EVAL_KINEMATIC_TELEPORT': '0', 'EGO_MAP_ONLY': '0',
        'BENCHMARK_EVAL_COMPONENT_SCOPE': 'pick_only' if pick_only else 'pick_carry_place',
        'BENCHMARK_EVAL_COMPONENT_TARGET_INITIAL_OFFSET_WORLD_M': ','.join(map(str, target_offset)),
    }
    bounds_record = None
    if bounds_source is not None:
        contents = bounds_source.read_bytes()
        bounds_destination = output / 'ego_explore_para.yaml'
        with bounds_destination.open('xb') as stream:
            stream.write(contents)
        environment['EGO_EXPLORE_PARA_PATH'] = str(bounds_destination)
        bounds_record = {'source': str(bounds_source), 'component_copy': str(bounds_destination),
                         'sha256': hashlib.sha256(contents).hexdigest()}
    config.setdefault('common_env', {}).update(environment)
    for name in ('simulator', 'planner', 'pose_init', 'loop'):
        config.setdefault(name, {}).setdefault('env', {}).update(environment)
    config['simulator']['ready_command'] = ['test', '-f', environment['BENCHMARK_SIM_READY_FILE']]
    config['planner']['ready_command'] = ['test', '-f', environment['BENCHMARK_PLANNER_READY_FILE']]
    config.setdefault('vars', {}).update(results_dir=str(output), trajectory_dir=str(output))
    config.setdefault('eval_options', {}).update(results_dir=str(output), save_observations=False)
    # The harness never calls pose_init. Initial placement is performed once by
    # isaacsim_x500_runtime before Play; carry movement uses only EGO goals.
    config['pose_init']['enabled'] = False
    config['pose_init']['command'] = []
    # Starting this prepared stack must never accidentally launch a VLA loop.
    # The operator runs this module's --run phase separately after readiness.
    config['loop']['enabled'] = False
    config['loop']['command'] = []
    bind_manipulation_runtime(config, output)
    loop_env = config['loop']['env']
    source_binding = loop_env.get('STARVLA_GRASP_SCENE_OBJECT_NAME', '')
    if not str(source_binding).strip():
        raise ValueError('effective config has no bound source grasp object')
    source_target_reference = {'object_name': str(source_binding),
        'source_scene': config.get('annotation', {}).get('scene_usda'), 'source_config': str(source)}
    target_initialization = {'source_target_reference': source_target_reference,
        'test_target_initial_world_offset': target_offset, 'scene_modified': any(target_offset),
        'target_initialization_receipt_file': str(runtime / 'component_target_initialization.json')}
    config['component_test'] = {
        'scope': 'manipulation_component', 'vla_evaluated': False,
        'navigation_to_pickup_skipped': True, 'initialization_only': True,
        'initial_pose_at_grasp': initial, 'source_config': str(source),
        'source_grasp_waypoint': source_grasp, 'test_initial_world_offset': offset,
        **carry_diagnostics, 'carry_waypoints': carry,
        **target_initialization,
    }
    dump_yaml(config, effective_file)
    manifest = {
        'schema_version': 'benchmark.manipulation.component.v1',
        'created_at': time.time(), 'source_config': str(source),
        'source_config_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'component_config': str(effective_file),
        'component_config_sha256': hashlib.sha256(effective_file.read_bytes()).hexdigest(),
        'trajectory_id': config['trajectory']['trajectory_id'],
        'scope': 'manipulation_component', 'vla_evaluated': False,
        'navigation_to_pickup_skipped': True, 'initialization_only': True,
        'initial_pose_at_grasp': initial, 'grasp_waypoint': grasp,
        'source_grasp_waypoint': source_grasp, 'test_initial_world_offset': offset,
        **carry_diagnostics,
        **target_initialization,
        'waypoint_selection': {'source': 'semantic_roles' if grasp_waypoint_index is None else 'explicit_source_indices',
                               'grasp_index': grasp_waypoint_index, 'place_index': place_waypoint_index},
        'carry_waypoints': carry, 'place_position_reference_world_m': place,
        'pick_only': bool(pick_only), 'model_state_file': environment['VISUALFM_MODEL_STATE_FILE'],
        'manipulation_request_file': loop_env['BENCHMARK_EVAL_MANIPULATION_REQUEST_FILE'],
        'manipulation_response_file': loop_env['BENCHMARK_EVAL_MANIPULATION_RESPONSE_FILE'],
        'native_request_file': str(runtime / 'x500_grasp_request.json'),
        'native_response_file': str(runtime / 'x500_grasp_response.json'),
        'result_file': str(output / 'component_result.json'),
        'trace_file': str(output / 'component_state_trace.jsonl'),
        'ego_bounds_parameters': bounds_record,
    }
    atomic_json(manifest_file, manifest)
    return manifest


def load_manifest(source: Path, output: Path) -> dict[str, Any]:
    manifest = json.loads((output / 'component_manifest.json').read_text())
    if manifest.get('schema_version') != 'benchmark.manipulation.component.v1':
        raise ValueError('unsupported component manifest schema')
    if str(source.expanduser().resolve()) not in {manifest['source_config'], manifest['component_config']}:
        raise ValueError('--config does not match the prepared real trajectory config')
    path = Path(manifest['component_config'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['component_config_sha256']:
        raise ValueError('prepared component config changed; create a fresh isolated component run')
    return manifest


def read_native_state(path: Path, *, max_age_s: float, now: float | None = None) -> dict[str, Any]:
    state = json.loads(path.read_text())
    if not isinstance(state, dict):
        raise ValueError('model state must be a mapping')
    stamp = _number(state.get('timestamp'), 'model-state timestamp')
    age = (time.time() if now is None else now)-stamp
    if age < -.05 or age > max_age_s:
        raise RuntimeError(f'native model state is stale: age={age:.3f}s')
    control = state.get('control_telemetry')
    if not isinstance(control, dict) or control.get('robot_kind') != 'x500_so100':
        raise ValueError('component requires native X500 telemetry')
    if control.get('physical_control_valid') is not True:
        raise RuntimeError(str(control.get('physical_control_error') or 'physical controller is invalid'))
    for field, size in (('state_position', 3), ('state_orientation_xyzw', 4),
                        ('state_linear_velocity_world', 3), ('state_angular_velocity_world', 3)):
        value = state.get(field)
        if not isinstance(value, list) or len(value) != size:
            raise ValueError('native '+field+' is unavailable')
        for item in value:
            _number(item, field)
    norm = math.sqrt(sum(v*v for v in state['state_orientation_xyzw']))
    if abs(norm-1.0) > .001:
        raise ValueError('native state quaternion must have unit length')
    return state


def state_heading(state: dict[str, Any]) -> float:
    x, y, z, w = state['state_orientation_xyzw']
    body_yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    offset = _number(state['control_telemetry'].get('body_to_task_front_yaw_rad'), 'body-to-task heading offset')
    value = body_yaw+offset
    return math.atan2(math.sin(value), math.cos(value))


def require_retained_grasp(state: dict[str, Any]) -> None:
    telemetry = state['control_telemetry']
    evidence = telemetry.get('contact_evidence', {})
    if telemetry.get('execution_mode') == 'assisted':
        if (evidence.get('grip_retained') is not True or
                evidence.get('assisted_attachment_verified') is not True or
                evidence.get('physical_grasp_verified') is not False):
            raise RuntimeError('assisted USD attachment was lost or its evidence is invalid during carry')
        return
    if evidence.get('grip_retained') is not True or evidence.get('lift_milestone_verified') is not True:
        raise RuntimeError('native grip retention or verified lift was lost during physical carry')


class StableNativePose:
    def __init__(self, pose: dict[str, Any], *, position_tolerance_m=.02,
                 yaw_tolerance_rad=.05, velocity_tolerance_m_s=.03,
                 angular_velocity_tolerance_rad_s=.03, hold_s=.5):
        self.pose = pose
        self.position_tolerance_m, self.yaw_tolerance_rad = position_tolerance_m, yaw_tolerance_rad
        self.velocity_tolerance_m_s = velocity_tolerance_m_s
        self.angular_velocity_tolerance_rad_s = angular_velocity_tolerance_rad_s
        self.hold_s, self.started, self.previous_stamp = hold_s, None, None

    def update(self, state: dict[str, Any]) -> bool:
        stamp = state['timestamp']
        if self.previous_stamp is not None and stamp <= self.previous_stamp:
            return False
        self.previous_stamp = stamp
        position_error = math.sqrt(sum((a-b)**2 for a, b in zip(state['state_position'], self.pose['position'])))
        delta = state_heading(state)-self.pose['yaw_rad']
        yaw_error = abs(math.atan2(math.sin(delta), math.cos(delta)))
        speed = math.sqrt(sum(v*v for v in state['state_linear_velocity_world']))
        angular = math.sqrt(sum(v*v for v in state['state_angular_velocity_world']))
        stable = (position_error <= self.position_tolerance_m and yaw_error <= self.yaw_tolerance_rad
                  and speed <= self.velocity_tolerance_m_s and angular <= self.angular_velocity_tolerance_rad_s)
        if not stable:
            self.started = None
            return False
        if self.started is None:
            self.started = stamp
        return stamp-self.started >= self.hold_s


class ComponentRun:
    def __init__(self, manifest: dict[str, Any], *, operation_timeout_s=3600.,
                 navigation_timeout_s=600., startup_timeout_s=120., state_max_age_s=15.):
        self.manifest = manifest
        self.operation_timeout_s, self.navigation_timeout_s = operation_timeout_s, navigation_timeout_s
        self.startup_timeout_s, self.state_max_age_s = startup_timeout_s, state_max_age_s
        self.cancelled = False
        self.monitor_error = None
        self.stage = 'initial_state'
        self.last_state = None
        self._last_trace_stamp = None
        self.result = {**{k: manifest[k] for k in ('trajectory_id', 'scope', 'vla_evaluated',
            'navigation_to_pickup_skipped', 'initialization_only', 'initial_pose_at_grasp', 'pick_only')},
            'schema_version': 'benchmark.manipulation.component.result.v1',
            'started_at': time.time(), 'mission_pass': False, 'component_execution_pass': False,
            'prepare_pick_tcp': {}, 'pick': {}, 'carry': [], 'place': {},
            'place_position_reference_world_m': manifest['place_position_reference_world_m']}
        for key in ('source_target_reference', 'test_target_initial_world_offset', 'scene_modified',
                    'target_initialization_receipt_file', 'source_carry_waypoints',
                    'carry_offset_world_m', 'route_modified'):
            if key in manifest:
                self.result[key] = copy.deepcopy(manifest[key])

    def _state(self) -> dict[str, Any]:
        state = read_native_state(Path(self.manifest['model_state_file']), max_age_s=self.state_max_age_s)
        self.last_state = state
        if state['timestamp'] != self._last_trace_stamp:
            with Path(self.manifest['trace_file']).open('a') as stream:
                stream.write(json.dumps({'stage': self.stage, 'received_at': time.time(), 'state': state},
                                        allow_nan=False)+'\n')
            self._last_trace_stamp = state['timestamp']
        return state

    async def _trace(self):
        while not self.cancelled:
            try:
                self._state()
            except Exception as exc:
                self.monitor_error = str(exc)
                self.cancelled = True
                return
            await asyncio.sleep(.1)

    async def _wait_pose(self, pose, timeout, *, carrying=False):
        stable = StableNativePose(pose)
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline and not self.cancelled:
            try:
                state = self._state()
            except FileNotFoundError:
                await asyncio.sleep(.1)
                continue
            if carrying:
                require_retained_grasp(state)
            telemetry = state['control_telemetry'].get('evaluation_manipulation', {})
            ready = (telemetry.get('frame') == 'world' and telemetry.get('units') == 'm'
                     and telemetry.get('owner') == 'navigation'
                     and (carrying or telemetry.get('requires_preparation') is True))
            if ready and stable.update(state):
                return state
            await asyncio.sleep(.1)
        raise TimeoutError('native pose did not settle: '+json.dumps(pose))

    async def _publish_carry_goal(self, pose: dict[str, Any]) -> dict[str, Any]:
        # This is the backend's existing internal EGO transport, not a body-pose
        # write. It updates GoalSender/ROS and the real rotor controller follows.
        identity = {'command_id': 'component-carry-'+uuid.uuid4().hex,
                    'request_id': uuid.uuid4().hex, 'kind': 'ego_goal'}
        request = {'schema_version': 1, **identity, 'position_world_m': pose['position'], 'yaw_rad': pose['yaw_rad']}
        atomic_json(Path(self.manifest['native_request_file']), request)
        deadline = time.monotonic()+30.
        response_file = Path(self.manifest['native_response_file'])
        while time.monotonic() < deadline and not self.cancelled:
            if response_file.exists():
                response = json.loads(response_file.read_text())
                if all(response.get(k) == value for k, value in identity.items()):
                    if response.get('status') == 'error':
                        raise RuntimeError('internal EGO publication failed: '+str(response.get('error')))
                    if response.get('status') == 'published':
                        return {'request': request, 'response': response}
            await asyncio.sleep(.05)
        raise TimeoutError('internal physical EGO goal was not acknowledged')

    async def run(self) -> dict[str, Any]:
        if Path(self.manifest['result_file']).exists() or Path(self.manifest['trace_file']).exists():
            raise FileExistsError('component execution output already exists; do not replay operations')
        trace_task = None
        try:
            initial = await self._wait_pose(self.manifest['grasp_waypoint'], self.startup_timeout_s)
            offset = self.manifest.get('test_target_initial_world_offset', [0., 0., 0.])
            receipt_file = self.manifest.get('target_initialization_receipt_file')
            if receipt_file and Path(receipt_file).is_file():
                receipt = json.loads(Path(receipt_file).read_text())
                if (receipt.get('scope') != 'manipulation_component'
                        or receipt.get('test_target_initial_world_offset') != offset
                        or receipt.get('scene_modified') is not any(offset)):
                    raise ValueError('component target initialization receipt does not match prepared diagnostics')
                self.result['target_initialization'] = receipt
            elif any(offset):
                raise RuntimeError('modified component target requires its actual runtime initialization receipt')
            trace_task = asyncio.create_task(self._trace())
            self.result['initial_native_state'] = initial
            service = ManipulationService(self.manifest['manipulation_request_file'],
                                          self.manifest['manipulation_response_file'], self.operation_timeout_s)
            self.stage = 'prepare_pick_tcp'
            pick_tcp = await service.prepare_pick_tcp(record=self.result['prepare_pick_tcp'],
                                                     cancelled=lambda: self.cancelled)
            self.result['pick_tcp_source'] = {'source': 'backend_demo_candidate_search',
                'generation': self.result['prepare_pick_tcp']['request_id'], 'frame': 'world', 'units': 'm'}
            self.stage = 'pick'
            await service.execute('pick', pick_tcp, record=self.result['pick'], cancelled=lambda: self.cancelled)
            if not self.manifest['pick_only']:
                self.stage = 'carry'
                for index, pose in enumerate(self.manifest['carry_waypoints']):
                    require_retained_grasp(self._state())
                    transfer = await self._publish_carry_goal(pose)
                    transfer['source_waypoint'] = copy.deepcopy(self.manifest['source_carry_waypoints'][index])
                    transfer['target_waypoint'] = copy.deepcopy(pose)
                    self.result['carry'].append(transfer)
                    transfer['settled_native_state'] = await self._wait_pose(
                        pose, self.navigation_timeout_s, carrying=True)
                self.stage = 'place'
                await service.execute('place', self.manifest['place_position_reference_world_m'],
                                      record=self.result['place'], cancelled=lambda: self.cancelled)
            if self.cancelled or self.monitor_error:
                raise RuntimeError(self.monitor_error or 'component was cancelled')
            self.result['component_execution_pass'] = True
            self.stage = 'complete'
        except (Exception, asyncio.CancelledError) as exc:
            self.result['error'] = self.monitor_error or str(exc) or type(exc).__name__
            self.result['failed_stage'] = self.stage
            self.result['operator_cleanup_required'] = True
        finally:
            self.cancelled = True
            if trace_task is not None:
                await trace_task
            self.result['final_native_state'] = self.last_state
            response_file = Path(self.manifest['manipulation_response_file'])
            if response_file.is_file():
                try:
                    response = json.loads(response_file.read_text())
                    for name in ('prepare_pick_tcp', 'pick', 'place'):
                        if self.result[name].get('request_id') == response.get('request_id'):
                            self.result[name]['last_backend_response'] = response
                except (OSError, ValueError, AttributeError) as exc:
                    self.result['response_read_error'] = str(exc)
                    self.result['component_execution_pass'] = False
            self.result['finished_at'] = time.time()
            self.result['mission_pass'] = False
            atomic_json(Path(self.manifest['result_file']), self.result)
        return self.result


async def run_with_signals(runner: ComponentRun) -> dict[str, Any]:
    """Keep component receipts on supervised SIGINT/SIGTERM shutdown."""
    loop = asyncio.get_running_loop()
    def cancel(number):
        runner.monitor_error = 'component interrupted by '+signal.Signals(number).name
        runner.cancelled = True
    for number in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(number, cancel, number)
    try:
        return await runner.run()
    finally:
        for number in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(number)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='real rendered/effective evaluation YAML')
    parser.add_argument('--output-dir', type=Path, required=True, help='fresh isolated component output directory')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--run', action='store_true', help='connect to the already launched prepared stack')
    parser.add_argument('--pick-only', action='store_true', help='prepare only pickup, without carry/place')
    parser.add_argument('--grasp-waypoint-index', type=int,
                        help='explicit real source index for collected turn/move routes; requires place index')
    parser.add_argument('--place-waypoint-index', type=int,
                        help='explicit real source index for collected turn/move routes; requires grasp index')
    parser.add_argument('--initial-offset-world-m',
                        help='prepare-only diagnostic pre-Play spawn offset X,Y,Z in world meters; source route unchanged')
    parser.add_argument('--carry-offset-world-m',
                        help='prepare-only diagnostic EGO carry waypoint offset X,Y,Z; independent of initial offset')
    parser.add_argument('--target-initial-offset-world-m',
                        help='prepare-only component scene diagnostic: pre-Play target offset X,Y,Z in world meters')
    parser.add_argument('--operation-timeout-s', type=float, default=3600.)
    parser.add_argument('--navigation-timeout-s', type=float, default=600.)
    parser.add_argument('--startup-timeout-s', type=float, default=120.)
    parser.add_argument('--state-max-age-s', type=float, default=15.)
    args = parser.parse_args(argv)
    try:
        for name in ('operation_timeout_s', 'navigation_timeout_s', 'startup_timeout_s', 'state_max_age_s'):
            if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
                raise ValueError(name+' must be finite and positive')
        if args.prepare_only:
            offset = (None if args.initial_offset_world_m is None else
                      tcp_coordinates([float(value) for value in args.initial_offset_world_m.split(',')]))
            target_offset = (None if args.target_initial_offset_world_m is None else
                             tcp_coordinates([float(value) for value in args.target_initial_offset_world_m.split(',')]))
            carry_offset = (None if args.carry_offset_world_m is None else
                            tcp_coordinates([float(value) for value in args.carry_offset_world_m.split(',')]))
            manifest = prepare_component(args.config, args.output_dir, pick_only=args.pick_only,
                grasp_waypoint_index=args.grasp_waypoint_index, place_waypoint_index=args.place_waypoint_index,
                initial_offset_world_m=offset, carry_offset_world_m=carry_offset,
                target_initial_offset_world_m=target_offset)
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
            return 0
        manifest = load_manifest(args.config, args.output_dir.expanduser().resolve())
        if (args.grasp_waypoint_index is not None or args.place_waypoint_index is not None
                or args.initial_offset_world_m is not None or args.target_initial_offset_world_m is not None
                or args.carry_offset_world_m is not None):
            raise ValueError('waypoint index/diagnostic offset selection belongs to --prepare-only, before the stack starts')
        if args.pick_only and not manifest['pick_only']:
            raise ValueError('--pick-only must be selected during preparation, not after the stack starts')
        runner = ComponentRun(manifest,
            operation_timeout_s=args.operation_timeout_s, navigation_timeout_s=args.navigation_timeout_s,
            startup_timeout_s=args.startup_timeout_s, state_max_age_s=args.state_max_age_s)
        result = asyncio.run(run_with_signals(runner))
        print(json.dumps({k: result.get(k) for k in ('scope', 'trajectory_id', 'component_execution_pass',
                                                  'mission_pass', 'failed_stage', 'error')}, ensure_ascii=False))
        return 0 if result['component_execution_pass'] else 1
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(2, str(exc)+'\n')


if __name__ == '__main__':
    raise SystemExit(main())
