#!/usr/bin/env python3
"""Host ROS1/planner request bridge for the existing X500 grasp executor.

The model-state directory contains x500_grasp_request.json and its atomic
response. Both IDs and kind accompany every valid request response. Published
and planned acknowledge transport/planner completion, never physical success.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import uuid
import urllib.request
import urllib.error

from x500_grasp_deadlines import NATIVE_REQUEST_WALL_SEC


def atomic_json(path, payload):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as handle:
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def within(path, directory):
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


class ProjectPaths:
    def __init__(self, host_root, container_root, model_state_file):
        self.host_root = Path(host_root).resolve()
        self.container_root = Path(container_root)
        if not self.container_root.is_absolute():
            raise ValueError('container project root must be absolute')
        self.allowed_runtime = (self.host_root / 'backend/runtime').resolve()
        if not within(self.allowed_runtime, self.host_root):
            raise ValueError('runtime directory escapes the project')
        self.runtime = self.to_host(model_state_file).parent
        self.require_runtime(self.runtime)
        self.runtime.mkdir(parents=True, exist_ok=True)

    def to_host(self, value):
        path = Path(value)
        if not path.is_absolute():
            raise ValueError('protocol paths must be absolute host or container paths')
        if within(path, self.container_root):
            path = self.host_root / path.relative_to(self.container_root)
        path = path.resolve()
        if not within(path, self.host_root):
            raise ValueError('path escapes the project')
        return path

    def require_runtime(self, path):
        if not within(path, self.allowed_runtime):
            raise ValueError('grasp protocol paths must stay inside backend/runtime')
        return path

    def runtime_path(self, value):
        return self.require_runtime(self.to_host(value))

    def to_container(self, path):
        return str(self.container_root / path.relative_to(self.host_root))


def request_identity(payload):
    identity = {}
    for name in ('command_id', 'request_id', 'kind'):
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip() or len(value) > 256:
            raise ValueError('missing or invalid ' + name)
        identity[name] = value
    if identity['kind'] not in ('ego_goal', 'arm_plan', 'contact_approach_audit', 'support_departure_audit', 'eval_assisted_arm_plan', 'eval_base_arm_plan'):
        raise ValueError('unsupported request kind: ' + identity['kind'])
    return identity


def goal_values(payload):
    position = payload.get('position_world_m')
    yaw = payload.get('yaw_rad')
    if not isinstance(position, list) or len(position) != 3:
        raise ValueError('ego_goal requires position_world_m[3]')
    values = position + [yaw]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('ego_goal position and yaw must be finite numbers')
    return [float(v) for v in position], float(yaw)


class EgoPublisher:
    def __init__(self, paths, stop):
        import rospy
        from goal_sender import GoalSender, _truthy_env
        from quadrotor_msgs.msg import EgoGoalSet

        self.rospy, self.stop = rospy, stop
        self.sender = GoalSender.__new__(GoalSender)
        self.sender.goal_look_forward = _truthy_env(os.getenv('EGO_GOAL_LOOK_FORWARD', '0'))
        event_path = paths.to_host(os.getenv('VISUALFM_GOAL_EVENT_FILE',
                                            str(paths.host_root / 'backend/.x500_goal_event.json')))
        self.sender.goal_event_file = str(event_path)
        self.topic = os.getenv('EGO_LOCAL_GOAL_TOPIC', '/drone_0_ego_planner_node/local_goal').strip()
        if not self.topic:
            raise ValueError('EGO local goal topic is empty')
        self.publisher = rospy.Publisher(self.topic, EgoGoalSet, queue_size=1)

    def publish(self, payload):
        position, yaw = goal_values(payload)
        deadline = time.monotonic() + 10.0
        while self.publisher.get_num_connections() < 1:
            if self.stop.wait(.05) or self.rospy.is_shutdown():
                raise RuntimeError('service stopped before goal publication')
            if time.monotonic() >= deadline:
                raise RuntimeError('original EGO local-goal subscriber is not connected')
        if self.rospy.Time.now().to_sec() <= 0:
            raise RuntimeError('simulation clock is not initialized')
        self.sender.x, self.sender.y, self.sender.z = position
        self.sender.roll = self.sender.pitch = 0.0
        self.sender.yaw = yaw
        event_path = Path(self.sender.goal_event_file)
        previous_id = 0
        if event_path.exists():
            previous_id = json.loads(event_path.read_text())['event_id']
            if isinstance(previous_id, bool) or not isinstance(previous_id, int) or previous_id < 0:
                raise ValueError('original goal-event counter is invalid')
        # Use the production GoalSender schema, writer and counter. The task
        # waits for its preceding GoalSender to finish before grasp dispatch.
        goal = self.sender._build_local_goal()
        self.sender._write_goal_event()
        event = json.loads(event_path.read_text())
        if event['event_id'] != previous_id + 1:
            raise RuntimeError('goal-event counter changed concurrently')
        self.publisher.publish(goal)
        return {'status': 'published', 'goal_event_id': event['event_id'],
                'goal_event_wall_time': event['wall_time'],
                'sim_time': self.rospy.Time.now().to_sec(), 'topic': self.topic}

    def close(self):
        self.publisher.unregister()


# The worker is a separate container process. Its PID/starttime/token make
# cleanup specific to this service; terminating docker's client is insufficient.
WORKER_START = '''import json,os,sys
record,token,planner=sys.argv[1:4]
if os.path.exists(record+'.cancel'):sys.exit(1)
# Docker can already launch this process as its own group leader. A new
# session is needed only when it inherited a different process group.
if os.getpgrp()!=os.getpid():os.setsid()
if os.getpgrp()!=os.getpid():raise RuntimeError('native worker has no owned process group')
start=open('/proc/self/stat').read().split(') ',1)[1].split()[19]
tmp=record+'.tmp'
with open(tmp,'w') as f:json.dump({'pid':os.getpid(),'start':start,'token':token},f)
os.replace(tmp,record)
if os.path.exists(record+'.cancel'):sys.exit(1)
os.execv(sys.executable,[sys.executable,planner]+sys.argv[4:])
'''
WORKER_STOP = '''import json,os,signal,sys,time
record,token=sys.argv[1:3]
try:r=json.load(open(record))
except FileNotFoundError:sys.exit(0)
if r['token']!=token:raise RuntimeError('worker ownership token mismatch')
def owned():
 try:
  s=open('/proc/%d/stat'%r['pid']).read().split(') ',1)[1].split()[19]
  return s==r['start'] and os.getpgid(r['pid'])==r['pid']
 except (FileNotFoundError,ProcessLookupError):return False
if owned():os.killpg(r['pid'],signal.SIGTERM)
until=time.monotonic()+2
while owned() and time.monotonic()<until:time.sleep(.05)
if owned():os.killpg(r['pid'],signal.SIGKILL)
os.unlink(record)
'''


class GraspService:
    def __init__(self, paths, publisher, stop, container, planner_python):
        self.paths, self.publisher, self.stop = paths, publisher, stop
        self.container, self.planner_python = container, planner_python
        self.request_file = paths.runtime / 'x500_grasp_request.json'
        self.response_file = paths.runtime / 'x500_grasp_response.json'
        self.started_wall = time.time()
        self.seen = {}
        self.latched_error = None
        self.child = self.worker_record = self.worker_token = None

    def response(self, identity, result):
        atomic_json(self.response_file, {**identity, **result, 'timestamp': time.time()})

    def plan_arm(self, payload):
        if not self.planner_python or not Path(self.planner_python).is_absolute():
            raise RuntimeError('X500_CUROBO_PYTHON must identify the installed independent CuRobo interpreter')
        request = self.paths.runtime_path(payload['plan_request_path'])
        output = self.paths.runtime_path(payload['plan_output_path'])
        if request == output or not request.is_file():
            raise ValueError('arm plan input must exist and differ from output')
        if output.exists():
            raise ValueError('arm plan output already exists; refusing stale result')
        output.parent.mkdir(parents=True, exist_ok=True)
        remote_url = os.environ.get('X500_CUROBO_URL', '').strip()
        if remote_url and payload['kind'] in {'eval_assisted_arm_plan', 'eval_base_arm_plan'}:
            if not getattr(self.paths, 'eval_assisted_enabled', False):
                raise ValueError('Remote arm planning requires the explicit evaluation service')
            native_request = json.loads(request.read_text())
            common_fields = {'schema_version', 'kind', 'command_id', 'request_id',
                             'state_timestamp', 'current_q', 'current_velocity', 'lock_joints'}
            target_fields = ({'tcp_position', 'tcp_offset_tool_m', 'quaternion_wxyz', 'frame', 'tool_frame'}
                             if payload['kind'] == 'eval_base_arm_plan' else {'goal_q'})
            if set(native_request) != common_fields | target_fields:
                raise ValueError('Remote planner accepts only robot joint and base-frame target fields')
            for key in ('kind', 'request_id', 'command_id'):
                if native_request.get(key) != payload[key]:
                    raise ValueError('Remote planner input identity mismatch: ' + key)
            body = json.dumps(native_request, allow_nan=False).encode('utf-8')
            remote_request = urllib.request.Request(remote_url, data=body,
                                                   headers={'Content-Type': 'application/json'})
            try:
                with urllib.request.urlopen(remote_request, timeout=NATIVE_REQUEST_WALL_SEC) as response:
                    result = json.load(response)
            except urllib.error.HTTPError as error:
                detail = error.read().decode('utf-8', errors='replace')
                raise RuntimeError('Remote CuRobo HTTP ' + str(error.code) + ': ' + detail) from error
            for key in ('kind', 'request_id', 'command_id'):
                if result.get(key) != payload[key]:
                    raise RuntimeError('Remote planner result identity mismatch: ' + key)
            if result.get('status') != 'success' or not isinstance(result.get('trajectory'), dict):
                raise RuntimeError('Remote CuRobo planning failed: ' + str(result.get('error', result.get('status'))))
            atomic_json(output, result)
            return {'status': 'planned', 'plan_output_path': self.paths.to_container(output),
                    'planner_transport': 'remote_http'}
        if payload['kind'] in {'eval_assisted_arm_plan', 'eval_base_arm_plan'}:
            if not getattr(self.paths, 'eval_assisted_enabled', False):
                raise ValueError('Assisted arm planning is restricted to the X500 evaluation service')
            planner = self.paths.host_root / 'backend/x500_eval_assisted_arm_plan.py'
        else:
            planner = self.paths.host_root / 'backend/x500_curobo_plan.py'
        if not planner.is_file():
            raise RuntimeError('production x500_curobo_plan.py is not installed')
        self.worker_token = uuid.uuid4().hex
        self.worker_record = self.paths.runtime / ('.x500_grasp_worker_' + self.worker_token + '.json')
        args = ['docker', 'exec', self.container, 'env', '-u', 'PYTHONPATH',
                self.planner_python, '-c', WORKER_START,
                self.paths.to_container(self.worker_record), self.worker_token,
                self.paths.to_container(planner), '--request', self.paths.to_container(request),
                '--output', self.paths.to_container(output), '--diagnostics',
                self.paths.to_container(output.with_name(output.stem + '.diagnostics.json'))]
        deadline = time.monotonic() + NATIVE_REQUEST_WALL_SEC
        self.child = subprocess.Popen(args)
        try:
            while self.child.poll() is None:
                if self.stop.wait(.05):
                    raise RuntimeError('service stopped during arm planning')
                if time.monotonic() >= deadline:
                    raise TimeoutError('native request exceeded wall-clock budget')
            if time.monotonic() >= deadline:
                raise TimeoutError('native request exceeded wall-clock budget')
            if self.child.returncode:
                if output.is_file():
                    failure = json.loads(output.read_text())
                    for key in ('command_id', 'request_id'):
                        if failure.get(key) != payload[key]:
                            raise RuntimeError('failed planner output ' + key + ' mismatch')
                    if failure.get('status') == 'error' and isinstance(failure.get('error'), dict):
                        raise RuntimeError('native CuRobo planner exited ' + str(self.child.returncode) +
                                           ': ' + str(failure['error'].get('message', failure['error'])))
                raise RuntimeError('native CuRobo planner exited ' + str(self.child.returncode))
            result = json.loads(output.read_text())
            if not isinstance(result, dict) or not result or result.get('status') in ('error', 'failed') or result.get('success') is False:
                raise RuntimeError('native CuRobo planner output is not successful')
            for key in ('command_id', 'request_id'):
                if key in result and result[key] != payload[key]:
                    raise RuntimeError('planner output ' + key + ' mismatch')
            if payload['kind'] in ('contact_approach_audit', 'support_departure_audit'):
                if (result.get('kind') != payload['kind'] or
                        result.get('status') != 'audited' or result.get('audit_certified') is not True):
                    raise RuntimeError('native contact/support audit was not certified')
                return {'status': 'audited', 'plan_output_path': self.paths.to_container(output)}
            return {'status': 'planned', 'plan_output_path': self.paths.to_container(output)}
        finally:
            self.stop_worker()

    def stop_worker(self):
        try:
            if self.worker_record is not None:
                self.worker_record.with_name(self.worker_record.name + '.cancel').touch()
                result = subprocess.run(['docker', 'exec', self.container, 'env', '-u', 'PYTHONPATH',
                                         self.planner_python, '-c', WORKER_STOP,
                                         self.paths.to_container(self.worker_record), self.worker_token],
                                        timeout=5, check=False)
                if result.returncode:
                    raise RuntimeError('owned CuRobo worker cleanup failed')
        finally:
            if self.child is not None and self.child.poll() is None:
                self.child.terminate()
                try:
                    self.child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait()
        self.child = self.worker_record = self.worker_token = None

    def run(self):
        self.response({}, {'status': 'ready', 'service_pid': os.getpid(),
                           'host_runtime': str(self.paths.runtime),
                           'container_runtime': self.paths.to_container(self.paths.runtime)})
        last_signature = None
        while not self.stop.wait(.05):
            if not self.request_file.exists():
                continue
            stat = self.request_file.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            if signature == last_signature or stat.st_mtime < self.started_wall:
                continue
            last_signature = signature
            identity = {}
            try:
                payload = json.loads(self.request_file.read_text())
                if not isinstance(payload, dict):
                    raise ValueError('request must be a JSON object')
                identity = {key: payload[key] for key in ('command_id', 'request_id', 'kind')
                            if isinstance(payload.get(key), str) and payload[key].strip()}
                identity = request_identity(payload)
                key = (identity['command_id'], identity['request_id'])
                if key in self.seen:
                    if payload != self.seen[key]['request']:
                        raise ValueError('request ID was reused with different content')
                    self.response(identity, self.seen[key]['result'])
                    continue
                if self.latched_error:
                    raise RuntimeError('service error latched: ' + self.latched_error)
                result = self.publisher.publish(payload) if identity['kind'] == 'ego_goal' else self.plan_arm(payload)
                self.seen[key] = {'request': payload, 'result': result}
                self.response(identity, result)
            except Exception as error:
                self.latched_error = str(error)
                result = {'status': 'error', 'error': self.latched_error, 'latched': True}
                if 'command_id' in identity and 'request_id' in identity:
                    self.seen[(identity['command_id'], identity['request_id'])] = {'request': payload, 'result': result}
                self.response(identity, result)
                print('X500 grasp bridge error: ' + self.latched_error, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host-project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--container-project-root', default=os.getenv('PROJECT_DIR_CONTAINER', '/workspace/projects/CrossFly'))
    parser.add_argument('--model-state-file', default=os.getenv('VISUALFM_MODEL_STATE_FILE', str(Path(__file__).resolve().parent / 'runtime/x500_model_state.json')))
    parser.add_argument('--container', default=os.getenv('ISAAC_CONTAINER_NAME', 'isaac-sim'))
    parser.add_argument('--planner-python', default=os.getenv('X500_CUROBO_PYTHON', ''))
    parser.add_argument('--print-runtime-directory', action='store_true')
    args = parser.parse_args()
    paths = ProjectPaths(args.host_project_root, args.container_project_root, args.model_state_file)
    if args.print_runtime_directory:
        print(paths.runtime)
        return
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with (paths.runtime / '.x500_grasp_service.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import rospy
        rospy.init_node('x500_grasp_service', anonymous=True, disable_signals=True)
        publisher = EgoPublisher(paths, stop)
        service = GraspService(paths, publisher, stop, args.container, args.planner_python)
        try:
            service.run()
        finally:
            try:
                service.stop_worker()
            finally:
                publisher.close()
                rospy.signal_shutdown('owned grasp service stopped')


if __name__ == '__main__':
    main()
