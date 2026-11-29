import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parents[1]/"src"))
"""Campaign-owned Isaac/ROS session with fresh per-trajectory controller state."""
import json
import math
import os
from pathlib import Path
import signal
import shlex
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2)+'\n')
    tmp.replace(path)


def rpc(port, code):
    with socket.create_connection(('127.0.0.1', port), timeout=30) as sock:
        sock.settimeout(30)
        sock.sendall(code.encode())
        parts = []
        while True:
            part = sock.recv(65536)
            if not part:
                break
            parts.append(part)
    response = json.loads(b''.join(parts))
    if response.get('status') != 'ok':
        raise RuntimeError(response)
    return response.get('output', '')


class SessionProcess:
    """Popen-compatible liveness view; the campaign owns this process."""
    def __init__(self, pid):
        self.pid = pid
        self.returncode = None

    def poll(self):
        try:
            stat = Path(f'/proc/{self.pid}/stat').read_text()
            if stat[stat.rfind(')')+2:].split()[0] == 'Z':
                self.returncode = 1
        except FileNotFoundError:
            self.returncode = 1
        return self.returncode


def acquire(environment, output, config):
    acquire_started = time.monotonic()
    root = Path(config['session_root'])
    root.mkdir(parents=True, exist_ok=True)
    state_path = root/'session.json'
    reused = False
    if state_path.exists():
        state = json.loads(state_path.read_text())
        process = SessionProcess(state['pid'])
        if process.poll() is not None or state['status'] != 'ready':
            raise RuntimeError('Persistent scene session is not healthy: '+str(state_path))
        if state['scene'] != environment['SCENE_USDA_OVERRIDE']:
            raise RuntimeError('Finish the previous scene session before switching scenes')
        request = root/'request.json'
        save(request, dict(output=str(output), environment=environment))
        reused = True
    else:
        save(root/'initial.json', dict(output=str(output), environment=environment))
        log = (root/'session.log').open('ab')
        command = ('source '+shlex.quote(str(Path(environment['BENCHMARK_PROJECT_ROOT'])/'backend/ros1_env.sh'))+
            '; exec '+shlex.join([sys.executable, '-u', str(HERE/'scene_session.py'), str(root)]))
        child = subprocess.Popen(['bash', '-lc', command],
            env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        process = SessionProcess(child.pid)
    status = output/'runtime/session_ready.json'
    deadline = time.monotonic()+600
    while not status.exists():
        if process.poll() is not None:
            raise RuntimeError('Scene session exited; inspect '+str(root/'session.log'))
        error = output/'runtime/session_error.json'
        if error.exists():
            raise RuntimeError(json.loads(error.read_text()))
        if time.monotonic() >= deadline:
            raise TimeoutError('Persistent scene session readiness timed out')
        time.sleep(.5)
    receipt = json.loads(status.read_text())
    receipt.update(reused=reused, session_root=str(root), owner_pid=process.pid,
                   acquire_elapsed_s=time.monotonic()-acquire_started)
    save(output/'runtime/scene_session.json', receipt)
    if reused:
        save(output/'runtime/process_manifest.json', dict(schema_version='benchmark.process_manifest.v1',
            processes=[], shared_session_owner_manifest=str(root/'process_manifest.json')))
    return process


def release(output, config):
    save(output/'runtime/scene_session_released.json', dict(wall_s=time.time(),
        session_root=config['session_root'], episode_processes_stopped=True))
    is_last = (str(output.resolve()) == config['last_output'] if config.get('last_output')
               else output.parent.name == config['last_trajectory_id'])
    if is_last:
        root = Path(config['session_root'])
        save(root/'stop.json', dict(reason='last_selected_trajectory_finished', wall_s=time.time()))
        deadline = time.monotonic()+60
        while not (root/'stopped.json').exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Final persistent session cleanup timed out')
            time.sleep(.5)


def daemon(root):
    from benchmark_eval.runtime.simulator_launcher import build_stack_config
    from benchmark_eval.infrastructure import stack_manager as sm
    initial = json.loads((root/'initial.json').read_text())
    output = Path(initial['output'])
    env = initial['environment']
    port = int(env['BENCHMARK_ISAACSIM_SOCKET_PORT'])
    container_root = env.get('BENCHMARK_CONTAINER_PROJECT_ROOT', '/workspace/CrossFly')
    helper = str(Path(container_root)/'scripts/scene_session_kit.py')
    original_builder = sm.build_stage_source

    def capture_builder(scene, status, play, script, cfg):
        source = original_builder(scene, status, play, script, cfg)
        needle = '        runtime_result = runtime["install"](runtime_config)'
        if source.count(needle) != 1:
            raise RuntimeError('Stage installer contract changed')
        replacement = '''        from x500_runtime_base import install_hover_controller as _unused
        import x500_runtime_base as _hover
        _original_install = _hover.install_hover_controller
        _captured = {}
        def _capture_install(path, asset=None, config=None):
            _captured.update(follower=config, asset=asset)
            return _original_install(path, asset, config)
        _hover.install_hover_controller = _capture_install
        try:
            runtime_result = runtime["install"](runtime_config)
        finally:
            _hover.install_hover_controller = _original_install
        builtins._aerial_scene_session = dict(config=runtime_config, result=runtime_result,
            root_identifier=omni.usd.get_context().get_stage().GetRootLayer().identifier, **_captured)'''
        # The runtime activates the controller library inside install, so do
        # that before wrapping its exported installer as well.
        replacement = '''        import sys
        sys.path.insert(0, runtime_config['backend_project_root']+'/backend')
''' + replacement
        return source.replace(needle, replacement)

    sm.build_stage_source = capture_builder
    cfg = build_stack_config()
    cfg['loop']['stack']['stage']['stop_app_on_exit'] = True
    stack = sm.EvaluationStack(cfg)
    # Shared infrastructure has a campaign owner, not an episode owner.
    stack.processes.manifest_path = root/'process_manifest.json'
    stopped = False

    def stop_signal(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    state = dict(pid=os.getpid(), scene=env['SCENE_USDA_OVERRIDE'], status='starting')
    save(root/'session.json', state)

    def ready(out, warm, publish=True):
        started = time.time()
        model_state = Path(os.environ['VISUALFM_MODEL_STATE_FILE'])
        stack._wait_for_physics_state(model_state, 60, not_before=started)
        stack._wait_for_manipulation_state(model_state, 60, not_before=started, fixed_base_grasp=True)
        pos = [float(x) for x in os.environ['BENCHMARK_EVAL_INITIAL_POSE'].split(',')]
        code = ('import runpy,json\nprint(json.dumps(runpy.run_path('+repr(helper)+
            ')["verify_initial"]('+repr(pos[:3])+','+repr(pos[3]+math.pi)+')))')
        check = json.loads(rpc(port, code).strip().splitlines()[-1])
        check.update(same_scene_reused=warm, wall_s=time.time())
        if not publish:
            return check
        save(out/'runtime/session_ready.json', check)
        save(Path(os.environ['BENCHMARK_SIM_READY_FILE']), dict(status='ready', scene_session=True))
        state.update(status='ready', active_output=str(out), kit_pid=check['kit_pid'])
        save(root/'session.json', state)
        save(out/'runtime/process_manifest.json', dict(schema_version='benchmark.process_manifest.v1',
            processes=[], shared_session_owner_manifest=str(root/'process_manifest.json')))
        return check

    def warm_reset(runtime, out):
        status = out/'runtime/stage_status.json'
        status.unlink(missing_ok=True)
        container_status = str(Path(container_root)/status.relative_to(env['BENCHMARK_PROJECT_ROOT']))
        code = ('import asyncio,runpy,traceback,json\n'
            'async def _reset_episode():\n'
            ' try:\n'
            '  await runpy.run_path('+repr(helper)+')["reset"]('+repr(runtime)+','+repr(container_status)+')\n'
            ' except BaseException:\n'
            '  from pathlib import Path\n'
            '  Path('+repr(container_status)+').write_text(json.dumps(dict(status="error",error=traceback.format_exc())))\n'
            'asyncio.ensure_future(_reset_episode())')
        rpc(port, code)
        deadline = time.monotonic()+60
        while not status.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('Warm reset timed out')
            time.sleep(.25)
        result = json.loads(status.read_text())
        if result['status'] != 'success':
            raise RuntimeError(result)

    try:
        stack.start()
        before = ready(output, False, publish=False)
        runtime = json.loads(rpc(port, 'import builtins,json\nprint(json.dumps(builtins._aerial_scene_session["config"]))').strip().splitlines()[-1])
        rpc(port, 'import builtins\n_c=builtins._CrossFly_VISUALFM_HOVER\n_c._contact_executor.error="reset_validation_injected_previous_failure"\n_c._eval_manipulation_owner="failed"')
        # Exercise the actual physics callback error path, rather than resetting
        # before the injected executor error has reached a physics tick.
        failure_deadline = time.monotonic()+10
        while True:
            failure = json.loads(rpc(port, 'import builtins,json,omni.timeline\nprint(json.dumps(dict(error=builtins._CrossFly_VISUALFM_HOVER._physical_control_error, playing=omni.timeline.get_timeline_interface().is_playing())))').strip().splitlines()[-1])
            if failure['error'] == 'reset_validation_injected_previous_failure':
                if not failure['playing']:
                    raise RuntimeError('Teleport failure callback paused the shared physics timeline')
                break
            if time.monotonic() > failure_deadline:
                raise TimeoutError('Injected failure did not reach a real physics callback')
            time.sleep(.1)
        warm_reset(runtime, output)
        after = ready(output, True, publish=False)
        if before['kit_pid'] != after['kit_pid'] or before['root_identifier'] != after['root_identifier']:
            raise RuntimeError('Warm reset replaced the Kit or composed scene')
        save(root/'warm_reset_validation.json', dict(before=before, after=after, passed=True,
            tested_before_any_policy_inference=True, previous_failed_executor_reset_tested=True, actual_physics_failure_callback_exercised=True, failure_callback=failure))
        ready(output, False)
        while not stopped and not (root/'stop.json').exists():
            request = root/'request.json'
            if request.exists():
                packet = json.loads(request.read_text())
                request.unlink()
                output = Path(packet['output'])
                state['status'] = 'resetting'
                save(root/'session.json', state)
                for managed in list(stack.processes.processes):
                    if managed.name == 'x500_planner':
                        stack.processes.stop(managed)
                os.environ.update({k:v for k,v in packet['environment'].items() if k != 'PYTHONPATH'})
                next_cfg = build_stack_config()
                runtime = next_cfg['loop']['stack']['stage']['runtime_config']
                old = json.loads(rpc(port, 'import builtins,json\nprint(json.dumps(builtins._aerial_scene_session["config"]))').strip().splitlines()[-1])
                old.update(runtime)
                def mapped(value):
                    return str(Path(container_root)/Path(value).relative_to(env['BENCHMARK_PROJECT_ROOT']))
                for key, var in [('model_state_file','VISUALFM_MODEL_STATE_FILE'),
                    ('goal_event_file','VISUALFM_GOAL_EVENT_FILE'),
                    ('scene_object_command_file','VISUALFM_SCENE_OBJECT_COMMAND_FILE'),
                    ('scene_object_command_state_file','VISUALFM_SCENE_OBJECT_COMMAND_STATE_FILE')]:
                    old[key] = mapped(os.environ[var])
                old['initial_pose'] = os.environ['BENCHMARK_EVAL_INITIAL_POSE']
                warm_reset(old, output)
                stack.stack_cfg['x500_planner'] = next_cfg['loop']['stack']['x500_planner']
                stack._start_x500_planner()
                ready(output, True)
            for managed in stack.processes.processes:
                stack.processes.require_alive(managed)
            time.sleep(.25)
    except BaseException:
        save(output/'runtime/session_error.json', dict(error=traceback.format_exc()))
        raise
    finally:
        stack.stop()
        state.update(status='stopped', stopped_wall_s=time.time())
        save(root/'session.json', state)
        save(root/'stopped.json', state)


if __name__ == '__main__':
    daemon(Path(sys.argv[1]))
