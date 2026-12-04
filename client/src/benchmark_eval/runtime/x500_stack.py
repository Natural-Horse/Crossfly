"""Wire the navigation-only X500 runtime and relative-action mailbox."""
import json
from pathlib import Path


def configure_x500_stack(config, environment):
    project = Path(config['vars']['project_root']).resolve()
    container = Path(config['annotation']['container_project_root'])
    backend = Path(environment.get('BENCHMARK_EVAL_X500_ROOT', project)).resolve()
    backend_container = Path(environment.get('BENCHMARK_EVAL_X500_CONTAINER_ROOT', container))
    for relative in ('backend/navigation_controller.py', 'assets/x500_so100/usd/official_x500_so100_aerial_manipulator.usd'):
        if not (backend/relative).is_file():
            raise FileNotFoundError(backend/relative)
    def container_path(value):
        return str(container/Path(value).resolve().relative_to(project))
    env = config['loop']['env']
    state = Path(env['VISUALFM_MODEL_STATE_FILE'])
    runtime = state.parent
    roots = json.loads(environment.get('BENCHMARK_EVAL_SCENE_OBJECT_ROOTS', '["/World/gauss"]'))
    if not isinstance(roots, list) or not roots or any(not isinstance(p,str) or not p.startswith('/') for p in roots):
        raise ValueError('Navigation requires explicit scene object roots')
    env.update(DATA_COLLECT_ROBOT='x500_so100', ENABLE_REAL_MESH_COLLISION='0')
    config['loop']['stack']['ply']['enabled'] = False
    stage = config['loop']['stack']['stage']
    stage['runtime_script'] = str(container/'src/benchmark_eval/runtime/isaacsim_x500_runtime.py')
    stage['runtime_config'] = dict(
        source_ready_prim='/World', robot_kind='x500_so100', robot_path='/World/X500SO100',
        backend_project_root=str(backend_container), source_scene=container_path(config['annotation']['scene_usda']),
        object_roots=roots, target_name=environment['STARVLA_GRASP_SCENE_OBJECT_NAME'], isolation_id=str(state),
        camera_translate=environment.get('X500_EVAL_CAMERA_TRANSLATE','-0.24,0.0,0.04'),
        camera_rotate=environment.get('X500_EVAL_CAMERA_ROTATE','0.0,0.0,180.0'),
        strip_sensor_dynamics=True, camera_enable_depth=False,
        relative_navigation=dict(mode='teleport',
            T_base_training_body=json.loads(environment['X500_RELATIVE_NAVIGATION_CALIBRATION_JSON']),
            request_file=container_path(environment.get('X500_NAVIGATION_REQUEST_FILE', runtime/'navigation_request.json')),
            response_file=container_path(environment.get('X500_NAVIGATION_RESPONSE_FILE', runtime/'navigation_response.json')),
            timeout_s=float(environment.get('X500_NAVIGATION_TIMEOUT_S','30'))))
