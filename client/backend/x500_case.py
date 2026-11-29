"""Validated scene/task data for the same physical X500 pickup state machine."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE = Path(__file__).parent / 'configs/x500_cases/qilou.json'


def resolve_case_path(value):
    path = Path(value)
    path = (REPO_ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if REPO_ROOT not in path.parents or not path.is_file():
        raise ValueError('Case input must be an existing project file: ' + str(path))
    return path


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(label + ' must be finite and positive')
    return float(value)


def _vector(value, label, positive=False):
    if (not isinstance(value, list) or len(value) != 3 or
            any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                not math.isfinite(x) or (positive and x <= 0) for x in value)):
        raise ValueError(label + ' must contain three valid numbers')


def _prim_path(value):
    if not isinstance(value, str) or not re.fullmatch(r'/(?:[A-Za-z_][A-Za-z_0-9]*(?:/[A-Za-z_][A-Za-z_0-9]*)*)', value):
        raise ValueError('Expected an absolute USD prim path: ' + str(value))
    return value


def validate_case(case):
    case = copy.deepcopy(case)
    required = {'schema_version', 'scene_usda', 'worksheet', 'coordinate_mode', 'alignment', 'targets', 'flight'}
    if (not isinstance(case, dict) or not required <= set(case) or
            set(case) - required - {'execution_mode', 'initial_object_poses'} or
            type(case['schema_version']) is not int or case['schema_version'] != 1):
        raise ValueError('Invalid X500 case schema')
    mode = case.get('execution_mode', 'physical')
    if mode not in ('physical', 'assisted'):
        raise ValueError('execution_mode must be physical or assisted')
    for key in ('scene_usda', 'worksheet'):
        case[key] = str(resolve_case_path(case[key]).relative_to(REPO_ROOT))
    if case['coordinate_mode'] != 'isaacsim':
        raise ValueError('Physical X500 cases currently require world isaacsim coordinates')
    alignment = case['alignment']
    if not isinstance(alignment, dict) or set(alignment) != {
            'gauss_path', 'gauss_transform', 'collision_root', 'collision_transform', 'meshes', 'reference'}:
        raise ValueError('Case alignment must identify complete original mesh and calibrated transforms')
    for key in ('gauss_path', 'collision_root'):
        _prim_path(alignment[key])
    for key in ('gauss_transform', 'collision_transform'):
        transform = alignment[key]
        if not isinstance(transform, dict) or set(transform) != {'translation_m', 'rotation_deg', 'scale'}:
            raise ValueError('Case transform must specify translation, rotation and scale')
        for field in transform:
            _vector(transform[field], key + '.' + field, positive=field == 'scale')
    meshes = alignment['meshes']
    if not isinstance(meshes, list) or not meshes:
        raise ValueError('All original environment meshes must be identified')
    paths = []
    for mesh in meshes:
        if not isinstance(mesh, dict) or set(mesh) != {'path', 'source_geometry_sha256'}:
            raise ValueError('Invalid original collision mesh identity')
        path = _prim_path(mesh['path'])
        if not path.startswith(alignment['collision_root'] + '/'):
            raise ValueError('Environment mesh must belong to the configured collision root')
        if not isinstance(mesh['source_geometry_sha256'], str) or not re.fullmatch('[0-9a-f]{64}', mesh['source_geometry_sha256']):
            raise ValueError('Original source geometry hash is required')
        paths.append(path)
    if len(set(paths)) != len(paths) or not isinstance(alignment['reference'], str) or not alignment['reference'].strip():
        raise ValueError('Alignment needs unique meshes and its calibration reference')
    targets = case['targets']
    # A jaw carries one object per episode. Multiple episodes use separate case
    # invocations; a second pickup would require an actual release operation.
    if not isinstance(targets, dict) or len(targets) != 1:
        raise ValueError('Each navigation-pickup-carry episode requires exactly one target')
    for name, target in targets.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(target, dict):
            raise ValueError('Invalid task target name')
        if not {'prim_path', 'density_kg_m3'} <= set(target) or set(target) - {
                'prim_path', 'density_kg_m3', 'mass_kg', 'grasp_point_body_m', 'initial_position_world_m'}:
            raise ValueError('Invalid target configuration')
        _prim_path(target['prim_path'])
        physical_root = alignment['collision_root']
        path = target['prim_path']
        if path == physical_root or path.startswith(physical_root + '/') or physical_root.startswith(path + '/'):
            raise ValueError('Target and static world domains must be disjoint')
        _positive(target['density_kg_m3'], 'Target density')
        if 'mass_kg' in target:
            _positive(target['mass_kg'], 'Target mass')
        if 'grasp_point_body_m' in target:
            _vector(target['grasp_point_body_m'], 'Target grasp anchor')
        if 'initial_position_world_m' in target:
            _vector(target['initial_position_world_m'], 'Target initial world position')
    flight = case['flight']
    required_flight = {'collision_radius_m', 'max_velocity_m_s', 'max_acceleration_m_s2', 'task_timeout_s'}
    optional_flight = {'max_jerk_m_s3', 'max_snap_m_s4'}
    if (not isinstance(flight, dict) or not required_flight <= set(flight) or
            set(flight) - required_flight - optional_flight):
        raise ValueError('Invalid flight configuration')
    # The deployed Bash mission loop accepts signed 64-bit integers only.
    # Check before _positive: an unbounded Python int can overflow isfinite.
    timeout = flight['task_timeout_s']
    if type(timeout) is not int or not 1 <= timeout <= 0x7fffffffffffffff:
        raise ValueError('task_timeout_s must be a positive signed-64-bit integer')
    for name, value in flight.items():
        _positive(value, name)
    if flight['collision_radius_m'] < .348:
        raise ValueError('Collision radius cannot be smaller than the original X500 contact envelope')
    poses = case.get('initial_object_poses', [])
    if not isinstance(poses, list) or (poses and mode != 'assisted'):
        raise ValueError('Worksheet initial object poses require assisted execution')
    paths = set()
    for pose in poses:
        if not isinstance(pose, dict) or set(pose) != {
                'name', 'prim_path', 'position_world_m', 'rotation_deg'}:
            raise ValueError('Invalid worksheet initial object pose')
        if not isinstance(pose['name'], str) or not pose['name'].strip():
            raise ValueError('Initial object pose needs an object name')
        path = _prim_path(pose['prim_path'])
        root = alignment['collision_root']
        if path == root or path.startswith(root + '/') or root.startswith(path + '/'):
            raise ValueError('Worksheet poses cannot change static environment geometry')
        if path in paths:
            raise ValueError('Initial object poses resolve to the same object')
        paths.add(path)
        _vector(pose['position_world_m'], 'Initial object position')
        _vector(pose['rotation_deg'], 'Initial object rotation')
    return case


def load_case(path=DEFAULT_CASE):
    path = Path(path)
    if not path.is_absolute() and path.is_file():
        path = path.resolve()
    return validate_case(json.loads(resolve_case_path(path).read_text()))


def load_runtime_case(runtime, scene_usda=None):
    path = Path(runtime) / 'x500_case.json'
    case = load_case(path if path.exists() else DEFAULT_CASE)
    if scene_usda is not None and resolve_case_path(scene_usda) != resolve_case_path(case['scene_usda']):
        raise ValueError('Runtime case does not describe the loaded scene; supply its case configuration')
    return case


def flight_derivative_limits(case, environment):
    """Case bounds override inherited settings; legacy defaults remain 0.8."""
    result = []
    for field, variable in (('max_jerk_m_s3', 'EGO_MAX_JER'), ('max_snap_m_s4', 'EGO_MAX_SNA')):
        selected = case['flight'].get(field, environment.get(variable, 0.8))
        try:
            value = float(selected)
        except (TypeError, ValueError) as error:
            raise ValueError(variable + ' must be finite and positive') from error
        _positive(value, variable)
        result.append(value)
    return tuple(result)


def case_target(case):
    return next(iter(case['targets'].items()))


def original_mesh_identities(scene_file, collision_root):
    """Read canonical source identities; this does not certify alignment."""
    from pxr import Usd, UsdGeom
    from x500_collision_model import _triangles, scene_mesh_sha256
    _prim_path(collision_root)
    stage = Usd.Stage.Open(str(resolve_case_path(scene_file)))
    if stage is None:
        raise ValueError('Could not open the original USD scene')
    root = stage.GetPrimAtPath(collision_root)
    if not root.IsValid():
        raise ValueError('Missing original collision root: ' + collision_root)
    meshes = []
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            meshes.append({'path': str(prim.GetPath()), 'source_geometry_sha256':
                           scene_mesh_sha256({'vertices': mesh.GetPointsAttr().Get(),
                                              'faces': _triangles(mesh, static_world=True)})})
    if not meshes:
        raise ValueError('Collision root contains no original triangle meshes')
    return {'meshes': meshes}


def inspect_native_scene(scene_file, *, targets=(), collision_root=None, gauss_path=None,
                         actor_container=None):
    """Read USD in an isolated CPU process; never launch Kit or a timeline."""
    scene = resolve_case_path(scene_file)
    container_root = Path(os.environ.get('PROJECT_DIR_CONTAINER', '/workspace/CrossFly'))
    payload = {'scene': str(container_root / scene.relative_to(REPO_ROOT)),
               'targets': list(targets), 'collision_root': collision_root,
               'gauss_path': gauss_path, 'actor_container': actor_container}
    script = container_root / 'backend/x500_case_usd.py'
    result = subprocess.run(['docker', 'exec', '-i', os.environ.get('ISAAC_CONTAINER_NAME', 'isaac-sim'), '/isaac-sim/python.sh',
                             str(script)], input=json.dumps(payload, allow_nan=False),
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise ValueError('Native USD case inspection failed: ' + result.stderr.strip())
    try:
        return json.loads(result.stdout)
    except ValueError as error:
        raise ValueError('Native USD inspection did not return a scene description') from error















