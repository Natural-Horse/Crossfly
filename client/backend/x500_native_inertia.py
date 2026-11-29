"""Same-callback native rigid-body inertia readback, without physics setup.

The caller supplies every body identity and invokes this on its physics callback.
Inertia is measured at COM in the rigid-body-prim frame, not the principal frame.
This module preserves the raw tensor; validating/symmetrizing it belongs to the
loaded-inertia mathematics, not to capture. No URDF values substitute for SDK data.
"""
from collections.abc import Mapping
import hashlib
import importlib
import inspect
import math
from numbers import Integral
from pathlib import Path

import numpy as np


def _sdk_source_hashes(tensor_api, dc_package, simulation_manager):
    api = Path(tensor_api.__file__).resolve()
    relative = Path('include/omni/isaac/dynamic_control/DynamicControlTypes.h')
    headers = [parent / relative for parent in Path(dc_package.__file__).resolve().parents
               if (parent / relative).is_file()]
    if len(headers) != 1:
        raise RuntimeError('Cannot bind exactly one installed DynamicControlTypes.h')
    manager = Path(inspect.getsourcefile(simulation_manager)).resolve()
    paths = (api, headers[0], manager)
    if not all(path.is_file() for path in paths):
        raise RuntimeError('Installed native inertia SDK source unavailable')
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _clock(getter):
    value = getter()
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError('Physics clock getter must return (step, time_s)')
    step, time = value
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
        raise ValueError('Physics step must be a nonnegative integer')
    if isinstance(time, bool) or not isinstance(time, (float, int, np.floating)):
        raise ValueError('Physics time must be a finite nonnegative number')
    if not math.isfinite(time) or time < 0:
        raise ValueError('Physics time must be a finite nonnegative number')
    return int(step), float(time)


def _host(value, shape, label):
    # Torch CUDA tensors require the explicit host transfer before .numpy().
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    elif hasattr(value, 'numpy'):
        value = value.numpy()
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind != 'f' or not np.isfinite(array).all():
        raise RuntimeError('Invalid native ' + label + ' shape/dtype/finite values')
    # Native query buffers may be reused; preserve an independent immutable read.
    return array.copy()


def _vector(value, size, label):
    # Avoid NumPy conversion probes on carb Float3/Float4 bindings.
    result = [float(value[index]) for index in range(size)]
    if not np.isfinite(result).all():
        raise RuntimeError('Nonfinite native DC ' + label)
    return result


def _quaternion(value, label):
    if abs(float(np.linalg.norm(value)) - 1.) > 1e-5:
        raise RuntimeError('Invalid native ' + label + ' quaternion')


def capture_native_inertias(*, body_paths, dc, physics_clock_getter):
    """Return JSON-compatible raw native properties for all requested bodies.

    ``body_paths`` maps arbitrary unique body names to exact, distinct prim paths.
    ``physics_clock_getter`` returns the caller's current (physics_step, time_s).
    An existing valid SimulationManager view is required; this function never
    creates/initializes a simulation view, advances physics or writes body state.
    Mismatched identities, native data, clocks or SDK provenance raise directly.
    """
    if not isinstance(body_paths, Mapping) or not body_paths:
        raise ValueError('Native inertia requires a nonempty body path mapping')
    mapping = dict(body_paths)
    for name, path in mapping.items():
        if not isinstance(name, str) or not name or not isinstance(path, str):
            raise ValueError('Body names and prim paths must be nonempty strings')
        if not path.startswith('/') or path == '/' or any(c in path for c in '*?[]{}'):
            raise ValueError('Native inertia requires exact absolute body prim paths')
    paths = list(mapping.values())
    if len(set(paths)) != len(paths):
        raise ValueError('Native inertia body prim paths must be unique')
    if not callable(physics_clock_getter):
        raise ValueError('Native inertia requires a physics clock getter')

    # Keep all Isaac/Omniverse imports inside capture, so CPU math can import safely.
    manager_module = importlib.import_module('isaacsim.core.simulation_manager')
    tensor_api = importlib.import_module('omni.physics.tensors.impl.api')
    dc_package = importlib.import_module('omni.isaac.dynamic_control')
    dc_api = importlib.import_module('omni.isaac.dynamic_control._dynamic_control')
    manager = manager_module.SimulationManager
    sources = _sdk_source_hashes(tensor_api, dc_package, manager)
    before = _clock(physics_clock_getter)
    view = manager.get_physics_sim_view()
    if view is None or not view.is_valid:
        raise RuntimeError('Existing simulation tensor view absent or invalid; no reinitialization allowed')
    query = view.create_rigid_body_view(paths)
    returned = list(query.prim_paths)
    if query.count != len(paths) or len(returned) != len(paths):
        raise RuntimeError('Native inertia body query count mismatch')
    if len(set(returned)) != len(returned) or set(returned) != set(paths):
        raise RuntimeError('Native inertia returned paths do not bind exact unique requested bodies')
    count = len(paths)
    arrays = {
        'masses': _host(query.get_masses(), (count, 1), 'mass'),
        'coms': _host(query.get_coms(), (count, 7), 'COM'),
        'inertias': _host(query.get_inertias(), (count, 9), 'inertia'),
        'transforms': _host(query.get_transforms(), (count, 7), 'body transform'),
    }
    names_by_path = {path: name for name, path in mapping.items()}
    rows = []
    handles = set()
    for index, path in enumerate(returned):
        handle = dc.get_rigid_body(path)
        if handle == dc_api.INVALID_HANDLE or int(handle) in handles:
            raise RuntimeError('Native DC rigid body handle missing or aliased: ' + path)
        handles.add(int(handle))
        prop = dc.get_rigid_body_properties(handle)
        pose = dc.get_rigid_body_pose(handle)
        mass = float(prop.mass)
        com = _vector(prop.cMassLocalPose, 3, 'COM')
        moment = _vector(prop.moment, 3, 'raw moment')
        position = _vector(pose.p, 3, 'position')
        quaternion = _vector(pose.r, 4, 'orientation')
        tensor_mass = float(arrays['masses'][index, 0])
        tensor_com = arrays['coms'][index]
        tensor_pose = arrays['transforms'][index]
        if not math.isfinite(mass) or mass <= 0 or tensor_mass != mass:
            raise RuntimeError('Native DC/tensor mass mismatch or invalid mass: ' + path)
        if not np.array_equal(tensor_com[:3], com):
            raise RuntimeError('Native DC/tensor COM mismatch: ' + path)
        _quaternion(tensor_com[3:], 'principal axes')
        _quaternion(tensor_pose[3:], 'body orientation')
        _quaternion(quaternion, 'DC body orientation')
        # Existing views can have subspace roots; never mislabel a local pose as world.
        same_rotation = (np.array_equal(tensor_pose[3:], quaternion) or
                         np.array_equal(tensor_pose[3:], -np.asarray(quaternion)))
        if not np.array_equal(tensor_pose[:3], position) or not same_rotation:
            raise RuntimeError('Native DC/tensor world pose mismatch: ' + path)
        inertia = arrays['inertias'][index]
        rows.append({
            'name': names_by_path[path], 'path': path, 'native_handle': int(handle),
            'mass_kg': tensor_mass, 'com_body_m': tensor_com[:3].tolist(),
            'principal_axes_quaternion_xyzw': tensor_com[3:].tolist(),
            'inertia_column_major9_kg_m2': inertia.tolist(),
            'inertia_at_com_body_frame_kg_m2': inertia.reshape(3, 3, order='F').tolist(),
            'native_tensor_body_world_pose_xyzw': tensor_pose.tolist(),
            'dc': {'mass_kg': mass, 'com_body_m': com, 'moment3_raw': moment,
                   'position_world_m': position, 'quaternion_xyzw': quaternion},
        })
    after = _clock(physics_clock_getter)
    if before != after:
        raise RuntimeError('Physics clock changed during native inertia capture')
    return {
        'schema_version': 1, 'physics_step': before[0], 'physics_time_s': before[1],
        'scope': 'same-callback native getters; no physics initialization or state writes',
        'requested_paths': paths, 'returned_paths': returned, 'rows': rows,
        'existing_simulation_view_device': str(view.device),
        'sdk_source_sha256': sources,
        'raw_tensor_dtypes': {key: value.dtype.str for key, value in arrays.items()},
        'raw_tensor_shapes': {key: list(value.shape) for key, value in arrays.items()},
        'semantics': {
            'inertia9': 'at COM, in rigid-body-prim frame; native column-major; not rotated or symmetrized',
            'com7': 'principal-axes frame pose relative to rigid-body-prim; xyz,qx,qy,qz,qw',
            'dc_moment3': 'raw SDK moment; coordinate basis unspecified; not used as I_body',
            'units': 'native stage SI contract kg,m; inertia kg*m^2; caller must preserve stage units',
        },
        'physics_clock_unchanged': True,
    }
