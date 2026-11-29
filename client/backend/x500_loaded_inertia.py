"""Cooked inertia mathematics only; never a physics or trajectory certificate.

The explicit float32 contract bounds each tensor-entry error by one unit
roundoff times the largest raw entry. A skew pair may therefore differ by at
most twice that bound. This is a declared precision envelope, not a claim about
an undocumented native inertia-computation algorithm. Raw values are retained.
"""
import copy
import hashlib
import json
import math
import numpy as np


def _array(value, shape, name):
    raw = np.asarray(value, dtype=object)
    if raw.shape != shape or any(isinstance(x, (bool, str)) or not isinstance(x, (int, float, np.integer, np.floating)) for x in raw.flat):
        raise ValueError(name + ' requires finite numeric values of shape ' + str(shape))
    result = raw.astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError(name + ' must be finite')
    return result


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_rigid_transform(transform):
    """Body-to-destination column-vector transform; reject scaling/reflection."""
    matrix = _array(transform, (4, 4), 'body-to-frame transform')
    tolerance = 64 * np.finfo(np.float64).eps
    rotation = matrix[:3, :3]
    if (not np.array_equal(matrix[3], [0., 0., 0., 1.])
            or np.max(np.abs(rotation.T @ rotation - np.eye(3))) > tolerance
            or abs(np.linalg.det(rotation)-1.) > tolerance):
        raise ValueError('Body-to-frame transform is not a proper rigid transform')
    return matrix


def rigid_transform_from_pose(position_xyz, quaternion_xyzw, *, native_precision):
    """Normalize only within an explicitly declared native quaternion precision."""
    position = _array(position_xyz, (3,), 'body pose position')
    quaternion = _array(quaternion_xyzw, (4,), 'body pose quaternion')
    if native_precision not in ('float32', 'float64'):
        raise ValueError('Explicit native float32 or float64 precision required')
    tolerance = 4 * np.finfo(np.dtype(native_precision)).eps
    norm = float(np.linalg.norm(quaternion))
    if norm == 0 or abs(norm-1.) > tolerance:
        raise ValueError('Body pose quaternion differs from a native unit quaternion')
    x, y, z, w = quaternion / norm
    matrix = np.eye(4)
    matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    matrix[:3, 3] = position
    return validate_rigid_transform(matrix)


def validate_cooked_body(record, *, native_precision):
    """Require positive actual mass, local COM and COM/body-frame column-major I.

    Ghost zero-mass nodes require a different explicit contract and are rejected.
    No inertia, COM, mass, or principal frame is supplied from a URDF/default.
    """
    if not isinstance(record, dict) or native_precision not in ('float32', 'float64'):
        raise ValueError('Cooked body dict and explicit native precision required')
    required = ('mass_kg', 'com_body_m', 'inertia_column_major9_kg_m2')
    if any(key not in record for key in required):
        raise ValueError('Missing actual cooked mass/COM/full9 inertia')
    mass = _array([record['mass_kg']], (1,), 'cooked mass')[0]
    if mass <= 0:
        raise ValueError('Actual cooked body mass must be positive; no ghost/default contract')
    com = _array(record['com_body_m'], (3,), 'cooked local COM')
    raw = _array(record['inertia_column_major9_kg_m2'], (9,), 'cooked COM/body inertia')
    if native_precision == 'float32' and not np.array_equal(raw, raw.astype(np.float32).astype(np.float64)):
        raise ValueError('Declared native float32 inertia must retain exact reported float32 values')
    tensor = raw.reshape(3, 3, order='F')
    scale = float(np.max(np.abs(tensor)))
    unit_roundoff = float(np.finfo(np.float32).eps) / 2 if native_precision == 'float32' else 0.
    entry_error = unit_roundoff * scale
    skew = float(np.max(np.abs(tensor-tensor.T)))
    if skew > 2 * entry_error:
        raise ValueError('Raw inertia skew exceeds the declared native precision envelope')
    symmetric = (tensor + tensor.T) / 2
    eigenvalues = np.linalg.eigvalsh(symmetric)
    # Every allowed entry perturbation has spectral norm <=3*entry_error.
    # Demand positivity throughout this declared precision envelope.
    spectral_error_bound = 3 * entry_error
    if eigenvalues[0] <= spectral_error_bound:
        raise ValueError('Cooked inertia is not positive definite over its precision envelope')
    return {'mass_kg': float(mass), 'com_body_m': com.tolist(),
            'inertia_at_com_body_frame_kg_m2': symmetric.tolist(),
            'raw_record': copy.deepcopy(record), 'raw_record_sha256': _sha(record),
            'evidence': {'native_precision': native_precision, 'column_major_at_com_body_frame': True,
                         'raw_inertia_column_major9_kg_m2': raw.tolist(),
                         'raw_max_skew_kg_m2': skew, 'entry_precision_error_bound_kg_m2': entry_error,
                         'permitted_skew_bound_kg_m2': 2*entry_error,
                         'symmetric_projection_max_change_kg_m2': float(np.max(np.abs(symmetric-tensor))),
                         'spectral_precision_error_bound_kg_m2': spectral_error_bound,
                         'symmetric_eigenvalues_kg_m2': eigenvalues.tolist(),
                         'symmetry_projection_applied': skew != 0,
                         'scope': 'Declared tensor precision envelope only; no native dynamics/physical acceptance'}}


def cooked_body_record_from_capture(row):
    """Schema adapter only; retains source path/handle, does not infer SDK frames."""
    if not isinstance(row, dict) or not isinstance(row.get('path'), str) or not row['path']:
        raise ValueError('Actual cooked capture must identify its native body path')
    required = ('mass_kg', 'com_body_m', 'inertia_column_major9_kg_m2')
    if any(key not in row for key in required):
        raise ValueError('Actual cooked capture lacks a required native property')
    return {**{key: copy.deepcopy(row[key]) for key in required},
            'source_native_path': row['path'], 'source_native_handle': row.get('native_handle'),
            'source_capture_row_sha256': _sha(row)}


def merge_cooked_bodies(items, *, destination_frame):
    """Merge any positive cooked bodies at their common COM in the named frame.

    Each item provides record/native_precision/transform_body_to_frame. COM is
    translated once; I is rotated once, then shifted by the parallel-axis law.
    Raw evidence and the complete transforms remain available for independent
    review. The caller must bind these transforms to its actual frame contract.
    """
    if not isinstance(destination_frame, str) or not destination_frame or not isinstance(items, (list, tuple)) or not items:
        raise ValueError('Named destination frame and nonempty cooked-body collection required')
    prepared = []
    source_paths = set()
    for item in items:
        if not isinstance(item, dict) or any(k not in item for k in ('record', 'native_precision', 'transform_body_to_frame')):
            raise ValueError('Cooked merge item requires actual record, precision and rigid transform')
        body = validate_cooked_body(item['record'], native_precision=item['native_precision'])
        source_path = item['record'].get('source_native_path', item['record'].get('path'))
        if source_path is not None:
            if not isinstance(source_path, str) or not source_path or source_path in source_paths:
                raise ValueError('A native cooked body must not be merged twice')
            source_paths.add(source_path)
        transform = validate_rigid_transform(item['transform_body_to_frame'])
        rotation = transform[:3, :3]
        point = rotation @ np.asarray(body['com_body_m']) + transform[:3, 3]
        inertia = rotation @ np.asarray(body['inertia_at_com_body_frame_kg_m2']) @ rotation.T
        prepared.append((body, transform, point, inertia))
    mass = math.fsum(body['mass_kg'] for body, _, _, _ in prepared)
    if not math.isfinite(mass):
        raise ValueError('Merged cooked mass overflow')
    com = sum((body['mass_kg']/mass)*point for body, _, point, _ in prepared)
    tensor = np.zeros((3, 3))
    for body, _, point, inertia in prepared:
        delta = point-com
        tensor += inertia + body['mass_kg'] * (float(delta@delta)*np.eye(3)-np.outer(delta, delta))
    if not np.isfinite(com).all() or not np.isfinite(tensor).all():
        raise ValueError('Merged cooked properties overflow')
    tensor = (tensor+tensor.T)/2 # exact symmetry of the analytic sum, binary64 roundoff only
    if np.linalg.eigvalsh(tensor)[0] <= 0:
        raise ValueError('Merged cooked inertia is not positive definite')
    return {'destination_frame': destination_frame, 'mass_kg': mass, 'com_body_m': com.tolist(),
            'inertia_at_com_body_frame_kg_m2': tensor.tolist(),
            'inertia_column_major9_kg_m2': tensor.reshape(9, order='F').tolist(),
            'evidence': [{'validated_body': body, 'transform_body_to_frame': transform.tolist(),
                          'com_in_destination_frame_m': point.tolist()} for body, transform, point, _ in prepared],
            'scope': 'Actual cooked property rigid-body mathematics only; no trajectory/physics certification'}


def validate_body_inertia(row, *, native_precision):
    """Public normalized actual-body API; precision is always explicit."""
    return validate_cooked_body(row, native_precision=native_precision)


def transform_body_inertia(row, rotation, translation, *, native_precision):
    """Express one actual cooked body at its COM in a different rigid frame.

    Translation changes COM only. Inertia stays about that COM; no parallel
    axis shift occurs until distinct bodies are actually merged.
    """
    body = validate_body_inertia(row, native_precision=native_precision)
    matrix = np.eye(4)
    matrix[:3, :3] = _array(rotation, (3, 3), 'body-to-frame rotation')
    matrix[:3, 3] = _array(translation, (3,), 'body-to-frame translation')
    matrix = validate_rigid_transform(matrix)
    normalized = merge_cooked_bodies([{'record': row, 'native_precision': native_precision,
                                       'transform_body_to_frame': matrix.tolist()}],
                                     destination_frame='caller_declared_destination_frame')
    return {**body, 'com_body_m': normalized['com_body_m'],
            'inertia_at_com_body_frame_kg_m2': normalized['inertia_at_com_body_frame_kg_m2'],
            'inertia_column_major9_kg_m2': normalized['inertia_column_major9_kg_m2'],
            'transform_body_to_destination_frame': matrix.tolist(),
            'transform_evidence': normalized['evidence']}
