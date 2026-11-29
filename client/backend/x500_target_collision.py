"""Closed world meshes from the target's original native PhysX convex pieces.

The target's render surface is not its physical convex decomposition. Each
native convex piece is retained independently, including its interior. A
Minkowski cube contains its spherical contact margin and measured pose budget.
"""
import math
import itertools

import numpy as np

from x500_grasp_geometry import quaternion_rotation_xyzw


def convex_piece_mesh(vertices, padding_m):
    from scipy.spatial import ConvexHull
    points = np.asarray(vertices, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or not math.isfinite(padding_m) or padding_m < 0):
        raise ValueError('Invalid original native convex geometry or padding')
    original = points
    # Shifting all supporting planes can extend acute tips by metres. The
    # cube contains the requested radius ball, with bounded sqrt(3)*padding
    # expansion. Cast before rebuilding: this is the actual GPU mesh format.
    cube = np.asarray(list(itertools.product((-1., 1.), repeat=3))) * (padding_m + 1e-6)
    points = np.asarray((points[:, None, :] + cube).reshape(-1, 3), dtype=np.float32)
    points = np.unique(points, axis=0).astype(np.float64)
    hull = ConvexHull(points)
    margin = original @ hull.equations[:, :3].T + hull.equations[:, 3] + padding_m
    if margin.max() >= 0:
        raise ArithmeticError('GPU convex mesh does not contain the complete padded native solid')
    faces = []
    for face, plane in zip(hull.simplices, hull.equations):
        a, b, c = map(int, face)
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        if np.dot(normal, plane[:3]) < 0:
            b, c = c, b
        gpu_normal = np.cross(points[b].astype(np.float32) - points[a].astype(np.float32),
                              points[c].astype(np.float32) - points[a].astype(np.float32))
        if np.dot(gpu_normal.astype(np.float64), plane[:3]) <= 0:
            raise ArithmeticError('GPU native target triangle is degenerate or faces inward')
        faces.append([a, b, c])
    return {'vertices': points.tolist(), 'faces': faces}


def target_meshes(native_pieces, coverage, position, quaternion_xyzw,
                  base_position, base_quaternion_xyzw, translation_budget_m,
                  rotation_budget_rad):
    if (not native_pieces or not math.isfinite(translation_budget_m)
            or translation_budget_m < 0 or not math.isfinite(rotation_budget_rad)
            or not 0 <= rotation_budget_rad <= math.pi):
        raise ValueError('Invalid physical target geometry or pose budget')
    rotation = quaternion_rotation_xyzw(base_quaternion_xyzw).T
    quaternion_rotation_xyzw(quaternion_xyzw)
    b, t = np.asarray(base_quaternion_xyzw), np.asarray(quaternion_xyzw)
    b, t = b / np.linalg.norm(b), t / np.linalg.norm(t)
    local_xyz = b[3] * t[:3] - t[3] * b[:3] - np.cross(b[:3], t[:3])
    local_w = b[3] * t[3] + np.dot(b[:3], t[:3])
    pose = [*(rotation @ (np.asarray(position) - base_position)).tolist(),
            float(local_w), *local_xyz.tolist()]
    output = []
    for link, pieces in native_pieces.items():
        contact = float(coverage['padding_m_by_link'][link])
        for index, vertices in enumerate(pieces):
            lever = float(np.linalg.norm(vertices, axis=1).max())
            padding = contact + translation_budget_m + 2 * math.sin(rotation_budget_rad / 2) * lever
            mesh = convex_piece_mesh(vertices, padding)
            output.append({'name': f'original_target_native_{link}_{index}',
                           **mesh, 'pose': pose,
                           'native_geometry_sha256': coverage['native_geometry_sha256'],
                           'contact_padding_m': contact, 'total_padding_m': padding})
    return output
