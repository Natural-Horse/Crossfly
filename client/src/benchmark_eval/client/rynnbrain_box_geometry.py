"""World-space box points using the RynnBrain 1.1 cookbook convention.

The upstream prompt calls the angles radians but also says [-1, 1] maps to
[-180, 180] degrees. The cookbook's executable code multiplies by pi and
applies Rz(roll) @ Ry(yaw) @ Rx(pitch); that convention is used here. Angles
and center are predictions, not measurements of physical mass or contact.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def box_world_geometry(box, world_from_optical, *, max_top_tilt_deg=20.0):
    """Convert one camera optical box to world and select its upper face.

    Box = center xyz, local dimensions xyz in metres, normalized pitch/yaw/
    roll. The center is the 3D OBB center, not a mass centroid. The top-face
    center is the OBB face whose outward normal has the largest positive
    world-Z component. A flag reports if its tilt is within the explicit
    threshold; no AABB top/corner is substituted.

    ``world_from_optical`` is a 4x4 column-vector transform using camera
    optical x-right, y-down, z-forward and world +Z up. Caller is responsible
    for capturing the transform at the corresponding image timestamp.
    """
    value = np.asarray(box, dtype=np.float64)
    transform = np.asarray(world_from_optical, dtype=np.float64)
    if value.shape != (9,) or not np.isfinite(value).all():
        raise ValueError("box must contain nine finite values")
    if value[2] <= 0 or np.any(value[3:6] <= 0):
        raise ValueError("box must be in front of camera with positive dimensions")
    if np.any(np.abs(value[6:]) > 1):
        raise ValueError("normalized box angles must be in [-1, 1]")
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("world_from_optical must be a finite 4x4 matrix")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6, rtol=0)):
        raise ValueError("world_from_optical must be a rigid right-handed transform")
    if not math.isfinite(max_top_tilt_deg) or not 0 <= max_top_tilt_deg < 90:
        raise ValueError("max_top_tilt_deg must be finite and in [0, 90)")

    pitch, yaw, roll = np.pi * value[6:9]
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    world_from_box = rotation @ rz @ ry @ rx
    center = rotation @ value[:3] + transform[:3, 3]
    corners = np.array([center + world_from_box @ (value[3:6] * np.array(sign) / 2)
                        for sign in itertools.product((-1, 1), repeat=3)])
    axis = int(np.argmax(np.abs(world_from_box[2, :])))
    sign = 1. if world_from_box[2, axis] >= 0 else -1.
    normal = sign * world_from_box[:, axis]
    tilt_deg = math.degrees(math.acos(float(np.clip(normal[2], -1., 1.))))
    top = center + normal * (value[3 + axis] / 2)
    return {"center_world_m": center.tolist(), "corners_world_m": corners.tolist(),
            "top_face_center_world_m": top.tolist(), "top_face_normal_world": normal.tolist(),
            "top_face_local_axis": axis, "top_face_tilt_deg": tilt_deg,
            "top_face_approximately_horizontal": tilt_deg <= max_top_tilt_deg,
            "max_top_tilt_deg": float(max_top_tilt_deg),
            "angles_convention": "normalized_pi_Rz_roll_Ry_yaw_Rx_pitch"}
