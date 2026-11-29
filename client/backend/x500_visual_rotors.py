"""Slow visual rotor animation, independent of rigid bodies/joints/control.

The native X500 visuals roots are instance roots. Their propeller descendants
are instance proxies and contain STL origin offsets, so spin the render-only
visuals container about the rotor link's local hub, preserving original affine
transforms. Collision geometry, link transforms and physical joints are untouched.
"""
from __future__ import annotations

import math

import numpy as np


ROTOR_DIRECTIONS = {
    "rotor_front_right_link": 1, "rotor_rear_left_link": 1,  # Original prop_ccw.stl.
    "rotor_front_left_link": -1, "rotor_rear_right_link": -1,  # Original prop_cw.stl.
}


class X500VisualRotors:
    def __init__(self, stage, robot_path="/World/X500SO100", cycles_per_second=1.5):
        from pxr import Usd, UsdGeom, UsdPhysics

        if not math.isfinite(cycles_per_second) or cycles_per_second <= 0:
            raise ValueError("Visual rotor frequency must be finite and positive")
        root = stage.GetPrimAtPath(robot_path)
        if not root.IsValid():
            raise ValueError("X500 robot prim is missing: " + robot_path)
        candidates = {name: [] for name in ROTOR_DIRECTIONS}
        for prim in Usd.PrimRange(root):
            if prim.GetName() in candidates:
                candidates[prim.GetName()].append(prim)
        self.stage, self.frequency = stage, float(cycles_per_second)
        self._entries = []
        self._previous_time = None
        self._angle_deg = 0.0
        self._closed = False
        # Validate every rotor before authoring any visual animation attributes.
        validated = []
        for name, direction in ROTOR_DIRECTIONS.items():
            if len(candidates[name]) != 1:
                raise ValueError("Expected exactly one native rotor link: " + name)
            link = candidates[name][0]
            visual = stage.GetPrimAtPath(str(link.GetPath()) + "/visuals")
            if not visual.IsValid() or visual.IsInstanceProxy():
                raise ValueError("Rotor has no editable render-only visuals root: " + name)
            descendants = list(Usd.PrimRange(visual, Usd.TraverseInstanceProxies()))
            if any(prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI)
                   or prim.IsA(UsdPhysics.Joint) for prim in descendants):
                raise ValueError("Rotor visuals contain physics geometry: " + name)
            propeller = [prim for prim in descendants if prim.GetName() == "official_propeller"]
            if len(propeller) != 1 or not any(prim.IsA(UsdGeom.Mesh) for prim in
                    Usd.PrimRange(propeller[0], Usd.TraverseInstanceProxies())):
                raise ValueError("Rotor visuals lack the original propeller mesh: " + name)
            xform = UsdGeom.Xformable(visual)
            if not xform or xform.GetResetXformStack():
                raise ValueError("Rotor visuals must inherit the physical rotor link transform")
            if visual.GetAttribute("xformOp:rotateZ:x500_demo_spin").IsValid():
                raise ValueError("Visual rotor animation is already installed: " + name)
            validated.append((visual, xform, direction))
        for visual, xform, direction in validated:
            original_ops = xform.GetOrderedXformOps()
            original_matrix = xform.GetLocalTransformation()
            op = xform.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble, "x500_demo_spin")
            op.Set(0.0)
            # USD row-vector composition becomes original_affine @ hub_rotation.
            xform.SetXformOpOrder([op] + original_ops, resetXformStack=False)
            self._entries.append((visual, xform, original_ops, op, direction, original_matrix))

    def update(self, sim_time_s, rotor_thrusts_n=None):
        if self._closed:
            raise RuntimeError("Visual rotor animation is closed")
        stamp = float(sim_time_s)
        if not math.isfinite(stamp) or (self._previous_time is not None and stamp < self._previous_time):
            raise ValueError("Visual rotor SIM time must be finite and monotonic")
        spinning = True
        if rotor_thrusts_n is not None:
            thrusts = np.asarray(rotor_thrusts_n, dtype=np.float64)
            if thrusts.shape != (4,) or not np.all(np.isfinite(thrusts)) or np.any(thrusts < 0):
                raise ValueError("Rotor thrust telemetry must contain four nonnegative finite values")
            spinning = bool(np.any(thrusts > 1e-6))
        if self._previous_time is not None and spinning:
            self._angle_deg = (self._angle_deg + 360.0 * self.frequency * (stamp - self._previous_time)) % 360.0
        self._previous_time = stamp
        for _visual, _xform, _old_ops, op, direction, _matrix in self._entries:
            op.Set(direction * self._angle_deg)

    def describe(self):
        return {"visual_only": True, "cycles_per_sim_second": self.frequency,
                "pivot": "physical_rotor_link_local_origin", "physics_properties_changed": False,
                "visual_roots": [{"path": str(visual.GetPath()), "direction": direction,
                    "original_local_matrix": np.array(matrix).tolist()}
                    for visual, _xform, _ops, _op, direction, matrix in self._entries]}

    def close(self):
        if self._closed:
            return
        self._closed = True
        first_error = None
        for visual, xform, old_ops, op, _direction, _matrix in self._entries:
            try:
                xform.SetXformOpOrder(old_ops, resetXformStack=False)
                visual.RemoveProperty(op.GetOpName())
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    destroy = close
