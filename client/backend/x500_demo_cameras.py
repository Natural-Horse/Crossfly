"""Independent, level X500 demo cameras; original collection cameras stay intact.

Call ``update`` using the actual rigid-body pose before each rendered frame.
X500's arm/front is body -X. USD cameras look along local -Z with local +Y up.
The native Kit ``omni:kit:cameraLock`` property disables mouse navigation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import numpy as np


RESOLUTION = (1280, 720)
TARGET_FPS = 30
FOCAL_LENGTH_MM = 18.147562
HORIZONTAL_FOV_DEG = 60.0
CAMERA_LOCK_ATTRIBUTE = "omni:kit:cameraLock"


@dataclass(frozen=True)
class CameraSpec:
    name: str
    prim_path: str
    forward_m: float
    right_m: float
    height_m: float
    view_yaw_deg: float = 0.0
    pitch_deg: float | None = None
    look_at_height_m: float | None = None


REAR = CameraSpec("rear", "/World/X500DemoRearCamera", -1.5, 0.0, 0.7,
                  pitch_deg=-20.0)
# A lower front-quarter angle keeps the rotors above the arm in the image.
GRASP = CameraSpec("grasp", "/World/X500DemoGraspCamera", 1.15, 0.85, 0.25,
                   look_at_height_m=-0.22)


def _vector(value, size, label):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{label} must contain {size} finite values")
    return value


def actual_body_yaw(quaternion_xyzw):
    q = _vector(quaternion_xyzw, 4, "quaternion_xyzw")
    if not math.isclose(float(np.linalg.norm(q)), 1.0, abs_tol=1e-3):
        raise ValueError("Actual body quaternion must have unit length")
    x, y, z, w = q / np.linalg.norm(q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def camera_pose(position_world_m, quaternion_xyzw, spec, *, rigid_to_body=False):
    """Return position and camera-to-world rotation, independent of roll/pitch."""
    p = _vector(position_world_m, 3, "position_world_m")
    heading = actual_body_yaw(quaternion_xyzw) + math.pi
    forward = np.array([math.cos(heading), math.sin(heading), 0.0])
    right = np.array([math.sin(heading), -math.cos(heading), 0.0])
    values = [spec.forward_m, spec.right_m, spec.height_m, spec.view_yaw_deg]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Camera offsets and yaw must be finite")
    camera_position = p + spec.forward_m * forward + spec.right_m * right
    camera_position[2] += spec.height_m
    if spec.look_at_height_m is not None:
        if spec.pitch_deg is not None or not math.isfinite(spec.look_at_height_m):
            raise ValueError("Use either a finite look-at height or a pitch")
        if spec.view_yaw_deg != 0.0:
            raise ValueError("Look-at cameras do not take a separate view yaw")
        target = p + np.array([0.0, 0.0, spec.look_at_height_m])
        optical_forward = target - camera_position
        length = np.linalg.norm(optical_forward)
        if length <= 1e-9:
            raise ValueError("Camera and look-at target must differ")
        optical_forward /= length
    else:
        if spec.pitch_deg is None or not math.isfinite(spec.pitch_deg):
            raise ValueError("Camera pitch must be finite")
        if abs(spec.pitch_deg) >= 90.0:
            raise ValueError("Camera pitch must lie strictly between -90 and 90")
        view_heading = heading + math.radians(spec.view_yaw_deg)
        pitch = math.radians(spec.pitch_deg)
        optical_forward = np.array([math.cos(pitch) * math.cos(view_heading),
                                    math.cos(pitch) * math.sin(view_heading),
                                    math.sin(pitch)])
    camera_right = np.cross(optical_forward, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(camera_right) <= 1e-9:
        raise ValueError("Level camera cannot look exactly vertically")
    camera_right /= np.linalg.norm(camera_right)
    camera_back = -optical_forward
    camera_up = np.cross(camera_back, camera_right)
    rotation = np.stack([camera_right, camera_up, camera_back], axis=1)
    if rigid_to_body:
        x, y, z, w = _vector(quaternion_xyzw, 4, "quaternion_xyzw")
        norm = math.sqrt(x*x + y*y + z*z + w*w)
        x, y, z, w = x/norm, y/norm, z/norm, w/norm
        body_rotation = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        yaw = actual_body_yaw(quaternion_xyzw)
        yaw_rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                                 [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        correction = body_rotation @ yaw_rotation.T
        camera_position = p + correction @ (camera_position - p)
        rotation = correction @ rotation
    return camera_position, rotation


class X500DemoCameras:
    """Own only two world camera prims; the caller owns pose and rendering cadence."""

    def __init__(self, stage, rear=REAR, grasp=GRASP, *, rigid_rear_views=False):
        from pxr import Sdf, UsdGeom

        self.stage = stage
        self.rigid_rear_views = bool(rigid_rear_views)
        if self.rigid_rear_views:
            grasp = replace(rear, name="grasp", prim_path=GRASP.prim_path)
        self.specs = {"rear": rear, "grasp": grasp}
        if rear.prim_path == grasp.prim_path:
            raise ValueError("Demo camera prim paths must be distinct")
        self._cameras = {}
        self._ops = {}
        self._viewport = None
        self._active_view = None
        self._updated = False
        aperture = 2.0 * FOCAL_LENGTH_MM * math.tan(math.radians(HORIZONTAL_FOV_DEG / 2.0))
        for name, spec in self.specs.items():
            if spec.prim_path not in (REAR.prim_path, GRASP.prim_path):
                raise ValueError("Only the independent X500 demo camera paths are supported")
            existing = stage.GetPrimAtPath(spec.prim_path)
            if existing.IsValid() and not existing.IsA(UsdGeom.Camera):
                raise ValueError(f"Demo camera path already contains a non-camera: {spec.prim_path}")
            camera = UsdGeom.Camera.Define(stage, spec.prim_path)
            camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
            camera.CreateFocalLengthAttr(FOCAL_LENGTH_MM)
            camera.CreateHorizontalApertureAttr(aperture)
            camera.CreateVerticalApertureAttr(aperture * RESOLUTION[1] / RESOLUTION[0])
            camera.CreateClippingRangeAttr((0.01, 1000.0))
            camera.GetPrim().CreateAttribute(CAMERA_LOCK_ATTRIBUTE, Sdf.ValueTypeNames.Bool,
                                             custom=True).Set(True)
            xform = UsdGeom.Xformable(camera.GetPrim())
            xform.ClearXformOpOrder()
            self._ops[name] = xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
            # No inherited transform, even if the scene's /World has authored xforms.
            xform.SetResetXformStack(True)
            self._cameras[name] = camera

    def update(self, position_world_m, quaternion_xyzw):
        from pxr import Gf

        poses = {name: camera_pose(position_world_m, quaternion_xyzw, spec, rigid_to_body=self.rigid_rear_views)
                 for name, spec in self.specs.items()}
        for name, (position, rotation) in poses.items():
            matrix = np.eye(4)
            matrix[:3, :3] = rotation.T  # Gf uses row vectors.
            matrix[3, :3] = position
            self._ops[name].Set(Gf.Matrix4d(*matrix.ravel().tolist()))
            self._cameras[name].GetPrim().GetAttribute(CAMERA_LOCK_ATTRIBUTE).Set(True)
        self._updated = True
        if self._viewport is not None:
            self._viewport.camera_path = self.specs[self._active_view].prim_path
            self._viewport.resolution = RESOLUTION

    def activate_viewport(self, viewport_api, view="rear"):
        if view not in self.specs:
            raise ValueError(f"Unknown demo camera view: {view}")
        if not self._updated:
            raise RuntimeError("Update the cameras from an actual body pose before activation")
        self._viewport = viewport_api
        self._active_view = view
        # Render updates are independent of the paused physics timeline.
        viewport_api.freeze_frame = False
        viewport_api.updates_enabled = True
        viewport_api.camera_path = self.specs[view].prim_path
        viewport_api.resolution = RESOLUTION

    def describe(self):
        aperture = 2.0 * FOCAL_LENGTH_MM * math.tan(math.radians(HORIZONTAL_FOV_DEG / 2.0))
        return {"resolution": list(RESOLUTION), "target_fps": TARGET_FPS,
                "focal_length_mm": FOCAL_LENGTH_MM,
                "horizontal_fov_deg": HORIZONTAL_FOV_DEG,
                "vertical_fov_deg": math.degrees(2.0 * math.atan(
                    math.tan(math.radians(HORIZONTAL_FOV_DEG / 2.0)) * 9.0 / 16.0)),
                "horizontal_aperture_mm": aperture,
                "vertical_aperture_mm": aperture * 9.0 / 16.0,
                "front_axis_body": "-X", "follow": "full_body_pose" if self.rigid_rear_views else "actual_position_and_yaw_only",
                "camera_lock_attribute": CAMERA_LOCK_ATTRIBUTE,
                "views": {name: asdict(spec) for name, spec in self.specs.items()}}
