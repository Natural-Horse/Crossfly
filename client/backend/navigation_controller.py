"""Native X500 teleport navigation and evaluator-only pose recording."""
import builtins
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import omni.physx
import omni.usd
from omni.isaac.dynamic_control import _dynamic_control as dc
from pxr import Usd, UsdPhysics
from x500_relative_navigation import RelativeNavigation

JOINT_NAMES = ('so100_shoulder_pan', 'so100_shoulder_lift', 'so100_elbow_flex',
               'so100_wrist_flex', 'so100_wrist_roll', 'so100_gripper')
FOLDED_POSITIONS = (0., .3, -.3, .10842, math.pi / 2, 0.)


class NavigationController:
    def __init__(self, robot_path, config):
        self._robot_root_path = robot_path
        self._dc = dc.acquire_dynamic_control_interface()
        self._articulation = self._state_body = dc.INVALID_HANDLE
        self._relative_navigation = RelativeNavigation(config['relative_navigation'])
        self._pin = None
        self._state_file = Path(config['model_state_file'])
        self._last_write = 0.
        self._subscription = omni.physx.acquire_physx_interface().subscribe_physics_step_events(self.step)

    def _resolve_handles(self):
        if self._articulation != dc.INVALID_HANDLE:
            return True
        root = omni.usd.get_context().get_stage().GetPrimAtPath(self._robot_root_path)
        roots = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(roots) != 1:
            raise RuntimeError('Navigation robot must contain exactly one articulation root')
        articulation = self._dc.get_articulation(str(roots[0].GetPath()))
        if articulation == dc.INVALID_HANDLE:
            return False
        body = self._dc.find_articulation_body(articulation, 'base_link')
        if body == dc.INVALID_HANDLE:
            raise RuntimeError('Navigation base_link is missing')
        self._articulation, self._state_body = articulation, body
        self._joints = {}
        for name in JOINT_NAMES:
            handle = self._dc.find_articulation_dof(articulation, name)
            if handle == dc.INVALID_HANDLE:
                raise RuntimeError('Missing folded robot joint: ' + name)
            self._joints[name] = handle
        return True

    def _read_state(self):
        pose = self._dc.get_rigid_body_pose(self._state_body)
        linear = self._dc.get_rigid_body_linear_velocity(self._state_body)
        angular = self._dc.get_rigid_body_angular_velocity(self._state_body)
        return tuple(np.asarray(value, dtype=float) for value in
                     ((pose.p.x, pose.p.y, pose.p.z), (pose.r.x, pose.r.y, pose.r.z, pose.r.w),
                      (linear.x, linear.y, linear.z), (angular.x, angular.y, angular.z)))

    def _teleport_relative_navigation(self, position, body_yaw):
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or not math.isfinite(body_yaw):
            raise ValueError('Navigation pose must be finite')
        self._pin = (position.copy(), np.array([0., 0., math.sin(body_yaw/2), math.cos(body_yaw/2)]))
        self._apply_pin()

    def _apply_pin(self):
        position, quaternion = self._pin
        self._dc.set_rigid_body_pose(self._state_body, dc.Transform(tuple(position), tuple(quaternion)))
        self._dc.set_rigid_body_linear_velocity(self._state_body, (0., 0., 0.))
        self._dc.set_rigid_body_angular_velocity(self._state_body, (0., 0., 0.))
        self._dc.wake_up_articulation(self._articulation)

    def _write_state(self, error=None):
        now = time.time()
        if error is None and now-self._last_write < .05:
            return
        position, quaternion, linear, angular = self._read_state()
        payload = dict(timestamp=now, body_name='base_link', state_body_name='base_link',
            position=position.tolist(), orientation_xyzw=quaternion.tolist(),
            linear_velocity_world=linear.tolist(), angular_velocity_world=angular.tolist(),
            state_position=position.tolist(), state_orientation_xyzw=quaternion.tolist(),
            state_linear_velocity_world=linear.tolist(), state_angular_velocity_world=angular.tolist(),
            control_state=dict(owner='navigation'),
            control_telemetry=dict(robot_kind='x500_so100', navigation_mode='teleport',
                                   physical_control_valid=error is None, physical_control_error=error))
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._state_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, allow_nan=False))
        os.replace(temporary, self._state_file)
        self._last_write = now

    def step(self, dt):
        if dt <= 0 or not self._resolve_handles():
            return
        try:
            if self._pin is None:
                position, quaternion, _, _ = self._read_state()
                self._pin = position.copy(), quaternion.copy()
            self._apply_pin()
            for name, position in zip(JOINT_NAMES, FOLDED_POSITIONS):
                self._dc.set_dof_position_target(self._joints[name], position)
            self._relative_navigation.step(self, dt)
            self._apply_pin()
            self._write_state()
        except Exception as exc:
            self._write_state(str(exc))
            self.destroy()
            raise

    def destroy(self):
        self._subscription = None


def install_hover_controller(robot_path, usd_file=None, config=None):
    previous = getattr(builtins, '_CrossFly_VISUALFM_HOVER', None)
    if previous is not None:
        previous.destroy()
    controller = NavigationController(robot_path, config)
    builtins._CrossFly_VISUALFM_HOVER = controller
    return controller
