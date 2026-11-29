"""Explicit visual attachment: preserve the object pose relative to the real hand.

Only the configured object's runtime USD properties are authored. This is not
force closure or a physical joint, and never writes robot or joint state.
"""
import copy
import math

import numpy as np

from x500_grasp_geometry import quaternion_rotation_xyzw


ASSISTED_DRIFT_M = .001
ASSISTED_ROTATION_RAD = .005
ATTACHMENT_MODE = 'kinematic_follow'


def _vector(value, size, label):
    result = np.array([value[i] for i in range(len(value))], dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError('Invalid assisted ' + label)
    return result


def rigid_matrix(position, quaternion_xyzw):
    """Gf row-vector rigid transform, built from a native world pose."""
    quat = _vector(quaternion_xyzw, 4, 'body quaternion')
    if abs(float(np.linalg.norm(quat)) - 1.) > 1e-3:
        raise ValueError('Assisted native body quaternion must be unit length')
    quat /= np.linalg.norm(quat)
    result = np.eye(4)
    result[:3, :3] = quaternion_rotation_xyzw(quat).T
    result[3, :3] = _vector(position, 3, 'body position')
    return result


def _affine(value):
    result = np.asarray(value, dtype=float)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
            or not np.allclose(result[:, 3], [0., 0., 0., 1.], atol=1e-12, rtol=0)
            or abs(float(np.linalg.det(result[:3, :3]))) < 1e-15):
        raise ValueError('Assisted transform must be a finite invertible row-vector affine matrix')
    return result


def frozen_relative_transforms(render_world, body_world, hand_world):
    """Keep render scale/offset separate from the native rigid body frame."""
    render, body, hand = map(_affine, (render_world, body_world, hand_world))
    return render @ np.linalg.inv(body), body @ np.linalg.inv(hand)


def followed_transforms(render_in_body, body_in_hand, hand_world, parent_world,
                        reset_xform_stack=False):
    render_offset, relative, hand, parent = map(
        _affine, (render_in_body, body_in_hand, hand_world, parent_world))
    body = relative @ hand
    world = render_offset @ body
    local = world if reset_xform_stack else world @ np.linalg.inv(parent)
    return body, world, local


class AssistedAttachment:
    def __init__(self, stage, dc, target_path, jaw_path):
        self.stage, self.dc = stage, dc
        self.target_path, self.jaw_path = str(target_path), str(jaw_path)
        if (not self.target_path.startswith('/') or not self.jaw_path.startswith('/')
                or self.target_path == self.jaw_path
                or self.target_path.startswith(self.jaw_path + '/')
                or self.jaw_path.startswith(self.target_path + '/')):
            raise ValueError('Assisted object and hand must be separate absolute prim paths')
        self.prepared = self.attached = False
        self.pose_write_count = 0
        self._saved_attributes = []
        self._reference = None

    def _world(self, prim):
        if prim.IsPseudoRoot():
            return np.eye(4)
        return np.asarray(self.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            self.Usd.TimeCode.Default()), dtype=float)

    def _pose(self, path):
        handle = self.dc.get_rigid_body(path)
        pose = self.dc.get_rigid_body_pose(handle)
        return rigid_matrix(pose.p, pose.r)

    def _set_saved(self, attr, value):
        self._saved_attributes.append((attr, attr.HasAuthoredValueOpinion(), copy.deepcopy(attr.Get())))
        if not attr.Set(value):
            raise RuntimeError('Could not author assisted object property: ' + str(attr.GetPath()))

    def prepare(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
        if self.prepared:
            raise RuntimeError('Assisted object is already prepared')
        self.Gf, self.Usd, self.UsdGeom = Gf, Usd, UsdGeom
        self.target_prim = self.stage.GetPrimAtPath(self.target_path)
        jaw = self.stage.GetPrimAtPath(self.jaw_path)
        if (not self.target_prim.IsValid() or not jaw.IsValid()
                or not self.target_prim.HasAPI(UsdPhysics.RigidBodyAPI)):
            raise ValueError('Assisted attachment requires the configured original rigid object and hand')
        handle = self.dc.get_rigid_body(self.target_path)
        properties = self.dc.get_rigid_body_properties(handle)
        self.mass_kg = float(properties.mass)
        self.com_body_m = _vector(properties.cMassLocalPose, 3, 'body COM')
        if not math.isfinite(self.mass_kg) or self.mass_kg <= 0:
            raise ValueError('Assisted original object mass must be finite and positive')
        self._body_world = self._pose(self.target_path)
        self._render_in_body = self._world(self.target_prim) @ np.linalg.inv(self._body_world)
        self._initial_com = (np.r_[self.com_body_m, 1.] @ self._body_world)[:3]
        xform = UsdGeom.Xformable(self.target_prim)
        self._reset_xform_stack = xform.GetResetXformStack()
        # Vt.TokenArray is an immutable getter result without Python pickle
        # support; copying its scalar tokens preserves the authored stack.
        self._old_order = list(xform.GetXformOpOrderAttr().Get() or [])
        self._old_order_authored = xform.GetXformOpOrderAttr().HasAuthoredValueOpinion()
        name = 'xformOp:transform:x500_assisted'
        if self.target_prim.HasAttribute(name):
            raise RuntimeError('Assisted runtime transform already exists')
        # No transform changes until attach; only this original target's schemas.
        rigid = UsdPhysics.RigidBodyAPI(self.target_prim)
        try:
            self._set_saved(rigid.CreateKinematicEnabledAttr(), True)
            if self.target_prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
                self._set_saved(PhysxSchema.PhysxRigidBodyAPI(self.target_prim).CreateDisableGravityAttr(), True)
            for prim in Usd.PrimRange(self.target_prim):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    self._set_saved(UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(), False)
        except Exception:
            for attr, authored, value in reversed(self._saved_attributes):
                attr.Set(value) if authored else attr.Clear()
            self._saved_attributes.clear()
            raise
        self.prepared = True
        return self.body_state()

    def attach(self):
        if not self.prepared or self.attached:
            raise RuntimeError('Assisted attach requires one prepared, unattached original object')
        # Use the actual hand now and the exact original object's visible affine
        # transform. The object's rigid/render residual was captured before the
        # schema change, so no stale post-kinematic DC getter is needed.
        world = self._world(self.target_prim)
        self._body_world = np.linalg.inv(self._render_in_body) @ world
        hand = self._pose(self.jaw_path)
        self._render_in_body, self._body_in_hand = frozen_relative_transforms(
            world, self._body_world, hand)
        self._reference = self._make_reference(hand)
        xform = self.UsdGeom.Xformable(self.target_prim)
        self._matrix_op = xform.AddTransformOp(opSuffix='x500_assisted')
        xform.SetXformOpOrder([self._matrix_op], resetXformStack=self._reset_xform_stack)
        self.attached = True
        self.update()
        return self.reference

    def update(self):
        if not self.attached:
            return self.body_state()
        parent = self.target_prim.GetParent()
        parent_world = self._world(parent)
        self._body_world, _, local = followed_transforms(
            self._render_in_body, self._body_in_hand, self._pose(self.jaw_path),
            parent_world, self._reset_xform_stack)
        if not self._matrix_op.Set(self.Gf.Matrix4d(*local.reshape(-1).tolist())):
            raise RuntimeError('Could not update configured assisted object transform')
        self.pose_write_count += 1
        return self.body_state()

    def _state(self, body_world, mass_kg, com_body_m):
        matrix = _affine(body_world)
        rotation = self.Gf.Matrix3d(*matrix[:3, :3].reshape(-1).tolist())
        quat = rotation.ExtractRotation().GetQuat()
        return {'position_world_m': matrix[3, :3].tolist(),
                'quaternion_xyzw': [*map(float, quat.GetImaginary()), float(quat.GetReal())],
                'com_world_m': (np.r_[com_body_m, 1.] @ matrix)[:3].tolist(),
                'com_body_m': np.asarray(com_body_m).tolist(), 'mass_kg': mass_kg,
                'linear_velocity_world_m_s': [0., 0., 0.],
                'angular_velocity_world_rad_s': [0., 0., 0.],
                'state_source': 'assisted kinematic commanded pose; not physical holding evidence'}

    def body_state(self, path=None):
        if not self.prepared:
            raise RuntimeError('Assisted object has not been prepared')
        if path is not None and str(path) != self.target_path:
            if str(path) != self.jaw_path:
                raise ValueError('Assisted state can only read its configured target or hand')
            handle = self.dc.get_rigid_body(self.jaw_path)
            properties = self.dc.get_rigid_body_properties(handle)
            state = self._state(self._pose(self.jaw_path), float(properties.mass),
                                _vector(properties.cMassLocalPose, 3, 'hand COM'))
            state['linear_velocity_world_m_s'] = _vector(
                self.dc.get_rigid_body_linear_velocity(handle), 3, 'hand velocity').tolist()
            state['angular_velocity_world_rad_s'] = _vector(
                self.dc.get_rigid_body_angular_velocity(handle), 3, 'hand angular velocity').tolist()
            state['state_source'] = 'actual native hand body'
            return state
        return self._state(self._body_world, self.mass_kg, self.com_body_m)

    def _make_reference(self, hand):
        target = self.body_state()
        # The collision reference needs the original hand frame, not its COM.
        jaw = self.body_state(self.jaw_path)
        com_relative = np.r_[target['com_world_m'], 1.] @ np.linalg.inv(hand)
        return {'target': target, 'jaw': jaw,
                'target_com_in_jaw_frame_m': com_relative[:3].tolist(),
                'target_rotation_in_jaw_frame': (
                    hand[:3, :3] @ self._body_world[:3, :3].T).tolist()}

    @property
    def reference(self):
        if not self.attached:
            raise RuntimeError('Assisted collision reference requires attachment')
        return copy.deepcopy(self._reference)

    def payload_cover(self, raw_spheres):
        from x500_carry_envelope import assisted_payload_cover
        return assisted_payload_cover(raw_spheres, self.reference)

    def transfer_metadata(self):
        return {'target_path': self.target_path, 'attachment_mode': ATTACHMENT_MODE,
                'assisted_attachment': True, 'physical_attachment': False,
                'actual_contact_verified': False, 'motion_stage': 'assisted_carry',
                'reference': self.reference, 'maximum_relative_drift_m': ASSISTED_DRIFT_M,
                'maximum_relative_rotation_rad': ASSISTED_ROTATION_RAD,
                'collision_model_link': 'so100_gripper', 'static_world_retained': True}

    def close(self, preserve_pose=True):
        """Restore object schemas; keep the final affine pose on ordinary release.

        A released runtime delta composes with the original op stack, so its
        original scale and op values remain intact. Stage-discard cleanup can
        request an exact snapshot rollback with preserve_pose=False.
        """
        if not self.prepared:
            return
        if self.attached:
            xform = self.UsdGeom.Xformable(self.target_prim)
            final_local = np.asarray(xform.GetLocalTransformation(), dtype=float)
            order = xform.GetXformOpOrderAttr()
            order.Set(self._old_order) if self._old_order_authored else order.Clear()
            self.target_prim.RemoveProperty('xformOp:transform:x500_assisted')
            if preserve_pose:
                original_local = np.asarray(xform.GetLocalTransformation(), dtype=float)
                delta = final_local @ np.linalg.inv(original_local)
                # A distinct suffix also allows another pickup/release episode
                # without overwriting a previously composed release transform.
                suffix = 'x500_assisted_release'
                index = 1
                while self.target_prim.HasAttribute('xformOp:transform:' + suffix):
                    suffix = 'x500_assisted_release_' + str(index)
                    index += 1
                released = xform.AddTransformOp(opSuffix=suffix)
                released.Set(self.Gf.Matrix4d(*delta.reshape(-1).tolist()))
        for attr, authored, value in reversed(self._saved_attributes):
            attr.Set(value) if authored else attr.Clear()
        self.attached = self.prepared = False
