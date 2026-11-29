"""X500 + SO100 physics preparation and body-frame rotor actuation.

Preparation is performed with the timeline stopped. Flight only applies forces
at the original rotor mounts and their yaw reaction torque; it never writes a
body pose or joint state. Task parsing and navigation remain in the collector.
"""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np


ARM_JOINT_NAMES = (
    "so100_shoulder_pan", "so100_shoulder_lift", "so100_elbow_flex",
    "so100_wrist_flex", "so100_wrist_roll",
)
GRIPPER_JOINT_NAME = "so100_gripper"
ARM_EFFORT_LIMIT_NM = None
# PhysX represents an unrestricted force drive with its largest float32 force.
# Keep this finite so native readbacks and ordinary JSON diagnostics stay valid.
UNLIMITED_ARM_DRIVE_EFFORT_NM = float(np.finfo(np.float32).max)
FLIGHT_FOLDED = (0.0, 0.3, -0.3, 0.10842, math.pi / 2)
# Complete retained robot/payload cover is self-clear at this carry goal and
# fits the original fine EGO map; every request still requires a native plan.
# The navigation-only initialization continues to use FLIGHT_FOLDED.
CARRY_FOLDED = (0.0, 0.65, -0.35, 0.58, 0.88)
JOINT_NAMES = (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME)
URDF_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "x500_so100" / "urdf"
    / "official_x500_so100_urdf_studio" / "official_x500_so100_aerial_manipulator.urdf"
)
ROTOR_LINK_NAMES = (
    "rotor_front_right_link", "rotor_rear_left_link",
    "rotor_front_left_link", "rotor_rear_right_link",
)
YAW_COEFFICIENTS = np.array([0.02, 0.02, -0.02, -0.02])
# Common robot material for the controlled high-friction physical comparison.
# This is a USD authoring/readback contract, not a native patch-force bound.
FINGER_CONTACT_FRICTION = 20.0


def validate_finger_contact_materials(materials):
    """Require both original finger surfaces and the complete bound material."""
    sides = ('/visuals/Fixed_Jaw/', '/visuals/Moving_Jaw/')
    if (not materials or
            any(not any(side in item['collider'] for item in materials) for side in sides) or
            len({item['collider'] for item in materials}) != len(materials) or
            any(item['static_friction'] != FINGER_CONTACT_FRICTION or
                item['dynamic_friction'] != FINGER_CONTACT_FRICTION or
                item['restitution'] != 0.0 or item['combine_mode'] != 'max'
                for item in materials)):
        raise ValueError('High-friction original finger material bindings are incomplete')


def validate_contact_gravity(stage, scene_prim):
    """The physical rotor and contact model use SI units and earth Z gravity."""
    from pxr import UsdGeom, UsdPhysics
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise ValueError('X500 physical cases require metre units and world Z-up')
    scene = UsdPhysics.Scene(scene_prim)
    magnitude = scene.GetGravityMagnitudeAttr().Get()
    direction = scene.GetGravityDirectionAttr().Get()
    if (magnitude is None or not math.isfinite(magnitude) or
            not math.isclose(magnitude, 9.81, rel_tol=1e-6) or direction is None or
            not np.allclose(np.asarray(direction), [0., 0., -1.], rtol=0, atol=1e-6)):
        raise ValueError('X500 rotor/contact model requires explicit gravity (0,0,-1), 9.81m/s^2')


def configure_contact_target(stage, target_path, robot_path, density_kg_m3=1000.0,
                             *, mass_kg=None, solver_velocity_iterations=8):
    """Enable gravity/contact on original target meshes before simulation starts.

    Case data supplies density and, optionally, measured mass. PhysX computes
    mass/inertia from the original compound collision geometry. Execution reads
    that actual cooked mass. Existing authored mass/inertia must agree with an
    explicit mass configuration; density cannot silently replace that model.
    No transform, geometry, visibility or supporting scene surface is changed.
    """
    import omni.timeline
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
    if omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError("Contact target physics must be initialized with the timeline stopped")
    if isinstance(density_kg_m3, bool) or not math.isfinite(density_kg_m3) or density_kg_m3 <= 0:
        raise ValueError("Target density must be finite and positive")
    if mass_kg is not None and (isinstance(mass_kg, bool) or not math.isfinite(mass_kg) or mass_kg <= 0):
        raise ValueError("Target mass must be finite and positive")
    if isinstance(solver_velocity_iterations, bool) or solver_velocity_iterations not in (1, 8):
        raise ValueError('Unsupported contact velocity iteration count')
    target = stage.GetPrimAtPath(target_path)
    robot = stage.GetPrimAtPath(robot_path)
    if not target.IsValid() or not robot.IsValid():
        raise ValueError("Missing original contact target or robot")
    material = UsdShade.Material.Get(stage, f"{robot_path}/ContactMaterial")
    if not material.GetPrim().IsValid():
        raise ValueError("Missing robot contact material")
    meshes = [p for p in Usd.PrimRange(target) if p.IsA(UsdGeom.Mesh)]
    if not meshes:
        raise ValueError("Contact target has no original meshes")
    for prim in Usd.PrimRange(target):
        if prim != target and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError("Pickup target must be one compound rigid body")
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass = UsdPhysics.MassAPI(prim)
            authored = mass.GetMassAttr().Get()
            inertia = mass.GetDiagonalInertiaAttr().Get()
            if prim != target and ((authored and authored > 0) or (inertia and any(inertia))):
                raise ValueError("Target child mass/inertia needs an explicit compound physical model")
            if prim == target and ((authored and authored > 0) or (inertia and any(inertia))):
                if mass_kg is None or not authored or not math.isclose(authored, mass_kg, rel_tol=1e-6):
                    raise ValueError("Case mass must match the original authored target mass/inertia")
    body = UsdPhysics.RigidBodyAPI.Apply(target)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(target).CreateDensityAttr(float(density_kg_m3))
    if mass_kg is not None:
        UsdPhysics.MassAPI(target).CreateMassAttr(float(mass_kg))
    physical = PhysxSchema.PhysxRigidBodyAPI.Apply(target)
    physical.CreateDisableGravityAttr(False)
    physical.CreateSolverPositionIterationCountAttr(32)
    physical.CreateSolverVelocityIterationCountAttr(solver_velocity_iterations)
    PhysxSchema.PhysxContactReportAPI.Apply(target).CreateThresholdAttr(0.0)
    for prim in meshes:
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexDecomposition")
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateContactOffsetAttr(0.001)
        collision.CreateRestOffsetAttr(0.0)
        decomposition = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
        decomposition.CreateMaxConvexHullsAttr(32)
        decomposition.CreateHullVertexLimitAttr(64)
        decomposition.CreateVoxelResolutionAttr(100000)
        decomposition.CreateShrinkWrapAttr(True)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            # Explicit contact generation margin is also exported into CuRobo.
            # PhysX's auto margin otherwise depends on shape size and timestep.
            collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateContactOffsetAttr(0.001)
            collision.CreateRestOffsetAttr(0.0)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    return {"target_path": target_path, "original_meshes": [str(p.GetPath()) for p in meshes],
            "density_kg_m3": float(density_kg_m3), "gravity_enabled": True,
            "mass_kg": mass_kg,
            "original_transforms_preserved": True}


def _vector(value, size, name):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain {size} finite values")
    return vector


def _rotation_xyzw(quaternion):
    q = _vector(quaternion, 4, "quaternion")
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Quaternion must be nonzero")
    x, y, z, w = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _quat_product_xyzw(left, right):
    return np.r_[left[3] * right[:3] + right[3] * left[:3] + np.cross(left[:3], right[:3]),
                 left[3] * right[3] - left[:3] @ right[:3]]


def _unit_quaternion(value, name):
    quaternion = _vector(value, 4, name)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('Quaternion must be nonzero')
    return quaternion / norm


def attitude_target_quaternion(quaternion_xyzw, error_body):
    """Recover the applied world attitude reference from its body error."""
    quaternion = _unit_quaternion(quaternion_xyzw, 'attitude quaternion')
    error = _vector(error_body, 3, 'attitude error')
    angle = float(np.linalg.norm(error))
    delta = np.r_[.5 * np.sinc(angle / (2 * math.pi)) * error, math.cos(angle / 2)]
    return _quat_product_xyzw(quaternion, delta)


def attitude_error_at_pose(quaternion_xyzw, target_quaternion_xyzw):
    """Same shortest quaternion-error convention as the existing controller."""
    quaternion = _unit_quaternion(quaternion_xyzw, 'attitude quaternion')
    target = _unit_quaternion(target_quaternion_xyzw, 'target attitude quaternion')
    inverse = np.r_[-quaternion[:3], quaternion[3]]
    error = _quat_product_xyzw(inverse, target)
    error /= np.linalg.norm(error)
    if error[3] < 0:
        error = -error
    length = float(np.linalg.norm(error[:3]))
    return (2 * error[:3] if length < 1e-8 else
            2 * math.atan2(length, error[3]) * error[:3] / length)


def attitude_control_gains(support_departure=False):
    """Support-only comparison: sqrt(2) bandwidth at the same damping ratio.

    The local rigid-group frequency sqrt(Kp/J) increases by sqrt(2) when Kp
    doubles. Scaling Kd by sqrt(2) preserves Kd/(2*sqrt(Kp*J)). Actual
    contact, internal joint motion and actuator limits still decide success.
    """
    if type(support_departure) is not bool:
        raise ValueError('Support attitude mode must be an explicit boolean')
    return (40., 1.8*math.sqrt(2), 2.) if support_departure else (20., 1.8, 2.)


def rebase_attitude_integral(integral, old_error, new_error, dt, *,
                             old_kp=20., new_kp=20., old_kd=1.8, new_kd=1.8,
                             omega_body=(0., 0., 0.)):
    """Preserve the existing PI moment across a reference handoff.

    Compare both references at the SAME current physical pose, including the
    original integration/clamp for that tick. Explicit previous/current gains
    preserve the derivative moment at that same actual angular velocity too.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Reference handoff dt must be positive and finite')
    integral = _vector(integral, 3, 'attitude integral')
    old_error = _vector(old_error, 3, 'old attitude error')
    old_candidate = np.clip(integral + old_error * dt, -.2, .2)
    new_error = _vector(new_error, 3, 'new attitude error')
    omega = _vector(omega_body, 3, 'handoff actual angular velocity')
    for gain in (old_kp, new_kp, old_kd, new_kd):
        if isinstance(gain, (bool, np.bool_)) or not isinstance(gain, (int, float, np.number)) or not math.isfinite(gain) or gain <= 0:
            raise ValueError('Handoff gains must be finite positive numbers')
    offset = (old_kp/2*(old_error-new_error) if old_kp == new_kp and old_kd == new_kd else
              (old_kp*old_error-new_kp*new_error+(new_kd-old_kd)*omega)/2)
    candidate = old_candidate + offset
    rebased_state = integral + offset
    if (np.any(np.abs(integral) > .2) or np.any(np.abs(candidate) > .2)
            or np.any(np.abs(rebased_state) > .2)):
        raise RuntimeError('Continuous attitude reference handoff exceeds the original integral bound')
    return candidate


def rotor_mounts():
    joints = ET.parse(URDF_PATH).getroot().findall("joint")
    by_child = {joint.find("child").get("link"): joint for joint in joints}
    mounts = []
    for name in ROTOR_LINK_NAMES:
        joint = by_child[name]
        if joint.find("parent").get("link") != "base_link":
            raise ValueError(f"Rotor {name} is not attached to base_link")
        origin = joint.find("origin")
        rpy = _vector(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "), 3, "rotor rpy")
        if np.any(np.abs(rpy) > 1e-12):
            raise ValueError("Rotor mount orientation differs from the X500 +Z model")
        mounts.append(_vector(np.fromstring(origin.get("xyz"), sep=" "), 3, "rotor xyz"))
    return np.asarray(mounts)


def allocate_rotor_thrusts(inverse, collective, torque, maximum_thrust=18.0):
    """Keep feasible collective and uniformly scale torque to actuator bounds.

    Equal rotor thrust produces zero moment for this symmetric X500. Torque
    allocation is a zero-sum differential about that collective, so a single
    scalar is sufficient to meet every rotor's [0, maximum_thrust] bound.
    """
    inverse = np.asarray(inverse, dtype=np.float64)
    torque = _vector(torque, 3, "body torque")
    if (inverse.shape != (4, 4) or not np.all(np.isfinite(inverse))
            or not np.isfinite(collective) or not np.isfinite(maximum_thrust)
            or maximum_thrust <= 0):
        raise ValueError("Invalid rotor allocation or thrust bounds")
    thrust = float(np.clip(collective, 0.0, 4 * maximum_thrust))
    baseline = np.full(4, thrust / 4)
    differential = inverse @ np.r_[0.0, torque]
    scale = 1.0
    for delta in differential:
        if delta > 0:
            scale = min(scale, (maximum_thrust - thrust / 4) / delta)
        elif delta < 0:
            scale = min(scale, -(thrust / 4) / delta)
    scale = float(np.clip(scale, 0.0, 1.0))
    # Only numerical roundoff is removed here; torque has already been scaled.
    commands = np.clip(baseline + scale * differential, 0.0, maximum_thrust)
    return commands, scale, thrust


def arm_effort_unlimited():
    """The simulation demo has no arm motor torque qualification."""
    return ARM_EFFORT_LIMIT_NM is None


def joint_drive_gains(name, *, support_departure=False, carrying=False):
    """Force-drive gains in radian units for the shared simulation demo.

    Real high-friction lift exposed elbow deflection beyond the original
    0.02-rad tube. After verified grip, only the elbow doubles stiffness,
    retaining damping. Arm motor torque saturation is disabled for the demo;
    the jaw retains its contact-closing drive.
    After genuinely executed carried folding, the controlled 60-Hz comparison
    doubles only wrist-flex stiffness, with the same damping.
    """
    if type(support_departure) is not bool or type(carrying) is not bool or name not in JOINT_NAMES:
        raise ValueError('Invalid physical joint drive selection')
    if name == GRIPPER_JOINT_NAME:
        return 6.0, 0.3, 0.3
    strengthened = ((support_departure and name == 'so100_elbow_flex')
                    or (carrying and name == 'so100_wrist_flex'))
    effort = UNLIMITED_ARM_DRIVE_EFFORT_NM if arm_effort_unlimited() else ARM_EFFORT_LIMIT_NM
    return (160.0 if strengthened else 80.0), 8.0, effort


def configure_x500_physics(root_prim, *, solver_velocity_iterations=8):
    """Author this robot's initialization and collision configuration once."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    if isinstance(solver_velocity_iterations, bool) or solver_velocity_iterations not in (1, 8):
        raise ValueError('Unsupported articulation velocity iteration count')

    if not root_prim or not root_prim.IsValid():
        raise ValueError("Missing X500 robot prim")
    if root_prim.GetCustomDataByKey("x500PhysicsConfigured"):
        raise RuntimeError("X500 physics initialization has already been performed")
    stage = root_prim.GetStage()
    root_path = str(root_prim.GetPath())
    base_path = f"{root_path}/base_link/base_link"
    base = stage.GetPrimAtPath(base_path)
    if not base or not base.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f"Missing X500 rigid base: {base_path}")

    # References contain instances within instances. Expand each level before
    # editing the original collision shapes and jaw mesh descendants.
    while True:
        instances = [prim for prim in Usd.PrimRange(root_prim) if prim.IsInstance()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)

    bodies = []
    adjacent_pairs = []
    for prim in Usd.PrimRange(root_prim):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(prim)
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(False)
    # Fixtures can be authored outside the referenced robot subtree.
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        belongs_to_robot = prim.GetPath().HasPrefix(root_prim.GetPath())
        touches_robot = any(path.HasPrefix(root_prim.GetPath()) for path in (*body0, *body1))
        if not belongs_to_robot and not touches_robot:
            continue
        if len(body0) != 1 or len(body1) != 1:
            raise ValueError(f"Flying X500 joint attaches to world: {prim.GetPath()}")
        if not all(path.HasPrefix(root_prim.GetPath()) for path in (*body0, *body1)):
            raise ValueError(f"X500 joint leaves robot subtree: {prim.GetPath()}")
        adjacent_pairs.append((body0[0], body1[0]))

    articulation = PhysxSchema.PhysxArticulationAPI.Apply(base)
    articulation.CreateSolverPositionIterationCountAttr(32)
    articulation.CreateSolverVelocityIterationCountAttr(solver_velocity_iterations)
    articulation.CreateEnabledSelfCollisionsAttr(True)
    # Neighboring links intentionally overlap at their joint/mount interface.
    # All other robot pairs remain subject to physical self-collision.
    for body0, body1 in adjacent_pairs:
        UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(body0)).CreateFilteredPairsRel().AddTarget(body1)

    material = UsdShade.Material.Define(stage, f"{root_path}/ContactMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(0.8)
    physics_material.CreateDynamicFrictionAttr(0.8)
    physics_material.CreateRestitutionAttr(0.0)
    # Separate finger-surface material: the original target and motor keep the
    # common 0.8 material. The user requested a high-friction grasp comparison
    # after actual both-finger impulses reached that Coulomb limit during lift.
    finger_material = UsdShade.Material.Define(stage, f"{root_path}/FingerContactMaterial")
    finger_physics = UsdPhysics.MaterialAPI.Apply(finger_material.GetPrim())
    finger_physics.CreateStaticFrictionAttr(FINGER_CONTACT_FRICTION)
    finger_physics.CreateDynamicFrictionAttr(FINGER_CONTACT_FRICTION)
    finger_physics.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(finger_material.GetPrim()).CreateFrictionCombineModeAttr('max')
    jaw_colliders = []
    for name in ("so100_gripper", "so100_jaw"):
        link = stage.GetPrimAtPath(f"{root_path}/base_link/{name}")
        if not link:
            raise ValueError(f"Missing original SO100 jaw link: {name}")
        meshes = [prim for prim in Usd.PrimRange(link) if prim.IsA(UsdGeom.Mesh)]
        if not meshes:
            raise ValueError(f"Missing original SO100 jaw meshes: {name}")
        for prim in meshes:
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexDecomposition")
            decomposition = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
            decomposition.CreateHullVertexLimitAttr(64)
            decomposition.CreateMaxConvexHullsAttr(32)
            decomposition.CreateVoxelResolutionAttr(100000)
            decomposition.CreateShrinkWrapAttr(True)
            collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateContactOffsetAttr(0.001)
            collision.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                finger_material if ('/visuals/Fixed_Jaw/' in str(prim.GetPath()) or
                                    '/visuals/Moving_Jaw/' in str(prim.GetPath())) else material,
                UsdShade.Tokens.weakerThanDescendants, "physics")
            jaw_colliders.append(str(prim.GetPath()))

    for index, (name, position) in enumerate(zip(JOINT_NAMES, (*FLIGHT_FOLDED, 0.0))):
        prim = stage.GetPrimAtPath(f"{root_path}/base_link/joints/{name}")
        if not prim or not prim.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError(f"Missing SO100 revolute joint: {name}")
        joint = UsdPhysics.RevoluteJoint(prim)
        degrees = math.degrees(position)
        if not joint.GetLowerLimitAttr().Get() <= degrees <= joint.GetUpperLimitAttr().Get():
            raise ValueError(f"Folded posture exceeds original {name} limit")
        state = PhysxSchema.JointStateAPI.Apply(prim, "angular")
        state.CreatePositionAttr(degrees)
        state.CreateVelocityAttr(0.0)
        stiffness, damping, effort = joint_drive_gains(name)
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(stiffness * math.pi / 180)
        drive.CreateDampingAttr(damping * math.pi / 180)
        drive.CreateMaxForceAttr(effort)
        drive.CreateTargetPositionAttr(degrees)
        drive.CreateTargetVelocityAttr(0.0)
        PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr(math.degrees(1.0))

    root_prim.SetCustomDataByKey("x500PhysicsConfigured", True)
    return {"base_path": base_path, "rigid_body_count": len(bodies),
            "adjacent_collision_pairs": [[str(a), str(b)] for a, b in adjacent_pairs],
            "jaw_colliders": jaw_colliders, "flight_joint_positions_rad": [*FLIGHT_FOLDED, 0.0]}


class X500RotorActuator:
    def __init__(self, dc, articulation, base_body):
        self.dc = dc
        self.articulation = articulation
        self.base_body = base_body
        self.mounts = rotor_mounts()
        self.maximum_thrust = 18.0
        self.yaw_coefficients = YAW_COEFFICIENTS.copy()
        self.allocation = np.vstack((np.ones(4), self.mounts[:, 1],
                                     -self.mounts[:, 0], self.yaw_coefficients))
        self.inverse = np.linalg.inv(self.allocation)
        if not np.allclose(self.allocation @ np.ones(4), [4, 0, 0, 0], atol=1e-12):
            raise ValueError("X500 rotor layout does not have a zero-moment collective")
        self.bodies = [dc.get_articulation_body(articulation, index)
                       for index in range(dc.get_articulation_body_count(articulation))]
        if not self.bodies or base_body not in self.bodies:
            raise ValueError("X500 actuator cannot find its articulation base body")
        self.mass = self._body_properties()[0]
        self.attitude_integral = np.zeros(3)
        self.last_attitude_target = None
        self.attitude_handoff_pending = False
        self.last_attitude_gains = attitude_control_gains()

    def request_attitude_reference_handoff(self):
        if self.last_attitude_target is None or self.attitude_handoff_pending:
            raise RuntimeError('Attitude reference handoff has no unique prior applied reference')
        self.attitude_handoff_pending = True

    def _body_properties(self):
        properties = [self.dc.get_rigid_body_properties(body) for body in self.bodies]
        masses = np.array([prop.mass for prop in properties], dtype=np.float64)
        if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
            raise ValueError("Every X500 rigid body must have finite positive mass")
        return float(masses.sum()), properties

    def apply(self, position, quat_xyzw, desired_accel_world, attitude_error_body, omega_body, dt,
              payload_body=None, external_contact_moment_world=None, external_contact_force_world=None,
              support_departure=False):
        position = _vector(position, 3, "base position")
        rotation = _rotation_xyzw(quat_xyzw)
        acceleration = _vector(desired_accel_world, 3, "desired acceleration")
        error = _vector(attitude_error_body, 3, "attitude error")
        omega = _vector(omega_body, 3, "body angular velocity")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Actuation dt must be finite and positive")
        kp, kd, ki = attitude_control_gains(support_departure)
        if support_departure and payload_body is None:
            raise ValueError('Support attitude gains require the verified physical payload group')
        self.mass, properties = self._body_properties()
        bodies = list(self.bodies)
        robot_mass = self.mass
        payload_mass = 0.0
        if payload_body is not None:
            if payload_body in bodies:
                raise ValueError("Payload must be a separate physical object")
            payload_properties = self.dc.get_rigid_body_properties(payload_body)
            payload_mass = float(payload_properties.mass)
            if not math.isfinite(payload_mass) or payload_mass <= 0:
                raise ValueError("Payload must have a finite positive cooked mass")
            bodies.append(payload_body)
            properties.append(payload_properties)
            self.mass += payload_mass
        gravity_moment = np.zeros(3)
        weighted_com = np.zeros(3)
        robot_weighted_com = np.zeros(3)
        for body, prop in zip(bodies, properties):
            pose = self.dc.get_rigid_body_pose(body)
            body_position = _vector((pose.p.x, pose.p.y, pose.p.z), 3, "rigid body position")
            body_rotation = _rotation_xyzw((pose.r.x, pose.r.y, pose.r.z, pose.r.w))
            com = body_position + body_rotation @ _vector(prop.cMassLocalPose, 3, "rigid body COM")
            weighted_com += prop.mass * com
            if body != payload_body:
                robot_weighted_com += prop.mass * com
            gravity_moment += np.cross(com - position, [0.0, 0.0, -prop.mass * 9.81])
        gravity_moment_body = rotation.T @ gravity_moment
        contact_moment_body = (np.zeros(3) if external_contact_moment_world is None else
                               rotation.T @ _vector(external_contact_moment_world, 3,
                                                    'measured external contact moment'))
        handoff = self.attitude_handoff_pending
        old_error = None
        if handoff:
            old_error = attitude_error_at_pose(quat_xyzw, self.last_attitude_target)
            old_kp, old_kd, _ = self.last_attitude_gains
            candidate = rebase_attitude_integral(self.attitude_integral, old_error, error, dt,
                old_kp=old_kp, new_kp=kp, old_kd=old_kd, new_kd=kd, omega_body=omega)
            # Rebase the stored state even if allocation saturates; ordinary
            # error integration still observes the existing anti-windup rule.
            offset = (old_kp/ki*(old_error-error) if old_kp == kp and old_kd == kd else
                      (old_kp*old_error-kp*error+(kd-old_kd)*omega)/ki)
            self.attitude_integral = self.attitude_integral + offset
            self.attitude_handoff_pending = False
        else:
            candidate = np.clip(self.attitude_integral + error * dt, -0.2, 0.2)
        contact_force_world = (np.zeros(3) if external_contact_force_world is None else
                               _vector(external_contact_force_world, 3, 'measured external contact force'))
        force_world = self.mass * (acceleration + np.array([0.0, 0.0, 9.81])) - contact_force_world
        requested_collective = max(0.0, float(force_world @ rotation[:, 2]))
        # Allocation preserves clamped collective while scaling differential
        # torque. Translate the *actual* rotor/contact force moment from the
        # measured controlled COM to the actuator base. Gravity has zero
        # moment about the COM; using only gravity trim is valid at equilibrium
        # but misses r x net_force while the extended group accelerates.
        realizable_collective = float(np.clip(requested_collective, 0., 4*self.maximum_thrust))
        rotor_force_world = rotation[:, 2]*realizable_collective
        controlled_com_world = weighted_com/self.mass
        com_force_moment_body = rotation.T @ np.cross(
            controlled_com_world-position, rotor_force_world+contact_force_world)
        # This origin-to-COM conversion applies to the robot alone as well as
        # the robot/payload group. Gravity-only trim would omit r x net_force
        # during navigation acceleration and unilateral closing contact.
        origin_moment = com_force_moment_body
        torque = (kp * error - kd * omega + ki * candidate
                  + origin_moment - contact_moment_body)
        commands, scale, collective = allocate_rotor_thrusts(
            self.inverse, requested_collective, torque, self.maximum_thrust)
        saturated = scale < 1.0 - 1e-12 or abs(collective - requested_collective) > 1e-9
        if not saturated:
            self.attitude_integral = candidate
        self.last_attitude_target = attitude_target_quaternion(quat_xyzw, error)
        previous_gains = self.last_attitude_gains
        self.last_attitude_gains = (kp, kd, ki)
        for mount, thrust in zip(self.mounts, commands):
            if not self.dc.apply_body_force(self.base_body, (0.0, 0.0, float(thrust)),
                                            tuple(float(value) for value in mount), False):
                raise RuntimeError("PhysX rejected X500 rotor thrust")
        yaw_torque = float(self.yaw_coefficients @ commands)
        if not self.dc.apply_body_torque(self.base_body, (0.0, 0.0, yaw_torque), False):
            raise RuntimeError("PhysX rejected X500 rotor reaction torque")
        achieved = self.allocation @ commands
        return {"robot_mass_kg": robot_mass, "payload_mass_kg": payload_mass,
                "controlled_mass_kg": self.mass, "rotor_thrusts_n": commands.tolist(),
                "rotor_mounts_body_m": self.mounts.tolist(), "rotor_saturated": saturated,
                "nominal_rotor_max_thrust_n": self.maximum_thrust,
                "nominal_yaw_torque_per_thrust_m": self.yaw_coefficients.tolist(),
                "rotor_torque_scale": scale, "requested_collective_thrust_n": requested_collective,
                "collective_thrust_n": float(achieved[0]), "requested_torque_body_nm": torque.tolist(),
                "achieved_torque_body_nm": achieved[1:].tolist(),
                "gravity_moment_body_nm": gravity_moment_body.tolist(),
                "controlled_com_force_moment_body_nm": com_force_moment_body.tolist(),
                "controlled_com_moment_control": True,
                "payload_com_moment_control": payload_body is not None,
                "actual_rotor_force_world_n": rotor_force_world.tolist(),
                "external_contact_moment_body_nm": contact_moment_body.tolist(),
                "external_contact_force_world_n": contact_force_world.tolist(),
                "robot_center_of_mass_world_m": (robot_weighted_com / robot_mass).tolist(),
                "controlled_center_of_mass_world_m": (weighted_com / self.mass).tolist(),
                "attitude_error_rad": error.tolist(),
                "attitude_integral": self.attitude_integral.tolist(),
                "attitude_control_gains": {"kp": kp, "kd": kd, "ki": ki},
                "previous_attitude_control_gains": list(previous_gains),
                "support_attitude_bandwidth_mode": support_departure,
                "attitude_reference_handoff": handoff,
                "handoff_old_error_rad": None if old_error is None else old_error.tolist(),
                "desired_force_world_n": force_world.tolist()}
