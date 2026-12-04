import math

def _target_prim(stage, query):
    from pxr import Usd, UsdGeom
    if not isinstance(query, str) or not query.strip():
        raise ValueError('physical evaluation requires its configured target identity')
    candidates = [stage.GetPrimAtPath(query)] if query.startswith('/') else [p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.GetName() == query]
    candidates = [p for p in candidates if p.IsValid() and any((child.IsA(UsdGeom.Mesh) for child in Usd.PrimRange(p, Usd.TraverseInstanceProxies())))]
    if len(candidates) != 1:
        raise ValueError(f'physical target {query!r} must resolve to exactly one mesh-bearing prim')
    return candidates[0]

def configure_navigation_robot(robot):
    """Initialize original articulation/drives without contact meshes/materials."""
    from pxr import PhysxSchema, Usd, UsdPhysics
    from navigation_controller import JOINT_NAMES, FOLDED_POSITIONS
    while True:
        instances = [prim for prim in Usd.PrimRange(robot) if prim.IsInstance()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    base = robot.GetStage().GetPrimAtPath(str(robot.GetPath()) + '/base_link/base_link')
    if not base.IsValid() or not base.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError('Missing original X500 rigid base')
    PhysxSchema.PhysxArticulationAPI.Apply(base).CreateEnabledSelfCollisionsAttr(False)
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body = UsdPhysics.RigidBodyAPI(prim)
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(False)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
    for (name, position) in zip(JOINT_NAMES, FOLDED_POSITIONS):
        prim = robot.GetStage().GetPrimAtPath(str(robot.GetPath()) + '/base_link/joints/' + name)
        if not prim.IsValid() or not prim.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError('Missing original SO100 revolute joint: ' + name)
        degrees = math.degrees(position)
        state = PhysxSchema.JointStateAPI.Apply(prim, 'angular')
        state.CreatePositionAttr(degrees)
        state.CreateVelocityAttr(0.0)
        stiffness, damping, effort = ((6., .3, .3) if name == 'so100_gripper'
                                      else (80., 8., float(3.4028234663852886e38)))
        drive = UsdPhysics.DriveAPI.Apply(prim, 'angular')
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(stiffness * math.pi / 180.0)
        drive.CreateDampingAttr(damping * math.pi / 180.0)
        drive.CreateMaxForceAttr(effort)
        drive.CreateTargetPositionAttr(degrees)
        drive.CreateTargetVelocityAttr(0.0)
        PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr(math.degrees(1.0))

def _hide_static_scene_mesh(stage):
    """Hide the environment collision overlay, without changing its geometry."""
    from pxr import UsdGeom
    path = '/World/scene_collision'
    root = stage.GetPrimAtPath(path)
    if not root.IsValid():
        return {'scene_collision_visual_path': path, 'scene_collision_visual_present': False, 'scene_collision_visible': False}
    imageable = UsdGeom.Imageable(root)
    if not imageable:
        raise ValueError('Environment collision root must support visibility: ' + path)
    imageable.MakeInvisible()
    if imageable.ComputeVisibility() != UsdGeom.Tokens.invisible:
        raise RuntimeError('Environment collision overlay remained visible')
    return {'scene_collision_visual_path': path, 'scene_collision_visual_present': True, 'scene_collision_visible': False}

def disable_collisions(stage, target):
    """Keep Gaussian and target visuals; target is a USD transform, not a body."""
    from pxr import Usd, UsdPhysics
    while True:
        instances = [prim for prim in Usd.PrimRange(target) if prim.IsInstance()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    for prim in Usd.PrimRange(target):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    while True:
        owner = None
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsInstanceProxy():
                owner = prim
                while owner.IsInstanceProxy():
                    owner = owner.GetParent()
                break
        if owner is None:
            break
        owner.SetInstanceable(False)
    count = 0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            count += 1
    return {'scene_collision_enabled': False, 'robot_collisions_enabled': False, 'target_dynamics_enabled': False, 'disabled_collision_prims': count, 'scene_geometry_exported': False, 'navigation_mode': 'teleport'}
