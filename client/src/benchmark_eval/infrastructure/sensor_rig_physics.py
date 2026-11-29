"""Opt-in sensor-only mounting: preserve camera transforms, remove nested dynamics."""


def strip_sensor_rig_dynamics(root_prim):
    from pxr import Usd, UsdGeom

    if not root_prim or not root_prim.IsValid():
        raise ValueError("Sensor rig prim is invalid")
    if str(root_prim.GetName()) != "X500CameraRig":
        raise ValueError("Dynamics stripping is scoped to the X500CameraRig subtree")
    stage = root_prim.GetStage()
    camera_paths = [prim.GetPath() for prim in Usd.PrimRange(root_prim) if prim.IsA(UsdGeom.Camera)]
    before = {path: UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
              for path in camera_paths}
    result = {"removed_schemas": [], "disabled_unused_imu": [], "preserved_cameras": list(map(str, camera_paths))}
    prims = list(Usd.PrimRange(root_prim))
    for prim in prims:
        if prim.GetTypeName() == "IsaacImuSensor":
            prim.SetActive(False)
            result["disabled_unused_imu"].append(str(prim.GetPath()))
        for schema in list(prim.GetAppliedSchemas()):
            if schema in {"PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI",
                          "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI"}:
                if not prim.RemoveAPI(schema):
                    raise RuntimeError("Failed removing sensor dynamics schema: " + schema)
                result["removed_schemas"].append({"path": str(prim.GetPath()), "schema": schema})
    for path in camera_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or not prim.IsActive():
            raise RuntimeError("Camera was removed while isolating sensor dynamics: " + str(path))
        after = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        if any(abs(before[path][i][j] - after[i][j]) > 1e-9 for i in range(4) for j in range(4)):
            raise RuntimeError("Sensor dynamics isolation changed camera transform: " + str(path))
    return result
