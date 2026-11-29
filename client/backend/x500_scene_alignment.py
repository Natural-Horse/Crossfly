"""Bind calibrated scene transforms and complete original PhysX geometry."""
import numpy as np


def require_scene_alignment(stage, case, world_mesh=None, *, robot_path=None):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from x500_collision_model import export_scene_mesh, scene_mesh_sha256, _triangles
    from x500_support_departure import validated_world_colliders
    cache = UsdGeom.XformCache()
    alignment = case['alignment']
    if robot_path is not None:
        target_path = next(iter(case['targets'].values()))['prim_path']
        domains = (alignment['collision_root'], target_path, robot_path)
        for index, path in enumerate(domains):
            for other in domains[index + 1:]:
                if path == other or path.startswith(other + '/') or other.startswith(path + '/'):
                    raise RuntimeError('Physical world, target and robot domains must be disjoint')
        for prim in stage.Traverse():
            if (prim.HasAPI(UsdPhysics.CollisionAPI) and
                    UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is True and
                    not any(str(prim.GetPath()) == path or str(prim.GetPath()).startswith(path + '/')
                            for path in domains)):
                raise RuntimeError('Enabled physical collider is outside the complete configured world: ' + str(prim.GetPath()))
    transforms = {}
    for path, configuration in ((alignment['gauss_path'], alignment['gauss_transform']),
                                (alignment['collision_root'], alignment['collision_transform'])):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError('Missing configured aligned scene prim: ' + path)
        expected = Gf.Matrix4d().SetScale(Gf.Vec3d(*configuration['scale']))
        for axis, angle in zip((Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis()),
                               configuration['rotation_deg']):
            expected = expected * Gf.Matrix4d().SetRotate(Gf.Rotation(axis, angle))
        expected = expected * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*configuration['translation_m']))
        actual = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        if not np.isfinite(actual).all() or not np.allclose(actual, np.asarray(expected), rtol=0, atol=1e-6):
            raise RuntimeError('Scene transform differs from calibrated case data: ' + path)
        transforms[path] = actual.tolist()
    root = stage.GetPrimAtPath(alignment['collision_root'])
    actual_meshes = {str(p.GetPath()) for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)}
    expected_meshes = {m['path'] for m in alignment['meshes']}
    if actual_meshes != expected_meshes:
        raise RuntimeError('Configured collision source must retain every original environment mesh')
    sources = {}
    for record in alignment['meshes']:
        prim = stage.GetPrimAtPath(record['path'])
        if (not prim.HasAPI(UsdPhysics.CollisionAPI) or
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not True or
                UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != 'none' or
                prim.HasAPI(UsdPhysics.RigidBodyAPI)):
            raise RuntimeError('Original environment must retain enabled static triangle collision: ' + record['path'])
        mesh = UsdGeom.Mesh(prim)
        source_hash = scene_mesh_sha256({'vertices': mesh.GetPointsAttr().Get(), 'faces': _triangles(mesh, static_world=True)})
        if source_hash != record['source_geometry_sha256']:
            raise RuntimeError('Original collision source geometry changed: ' + record['path'])
        ancestor = prim.GetParent()
        while ancestor.IsValid() and not ancestor.IsPseudoRoot():
            if (ancestor.HasAPI(UsdPhysics.RigidBodyAPI) and
                    UsdPhysics.RigidBodyAPI(ancestor).GetRigidBodyEnabledAttr().Get() is True):
                raise RuntimeError('Environment collider belongs to a dynamic body: ' + record['path'])
            ancestor = ancestor.GetParent()
        sources[record['path']] = source_hash
    current = export_scene_mesh(stage, alignment['collision_root'])
    provenance = validated_world_colliders(current)
    current_hash = scene_mesh_sha256(current)
    if world_mesh is not None and (scene_mesh_sha256(world_mesh) != current_hash or
                                  validated_world_colliders(world_mesh) != provenance):
        raise RuntimeError('Arm collision geometry/provenance is stale relative to the aligned PhysX scene')
    return {'calibration_reference': alignment['reference'], 'transforms': transforms,
            'source_geometry_sha256_by_collider': sources, 'scene_mesh_sha256': current_hash,
            'source_colliders': provenance, 'vertices': len(current['vertices']),
            'triangles': len(current['faces']), 'triangle_collision_enabled': True}
