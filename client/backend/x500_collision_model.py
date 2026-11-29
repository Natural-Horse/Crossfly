"""Export original enabled PhysX geometry for the external arm planner.

Native convex pieces are covered by grid cells, each contained in a sphere.
Half-space rejection only removes cells separated from a convex piece, so it
cannot remove any part of that piece. Shared cells are deduplicated per link.
Interior spheres may replace complete fine spheres only when the replacement
is inside an original convex piece. This preserves the entire sphere union,
including the original contact padding and all boundary overcoverage.
The scratch cooking stage never enters the live simulation or changes poses.
"""
import asyncio
import hashlib
import itertools
import math
import time

import numpy as np


def _merge_interior_spheres(spheres, hull_equations, candidate_step_m=None,
                            hull_centroids=None):
    """Return an equal-union cover and independently checkable merge records.

    Every removed sphere is wholly contained in its replacement. Every
    replacement is wholly inside a convex piece already covered by the input
    union. These two inclusions prove equality, rather than sampled coverage.
    Hull equations must describe the original solid; padding is already in
    each input radius and is never subtracted during containment checks.
    """
    if not spheres:
        return [], []
    centers = np.asarray([s["center"] for s in spheres], dtype=np.float64)
    radii = np.asarray([s["radius"] for s in spheres], dtype=np.float64)
    if (centers.shape != (len(spheres), 3) or not np.all(np.isfinite(centers)) or
            not np.all(np.isfinite(radii)) or np.any(radii <= 0)):
        raise ValueError("Fine spheres must have finite centers and positive radii")
    # Positive clearance handles floating point roundoff conservatively: an
    # uncertain containment keeps the original spheres, never removes them.
    clearance = 1e-10
    candidate_centers = centers
    if candidate_step_m is not None:
        if not math.isfinite(candidate_step_m) or candidate_step_m <= 0:
            raise ValueError("Interior candidate spacing must be finite and positive")
        # Cell, edge, face and block centers allow pairs to merge in thin
        # solids where an original cell center cannot contain its neighbor.
        offsets = np.array(list(itertools.product((0, candidate_step_m / 2), repeat=3)))
        candidate_centers = np.unique(np.round(
            (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3), 12), axis=0)
    if hull_centroids is not None:
        centroids = np.asarray(hull_centroids, dtype=np.float64)
        if centroids.shape != (len(hull_equations), 3) or not np.all(np.isfinite(centroids)):
            raise ValueError("Native convex centroids must be finite Nx3")
        candidate_centers = np.concatenate((candidate_centers, centroids))
    candidates = []
    for hull_index, equations in enumerate(hull_equations):
        equations = np.asarray(equations, dtype=np.float64)
        if (equations.ndim != 2 or equations.shape[1] != 4 or
                not np.all(np.isfinite(equations))):
            raise ValueError("Native convex half-spaces must be finite Nx4")
        lengths = np.linalg.norm(equations[:, :3], axis=1)
        if np.any(lengths <= 0):
            raise ValueError("Convex half-space normal cannot be zero")
        unit = equations / lengths[:, None]
        limits = -(candidate_centers @ unit[:, :3].T + unit[:, 3]).max(axis=1)
        for index in np.flatnonzero(limits > radii.min() + clearance):
            candidates.append((float(limits[index]), int(index), hull_index))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    remaining = np.ones(len(spheres), dtype=bool)
    replacements, records = [], []
    for limit, index, hull_index in candidates:
        available = np.flatnonzero(remaining)
        if len(available) < 2:
            break
        center = candidate_centers[index]
        extent = np.linalg.norm(centers[available] - center, axis=1) + radii[available]
        contained = available[extent + clearance <= limit]
        if len(contained) < 2:
            continue
        radius = float(np.max(np.linalg.norm(centers[contained] - center, axis=1) +
                              radii[contained])) + clearance / 4
        if radius + clearance / 2 > limit:
            raise ArithmeticError("Interior sphere containment lost numeric clearance")
        remaining[contained] = False
        replacements.append({"center": center.tolist(), "radius": radius})
        records.append({"native_hull_index": hull_index,
                        "removed_fine_sphere_indices": contained.tolist(),
                        "replacement": replacements[-1],
                        "original_hull_clearance_m": limit - radius})
    return ([s for i, s in enumerate(spheres) if remaining[i]] + replacements), records


def convex_cell_cover(pieces, cell_size_m=0.015, padding_m=0.001,
                      return_certificate=False, refinement=None):
    from scipy.spatial import ConvexHull
    if not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("Collision cell size must be finite and positive")
    if not math.isfinite(padding_m) or padding_m < 0:
        raise ValueError("Collision padding must be finite and nonnegative")
    cells, equations, centroids = set(), [], []
    for vertices in pieces:
        vertices = np.asarray(vertices, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.all(np.isfinite(vertices)):
            raise ValueError("Native convex vertices must be finite Nx3")
        hull = ConvexHull(vertices)
        equations.append(hull.equations)
        centroids.append(vertices.mean(axis=0))
        lo = np.floor(vertices.min(axis=0) / cell_size_m).astype(int)
        hi = np.floor(vertices.max(axis=0) / cell_size_m).astype(int)
        if np.prod(hi - lo + 1, dtype=np.int64) > 2000000:
            raise ValueError("Native convex piece exceeds collision model capacity")
        normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
        extent = np.abs(normals).sum(axis=1) * cell_size_m / 2
        for index in itertools.product(*(range(a, b + 1) for a, b in zip(lo, hi))):
            if index in cells:
                continue
            center = (np.asarray(index) + .5) * cell_size_m
            # Minimum half-space value over this complete axis-aligned cell.
            if np.any(normals @ center + offsets - extent > 1e-10):
                continue
            cells.add(index)
    selected, subdivisions = set(), 1
    if refinement is not None:
        subdivisions = refinement["subdivisions"]
        if isinstance(subdivisions, bool) or not isinstance(subdivisions, int) or not 2 <= subdivisions <= 16:
            raise ValueError("Complete cell subdivisions must be an integer from 2 through 16")
        for index in refinement["parent_cell_indices"]:
            if (not isinstance(index, (list, tuple)) or len(index) != 3 or
                    any(isinstance(x, bool) or not isinstance(x, int) for x in index)):
                raise ValueError("Refined parent cell must have three integer grid coordinates")
            selected.add(tuple(index))
        if len(selected) != len(refinement["parent_cell_indices"]):
            raise ValueError("Duplicate refined parent collision cell")
        if selected - cells:
            raise ValueError("Refined parent cell is not in the original complete cover")
    fine = []
    for index in sorted(cells):
        if index not in selected:
            fine.append({"center": ((np.asarray(index) + .5) * cell_size_m).tolist(),
                         "radius": math.sqrt(3) * cell_size_m / 2 + padding_m})
            continue
        # These subcells tile the *entire* parent cell. A subcell is discarded
        # only when an original plane separates it from every convex piece.
        size = cell_size_m / subdivisions
        for child in itertools.product(range(subdivisions), repeat=3):
            center = (np.asarray(index) * subdivisions + np.asarray(child) + .5) * size
            if all(np.any(eq[:, :3] @ center + eq[:, 3] -
                          np.abs(eq[:, :3]).sum(axis=1) * size / 2 > 1e-10)
                   for eq in equations):
                continue
            fine.append({"center": center.tolist(),
                         "radius": math.sqrt(3) * size / 2 + padding_m})
    spheres, records = _merge_interior_spheres(fine, equations, cell_size_m, centroids)
    certificate = {"input_fine_spheres": len(fine), "output_spheres": len(spheres),
                   "removed_fine_spheres": sum(len(r["removed_fine_sphere_indices"])
                                                for r in records),
                   "interior_spheres": len(records), "merges": records,
                   "refined_parent_cells": len(selected)}
    return (spheres, certificate) if return_certificate else spheres


def _transformed(points, matrix):
    from pxr import Gf
    return np.array([list(matrix.Transform(Gf.Vec3d(*p))) for p in points], dtype=float)


def _triangles(mesh, *, static_world=False):
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    if sum(counts) != len(indices) or np.any(counts < 3):
        raise ValueError(f"Invalid original mesh topology: {mesh.GetPath()}")
    if static_world and (np.any(counts != 3) or len(mesh.GetHoleIndicesAttr().Get() or [])):
        raise ValueError(f"Static world requires original triangles without hole faces: {mesh.GetPath()}")
    triangles, start = [], 0
    for count in counts:
        face = indices[start:start + count]
        triangles.extend((int(face[0]), int(face[i]), int(face[i + 1]))
                         for i in range(1, count - 1))
        start += count
    if mesh.GetOrientationAttr().Get() == "leftHanded":
        triangles = [(a, c, b) for a, b, c in triangles]
    return triangles


async def _native_convex_pieces(source_mesh, collision_prim):
    import omni.kit.app
    import omni.physx
    from omni.physx.bindings import _physx
    from pxr import PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdUtils
    scratch = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(scratch, UsdGeom.GetStageMetersPerUnit(source_mesh.GetPrim().GetStage()))
    mesh = UsdGeom.Mesh.Define(scratch, "/Collision")
    for getter, creator in (("GetPointsAttr", "CreatePointsAttr"),
                            ("GetFaceVertexCountsAttr", "CreateFaceVertexCountsAttr"),
                            ("GetFaceVertexIndicesAttr", "CreateFaceVertexIndicesAttr"),
                            ("GetOrientationAttr", "CreateOrientationAttr"),
                            ("GetHoleIndicesAttr", "CreateHoleIndicesAttr")):
        getattr(mesh, creator)().Set(getattr(source_mesh, getter)().Get())
    approximation = UsdPhysics.MeshCollisionAPI(collision_prim).GetApproximationAttr().Get()
    if approximation not in ("convexHull", "convexDecomposition"):
        raise ValueError(f"Unsupported original dynamic collision approximation: {approximation}")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(approximation)
    if approximation == "convexDecomposition":
        PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh.GetPrim())
        cooking_prefix = 'physxConvexDecompositionCollision:'
    else:
        PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim())
        cooking_prefix = 'physxConvexHullCollision:'
    for attribute in collision_prim.GetAttributes():
        if attribute.GetName().startswith(cooking_prefix) and attribute.Get() is not None:
            mesh.GetPrim().CreateAttribute(attribute.GetName(), attribute.GetTypeName()).Set(attribute.Get())
    cache = UsdUtils.StageCache.Get()
    identifier = cache.Insert(scratch)
    outcome = []
    def completed(result, convexes):
        outcome.append((result, [np.array(c.vertices, dtype=float) for c in convexes]))
    task = None
    try:
        task = omni.physx.get_physx_cooking_interface().request_convex_collision_representation(
            identifier.ToLongInt(), PhysicsSchemaTools.sdfPathToInt(mesh.GetPath()), True, completed)
        deadline = time.monotonic() + 60
        while not outcome:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Native convex export timed out: {source_mesh.GetPath()}")
            await omni.kit.app.get_app().next_update_async()
        result, pieces = outcome[0]
        if result != _physx.PhysxCollisionRepresentationResult.RESULT_VALID or not pieces:
            raise RuntimeError(f"Native convex export failed: {source_mesh.GetPath()}: {result}")
        return pieces
    finally:
        if task is not None and not outcome:
            omni.physx.get_physx_cooking_interface().cancel_collision_representation_task(task, False)
        cache.Erase(identifier)


async def export_robot_collision(stage, robot_path, cell_size_m=0.015,
                                 native_geometry_out=None, cell_size_m_by_link=None,
                                 native_geometry_by_collider_out=None,
                                 cell_refinement_by_link=None,
                                 cell_size_m_by_collider=None):
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics
    root = stage.GetPrimAtPath(robot_path)
    if not root.IsValid():
        raise ValueError("Missing actual robot")
    transforms = UsdGeom.XformCache()
    pieces_by_link, counts, padding_by_link, collider_geometry = {}, {}, {}, {}
    for body in Usd.PrimRange(root):
        if (not body.HasAPI(UsdPhysics.RigidBodyAPI) or
                UsdPhysics.RigidBodyAPI(body).GetRigidBodyEnabledAttr().Get() is not True):
            continue
        # Physics actors carry translation/rotation; collider scale remains in
        # geometry. Inverting a scaled target root would erase its .001 scale.
        inverse = transforms.GetLocalToWorldTransform(body).RemoveScaleShear().GetInverse()
        pieces = []
        padding = 0.0
        for prim in Usd.PrimRange(body):
            if (prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI) and
                    UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is True):
                raise ValueError(f"Unexpected nested rigid body in the actual robot: {body.GetPath()} -> {prim.GetPath()}")
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not True:
                continue
            contact_offset_value = PhysxSchema.PhysxCollisionAPI(prim).GetContactOffsetAttr().Get()
            if contact_offset_value is None:
                raise ValueError(f"Original collider needs an explicit contact offset: {prim.GetPath()}")
            contact_offset = float(contact_offset_value)
            if not math.isfinite(contact_offset) or contact_offset < 0:
                raise ValueError(f"Original collider needs an explicit finite contact offset: {prim.GetPath()}")
            padding = max(padding, contact_offset)
            collider_pieces = []
            # The importer can place CollisionAPI on an Xform above its Mesh.
            meshes = [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
            if meshes:
                for child in meshes:
                    # A descendant with its own CollisionAPI is exported there.
                    if child != prim and child.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    local = transforms.GetLocalToWorldTransform(child) * inverse
                    for points in await _native_convex_pieces(UsdGeom.Mesh(child), prim):
                        collider_pieces.append(_transformed(points, local))
            elif prim.IsA(UsdGeom.Cube):
                size = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
                points = list(itertools.product((-size, size), repeat=3))
                collider_pieces.append(_transformed(points, transforms.GetLocalToWorldTransform(prim) * inverse))
            elif prim.IsA(UsdGeom.Cylinder):
                cylinder = UsdGeom.Cylinder(prim)
                radius, height = float(cylinder.GetRadiusAttr().Get()), float(cylinder.GetHeightAttr().Get())
                axis = str(cylinder.GetAxisAttr().Get())
                # Circumscribing polygon contains the entire original cylinder.
                outer = radius / math.cos(math.pi / 64)
                points = [[outer * math.cos(a), outer * math.sin(a), z]
                          for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)
                          for z in (-height / 2, height / 2)]
                if axis == "X": points = [[z, x, y] for x, y, z in points]
                elif axis == "Y": points = [[x, z, y] for x, y, z in points]
                elif axis != "Z": raise ValueError(f"Invalid cylinder axis: {axis}")
                collider_pieces.append(_transformed(points, transforms.GetLocalToWorldTransform(prim) * inverse))
            else:
                raise ValueError(f"Unsupported enabled collider: {prim.GetPath()} ({prim.GetTypeName()})")
            if collider_pieces:
                collider_geometry[str(prim.GetPath())] = {
                    "link": body.GetName(), "pieces": [piece.tolist() for piece in collider_pieces],
                    "padding_m": contact_offset,
                    "native_hull_indices": list(range(len(pieces), len(pieces) + len(collider_pieces)))}
            pieces.extend(collider_pieces)
        if not pieces:
            raise ValueError(f"Actual rigid link has no enabled collision geometry: {body.GetPath()}")
        name = body.GetName()
        if name in pieces_by_link:
            raise ValueError(f"Duplicate original rigid link name: {name}")
        pieces_by_link[name] = pieces
        counts[name] = len(pieces)
        padding_by_link[name] = padding
    per_link_cells = {} if cell_size_m_by_link is None else dict(cell_size_m_by_link)
    if set(per_link_cells) - set(pieces_by_link):
        raise ValueError("Unknown original link in per-link collision cell sizes")
    refinements = {} if cell_refinement_by_link is None else dict(cell_refinement_by_link)
    if set(refinements) - set(pieces_by_link):
        raise ValueError("Unknown original link in adaptive collision cells")
    overrides = {} if cell_size_m_by_collider is None else dict(cell_size_m_by_collider)
    if set(overrides) - set(collider_geometry):
        raise ValueError("Unknown enabled collider in collision cell sizes")
    spheres, compression, groups_by_link = {}, {}, {}
    for name, pieces in pieces_by_link.items():
        original_colliders = [(path, data) for path, data in collider_geometry.items()
                              if data["link"] == name]
        groups = []
        default = [(path, data) for path, data in original_colliders if path not in overrides]
        if default:
            groups.append(([path for path, _ in default],
                           [i for _, data in default for i in data["native_hull_indices"]],
                           per_link_cells.get(name, cell_size_m), refinements.get(name)))
        elif name in refinements:
            raise ValueError("Parent-cell refinement needs the original default collider grid")
        groups.extend(([path], data["native_hull_indices"], overrides[path], None)
                      for path, data in original_colliders if path in overrides)
        retained, replacements, records, group_metadata = [], [], [], []
        input_count, refined_count = 0, 0
        for paths, indices, size, refinement in groups:
            output, cert = convex_cell_cover([pieces[i] for i in indices], size, padding_by_link[name],
                                            return_certificate=True, refinement=refinement)
            n = cert["interior_spheres"]
            retained.extend(output[:-n] if n else output)
            replacements.extend(output[-n:] if n else [])
            for record in cert["merges"]:
                copied = dict(record)
                copied["native_hull_index"] = indices[record["native_hull_index"]]
                copied["removed_fine_sphere_indices"] = [i + input_count for i in record["removed_fine_sphere_indices"]]
                records.append(copied)
            group_metadata.append({"collider_paths": paths, "native_hull_indices": indices,
                                   "cell_size_m": size, "refinement": refinement,
                                   "input_fine_spheres": cert["input_fine_spheres"]})
            input_count += cert["input_fine_spheres"]
            refined_count += cert["refined_parent_cells"]
        spheres[name] = retained + replacements
        compression[name] = {"input_fine_spheres": input_count, "output_spheres": len(spheres[name]),
                             "removed_fine_spheres": sum(len(r["removed_fine_sphere_indices"]) for r in records),
                             "interior_spheres": len(records), "merges": records,
                             "refined_parent_cells": refined_count}
        groups_by_link[name] = group_metadata
    if native_geometry_out is not None:
        native_geometry_out.update({name: [piece.tolist() for piece in pieces]
                                    for name, pieces in pieces_by_link.items()})
    if native_geometry_by_collider_out is not None:
        native_geometry_by_collider_out.update(collider_geometry)
    count = sum(map(len, spheres.values()))
    if not count or count >= 32768:
        raise ValueError(f"Complete collision sphere model exceeds native index capacity: {count}")
    return spheres, {"cell_size_m": cell_size_m,
                     "cell_size_m_by_link": per_link_cells,
                     "cell_refinement_by_link": refinements,
                     "cell_size_m_by_collider": overrides,
                     "coverage_groups_by_link": groups_by_link,
                     "method": ("full native convex-piece adaptive cell cover with certified interior sphere merging"
                                if refinements or overrides else
                                "full native convex-piece cell cover with certified interior sphere merging"),
                     "native_hull_counts": counts, "padding_m_by_link": padding_by_link,
                     "total_spheres": count,
                     "compression_by_link": compression,
                     "native_geometry_sha256_by_link": {
                         name: hashlib.sha256(b''.join(np.asarray(piece, dtype='<f8').tobytes()
                                                      for piece in pieces)).hexdigest()
                         for name, pieces in pieces_by_link.items()},
                     "native_geometry_sha256": hashlib.sha256(b''.join(
                         name.encode() + np.asarray(p, dtype='<f8').tobytes()
                         for name in sorted(pieces_by_link) for p in pieces_by_link[name])).hexdigest()}


def export_scene_mesh(stage, scene_path="/World/scene_collision", name="original_scene_collision"):
    from pxr import Usd, UsdGeom, UsdPhysics
    root = stage.GetPrimAtPath(scene_path)
    if not root.IsValid():
        raise ValueError("Missing original physical scene mesh")
    vertices, faces, sources = [], [], []
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            if (prim.HasAPI(UsdPhysics.CollisionAPI) and
                    UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is True):
                raise ValueError('Static triangle world cannot omit a non-Mesh collider: ' + str(prim.GetPath()))
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not True:
            raise ValueError(f"Original environment mesh is not collision-enabled: {prim.GetPath()}")
        mesh = UsdGeom.Mesh(prim)
        points = _transformed(mesh.GetPointsAttr().Get(), cache.GetLocalToWorldTransform(prim))
        offset = len(vertices)
        face_start = len(faces)
        vertices.extend(points.tolist())
        faces.extend([[offset + i for i in triangle] for triangle in _triangles(mesh, static_world=True)])
        sources.append({'path': str(prim.GetPath()), 'face_start': face_start,
                        'face_count': len(faces) - face_start})
    if not vertices or not faces:
        raise ValueError("Original scene collision mesh has no geometry")
    return {"name": name, "vertices": vertices, "faces": faces,
            "source_colliders": sources}


def scene_mesh_sha256(mesh):
    """Canonical world-space geometry hash, independent of JSON formatting."""
    return hashlib.sha256(np.asarray(mesh["vertices"], dtype='<f8').tobytes() +
                          np.asarray(mesh["faces"], dtype='<i8').tobytes()).hexdigest()
